"""Density optimization with a projection strength (beta) that rises in stages.

The latent density is retained between stages, so raising beta sharpens the design
without filtering it again. Each invocation holds the simulation lock for a bounded
time and writes `latent.json`, from which a later invocation can resume.
"""

import argparse
import dataclasses
import json
import math
import pathlib
import time
from collections.abc import Callable
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
from invrs_opt.parameterization import filter_project
from totypes import types

from invrs_solutions.meta_atom_library import evaluate, lock, problem

DENSITY = "density"
# Projected densities between these values count as gray, i.e. not yet binary.
GRAY_RANGE = (0.05, 0.95)
Entry = dict[str, float]
# Maps (latents, beta) to the projected physical params.
ProjectFn = Callable[[problem.Params, jax.Array], problem.Params]
# Maps physical params to ((loss, eval metric), gradient).
SimulateFn = Callable[
    [problem.Params], tuple[tuple[jax.Array, jax.Array], problem.Params]
]


@dataclasses.dataclass(frozen=True)
class ContinuationConfig:
    """Settings of a beta-continuation run."""

    betas: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0, 64.0)
    steps: int = 30
    seed: int = 0
    num_terms: int = 50
    wavelengths: tuple[float, ...] = problem.DEFAULT_WAVELENGTHS
    loss: str = "gym"
    minimum_width: int = 12
    minimum_spacing: int = 12
    max_seconds: float = 270.0


@dataclasses.dataclass(frozen=True)
class Functions:
    """Compiled functions, built once and shared by all stages."""

    simulate: SimulateFn
    project: ProjectFn
    optimizer: Any
    update: Callable[..., Any]


@dataclasses.dataclass(frozen=True)
class StageResult:
    """Outcome of one stage, with metrics at the training terms and wavelengths."""

    latents: problem.Params
    params: problem.Params
    binarized_metric: float
    history: tuple[Entry, ...]


def latents_from_params(params: problem.Params, beta: float) -> problem.Params:
    """Return latents whose projection approximates `params`."""
    parameterized = filter_project.filter_project(beta).from_density(params[DENSITY])
    return {**params, DENSITY: parameterized.latents.latent_density}


def project(latents: problem.Params, beta: jax.Array) -> problem.Params:
    """Return physical params from the filtered and projected latent density."""
    parameterized = filter_project.FilterProjectParams(
        latents=filter_project.FilterProjectLatents(latent_density=latents[DENSITY]),
        metadata=filter_project.FilterProjectMetadata(beta=beta),
    )
    density = filter_project.filter_project(beta).to_density(parameterized)
    return {**latents, DENSITY: density}


def build_functions(config: ContinuationConfig) -> tuple[Any, Functions]:
    """Return the challenge and the compiled functions.

    The simulation has no host callback and does not depend on beta, so that one
    program serves every stage and can be kept in the persistent compilation cache.
    """
    challenge = problem.build_challenge(
        config.num_terms,
        config.wavelengths,
        minimum_width=config.minimum_width,
        minimum_spacing=config.minimum_spacing,
    )
    loss_fn = problem.build_loss(config.loss, challenge)

    def objective(params: problem.Params) -> tuple[jax.Array, jax.Array]:
        response, _ = challenge.component.response(params)
        return loss_fn(response), challenge.eval_metric(response)

    optimizer = invrs_opt.lbfgsb()
    return challenge, Functions(
        simulate=jax.jit(jax.value_and_grad(objective, has_aux=True)),
        project=jax.jit(project),
        optimizer=optimizer,
        update=jax.jit(optimizer.update),
    )


def binarized_metric(params: problem.Params, simulate: SimulateFn) -> float:
    """Return the eval metric of the binarized design at the training settings."""
    # Explicit dtypes avoid weak types, for which `simulate` would compile again.
    binary = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, jnp.asarray(x).dtype), evaluate.binarize(params)
    )
    (_, metric), _ = simulate(binary)
    return float(metric)


def run_stage(
    latents: problem.Params,
    beta: float,
    functions: Functions,
    steps: int,
    deadline: float,
) -> StageResult:
    """Minimize the loss at fixed `beta`, returning the lowest-loss latents."""
    beta_array = jnp.asarray(beta, jnp.float32)
    state = functions.optimizer.init(latents)
    best_loss, best_latents = float("inf"), latents
    history: tuple[Entry, ...] = ()
    start = time.monotonic()
    for i in range(steps):
        current = functions.optimizer.params(state)
        params, vjp_fn = jax.vjp(lambda x: functions.project(x, beta_array), current)
        (loss, metric), params_grad = functions.simulate(params)
        (grad,) = vjp_fn(params_grad)
        entry: Entry = {
            "beta": beta,
            "step": i,
            "loss": float(loss),
            "eval_metric": float(metric),
            "seconds": round(time.monotonic() - start, 2),
        }
        if not math.isfinite(entry["loss"]):
            raise FloatingPointError(f"Loss is not finite: {entry}")
        history = (*history, entry)
        if entry["loss"] < best_loss:
            best_loss, best_latents = entry["loss"], current
        if time.monotonic() > deadline:
            break
        state = functions.update(grad=grad, value=loss, params=current, state=state)
    params = functions.project(best_latents, beta_array)
    metric_binarized = binarized_metric(params, functions.simulate)
    return StageResult(best_latents, params, metric_binarized, history)


def summarize_stage(result: StageResult) -> Entry:
    """Return the headline numbers of a stage."""
    best = min(result.history, key=lambda entry: entry["loss"])
    array = jnp.asarray(result.params[DENSITY].array)
    low, high = GRAY_RANGE
    return {
        "beta": best["beta"],
        "steps": len(result.history),
        "loss": best["loss"],
        "eval_metric": best["eval_metric"],
        "binarized_metric": result.binarized_metric,
        "gray_fraction": float(jnp.mean((array > low) & (array < high))),
        "thickness_um": float(result.params["thickness"].array),
        "seconds": result.history[-1]["seconds"],
    }


def run(
    config: ContinuationConfig,
    output_dir: pathlib.Path,
    init_latents: problem.Params | None = None,
) -> list[StageResult]:
    """Run all stages that fit in the time limit, saving latents after each one."""
    deadline = time.monotonic() + config.max_seconds
    challenge, functions = build_functions(config)
    if init_latents is None:
        init_params = challenge.component.init(jax.random.PRNGKey(config.seed))
        init_latents = latents_from_params(init_params, config.betas[0])
    latents = with_length_scale(init_latents, config)
    results: list[StageResult] = []
    for beta in config.betas:
        if time.monotonic() > deadline:
            print(f"Time limit reached before beta={beta:g}.", flush=True)
            break
        result = run_stage(latents, beta, functions, config.steps, deadline)
        latents = result.latents
        results = [*results, result]
        problem.save_params(latents, output_dir / "latent.json")
        print(json.dumps(summarize_stage(result)), flush=True)
    return results


def with_length_scale(
    latents: problem.Params, config: ContinuationConfig
) -> problem.Params:
    """Return latents carrying the configured length scale, which sets the filter."""
    density: types.Density2DArray = latents[DENSITY]
    updated = dataclasses.replace(
        density,
        minimum_width=config.minimum_width,
        minimum_spacing=config.minimum_spacing,
    )
    return {**latents, DENSITY: updated}


def save_outputs(
    results: list[StageResult],
    config: ContinuationConfig,
    record: dict[str, Any],
    output_dir: pathlib.Path,
) -> None:
    """Save the stage with the best binarized metric, and a record of the run."""
    best = max(results, key=lambda result: result.binarized_metric)
    problem.save_params(best.params, output_dir / "params.json")
    contents = {
        "config": dataclasses.asdict(config),
        **record,
        "stages": [summarize_stage(result) for result in results],
        "history": [entry for result in results for entry in result.history],
    }
    (output_dir / "run.json").write_text(json.dumps(contents, indent=1) + "\n")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    defaults = ContinuationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--init-latent", type=pathlib.Path, help="A latent.json to resume from."
    )
    parser.add_argument("--loss", choices=problem.LOSS_NAMES, default=defaults.loss)
    parser.add_argument("--max-seconds", type=float, default=defaults.max_seconds)
    for name in ("betas", "wavelengths"):
        default = list(getattr(defaults, name))
        parser.add_argument(f"--{name}", type=float, nargs="+", default=default)
    for name in ("steps", "seed", "num_terms", "minimum_width", "minimum_spacing"):
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=int, default=getattr(defaults, name))
    args = parser.parse_args()
    if args.steps < 1 or min(args.betas) <= 0 or args.max_seconds <= 0:
        parser.error("--steps, --betas and --max-seconds must be positive.")
    return args


def main() -> None:
    """Run a continuation from the command line and save its outputs."""
    args = parse_args()
    values = {
        field.name: getattr(args, field.name)
        for field in dataclasses.fields(ContinuationConfig)
    }
    lists = {name: tuple(values[name]) for name in ("betas", "wavelengths")}
    config = ContinuationConfig(**{**values, **lists})
    latents = problem.load_params(args.init_latent) if args.init_latent else None
    requested = time.monotonic()
    with lock.simulation_lock():
        acquired = time.monotonic()
        results = run(config, args.output_dir, latents)
        released = time.monotonic()
    record = {
        "init": str(args.init_latent) if args.init_latent else "random",
        "lock_wait_seconds": round(acquired - requested, 1),
        "lock_held_seconds": round(released - acquired, 1),
    }
    save_outputs(results, config, record, args.output_dir)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
