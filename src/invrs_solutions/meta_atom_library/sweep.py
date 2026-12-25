"""Batched multi-seed density optimization, intended for a GPU.

Every seed follows the same Adam schedule while the projection strength (beta) rises
geometrically. Seeds are simulated together, then ranked by the metric of their
binarized designs.
"""

import argparse
import dataclasses
import json
import pathlib
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import optax

from invrs_solutions.meta_atom_library import continuation, evaluate, lock, problem

StepFn = Callable[[Any, Any, jax.Array], tuple[Any, Any, jax.Array, jax.Array]]
# Thickness spans 0.2 um, against 1.0 for density, so its updates are scaled down.
THICKNESS_UPDATE_SCALE = 0.1


@dataclasses.dataclass(frozen=True)
class SweepConfig:
    """Settings shared by all seeds of a sweep."""

    num_seeds: int = 16
    first_seed: int = 0
    batch_size: int = 4
    steps: int = 200
    learning_rate: float = 0.02
    beta_start: float = 2.0
    beta_end: float = 64.0
    num_terms: int = 100
    wavelengths: tuple[float, ...] = (0.45, 0.49, 0.53, 0.57, 0.61, 0.65)
    loss: str = "relative"
    minimum_width: int = 12
    minimum_spacing: int = 12
    wavelength_chunk: int = 0


# Settings that can change between resumed runs without invalidating finished seeds.
RESUMABLE_FIELDS = ("num_seeds", "first_seed", "batch_size", "wavelength_chunk")


def beta_at(config: SweepConfig, step: int) -> float:
    """Return beta for `step`, rising geometrically between its limits."""
    fraction = step / max(config.steps - 1, 1)
    return config.beta_start * (config.beta_end / config.beta_start) ** fraction


def stack(trees: Sequence[Any]) -> Any:
    """Stack pytrees along a new leading axis."""
    return jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trees)


def unstack(tree: Any, index: int) -> Any:
    """Return one member of a stacked pytree."""
    return jax.tree_util.tree_map(lambda x: x[index], tree)


def clip_latents(latents: problem.Params) -> problem.Params:
    """Return latents limited to the bounds of density and thickness."""
    return {
        name: dataclasses.replace(
            leaf, array=jnp.clip(leaf.array, leaf.lower_bound, leaf.upper_bound)
        )
        for name, leaf in latents.items()
    }


def scale_thickness(updates: problem.Params) -> problem.Params:
    """Return updates with the thickness component scaled down."""
    thickness = updates["thickness"]
    scaled = dataclasses.replace(
        thickness, array=thickness.array * THICKNESS_UPDATE_SCALE
    )
    return {**updates, "thickness": scaled}


def build_functions(
    config: SweepConfig, optimizer: optax.GradientTransformation
) -> tuple[Any, StepFn, Callable[[Any, jax.Array], tuple[jax.Array, Any]]]:
    """Return the challenge, the batched step, and the batched binary scorer."""
    challenge = problem.build_challenge(
        config.num_terms,
        config.wavelengths,
        minimum_width=config.minimum_width,
        minimum_spacing=config.minimum_spacing,
    )
    loss_fn = problem.build_loss(config.loss, challenge)

    def objective(latents: Any, beta: jax.Array) -> tuple[jax.Array, jax.Array]:
        params = continuation.project(latents, beta)
        response = problem.simulate(challenge, params, config.wavelength_chunk)
        return loss_fn(response), challenge.eval_metric(response)

    gradient = jax.vmap(jax.value_and_grad(objective, has_aux=True), in_axes=(0, None))

    @jax.jit
    def step_fn(latents: Any, state: Any, beta: jax.Array) -> tuple[Any, ...]:
        (loss, metric), grad = gradient(latents, beta)
        updates, state = optimizer.update(grad, state)
        updated = optax.apply_updates(latents, scale_thickness(updates))
        return clip_latents(updated), state, loss, metric

    def score(latents: Any, beta: jax.Array) -> tuple[jax.Array, Any]:
        params = evaluate.binarize(continuation.project(latents, beta))
        response = problem.simulate(challenge, params, config.wavelength_chunk)
        return challenge.eval_metric(response), params

    return challenge, step_fn, jax.jit(jax.vmap(score, in_axes=(0, None)))


def run_batch(
    config: SweepConfig,
    seeds: Sequence[int],
    functions: tuple[Any, StepFn, Callable[..., Any]],
    optimizer: optax.GradientTransformation,
) -> tuple[list[dict[str, Any]], Any]:
    """Optimize `seeds` together, returning a record per seed and binary designs."""
    challenge, step_fn, score_fn = functions
    inits = [challenge.component.init(jax.random.PRNGKey(seed)) for seed in seeds]
    latents = stack(
        [continuation.latents_from_params(p, config.beta_start) for p in inits]
    )
    state = optimizer.init(latents)
    curves: tuple[tuple[list[float], list[float]], ...] = ()
    times: tuple[float, ...] = (time.monotonic(),)
    start = time.monotonic()
    for i in range(config.steps):
        beta = jnp.asarray(beta_at(config, i))
        latents, state, loss, metric = step_fn(latents, state, beta)
        curves = (*curves, (loss.tolist(), metric.tolist()))
        times = (*times, time.monotonic())
        if i % 20 == 0 or i == config.steps - 1:
            print(
                f"seeds {seeds[0]}-{seeds[-1]} step {i} beta {float(beta):.1f} "
                f"metric {[round(m, 3) for m in curves[-1][1]]} "
                f"{time.monotonic() - start:.0f}s",
                flush=True,
            )
    step_seconds = statistics.median(b - a for a, b in zip(times, times[1:], strict=False))
    scores, designs = score_fn(latents, jnp.asarray(config.beta_end))
    records = [
        {
            "seed": seed,
            "binarized_metric": float(scores[j]),
            "final_metric": curves[-1][1][j],
            "loss_history": [losses[j] for losses, _ in curves],
            "batch_seconds": round(time.monotonic() - start, 1),
            "median_step_seconds": round(step_seconds, 3),
            "peak_memory_gb": problem.peak_memory_gb(),
        }
        for j, seed in enumerate(seeds)
    ]
    return records, designs


def load_finished(
    config: SweepConfig, output_dir: pathlib.Path
) -> list[dict[str, Any]]:
    """Return records of seeds already finished in `output_dir`, if compatible."""
    path = output_dir / "sweep.json"
    if not path.exists():
        return []
    contents = json.loads(path.read_text())
    current = json.loads(json.dumps(dataclasses.asdict(config)))
    changed = [
        name
        for name, value in current.items()
        if name not in RESUMABLE_FIELDS and contents["config"].get(name) != value
    ]
    if changed:
        raise ValueError(f"{path} was made with different settings: {changed}.")
    return contents["runs"]


def run(config: SweepConfig, output_dir: pathlib.Path) -> list[dict[str, Any]]:
    """Run unfinished seeds, saving each batch, and return ranked records."""
    optimizer = optax.adam(config.learning_rate)
    functions = build_functions(config, optimizer)
    last_seed = config.first_seed + config.num_seeds
    records = load_finished(config, output_dir)
    finished = {record["seed"] for record in records}
    pending = [s for s in range(config.first_seed, last_seed) if s not in finished]
    for start in range(0, len(pending), config.batch_size):
        seeds = pending[start : start + config.batch_size]
        batch, designs = run_batch(config, seeds, functions, optimizer)
        for j, seed in enumerate(seeds):
            path = output_dir / f"seed_{seed:03d}.json"
            problem.save_params(unstack(designs, j), path)
        records = sorted(
            [*records, *batch], key=lambda r: r["binarized_metric"], reverse=True
        )
        contents = {"config": dataclasses.asdict(config), "runs": records}
        (output_dir / "sweep.json").write_text(json.dumps(contents, indent=1) + "\n")
    return records


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    defaults = dataclasses.asdict(SweepConfig())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    for name, default in defaults.items():
        flag = "--" + name.replace("_", "-")
        if name == "wavelengths":
            parser.add_argument(flag, type=float, nargs="+", default=list(default))
        elif name == "loss":
            parser.add_argument(flag, choices=problem.LOSS_NAMES, default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return parser.parse_args()


def main() -> None:
    """Run a sweep from the command line."""
    args = parse_args()
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(SweepConfig)}
    config = SweepConfig(**{**values, "wavelengths": tuple(args.wavelengths)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with lock.simulation_lock():
        records = run(config, args.output_dir)
    for record in records:
        print(record["seed"], round(record["binarized_metric"], 4))


if __name__ == "__main__":
    main()
