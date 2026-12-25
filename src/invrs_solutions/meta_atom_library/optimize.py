"""Optimize the meta-atom library with an invrs-opt optimizer."""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any

import invrs_opt
import jax
import optax

from invrs_solutions.meta_atom_library import lock, problem

OPTIMIZERS = ("density_lbfgsb", "levelset_lbfgsb", "density_adam")


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """Settings of a single-stage optimization run."""

    optimizer: str = "density_lbfgsb"
    beta: float = 4.0
    penalty: float = 1.0
    learning_rate: float = 0.02
    steps: int = 100
    seed: int = 0
    num_terms: int = 100
    wavelengths: tuple[float, ...] = problem.DEFAULT_WAVELENGTHS
    loss: str = "gym"


def build_optimizer(config: RunConfig) -> Any:
    """Return the invrs-opt optimizer named in `config`."""
    if config.optimizer == "density_lbfgsb":
        return invrs_opt.density_lbfgsb(beta=config.beta)
    if config.optimizer == "levelset_lbfgsb":
        return invrs_opt.levelset_lbfgsb(penalty=config.penalty)
    if config.optimizer == "density_adam":
        return invrs_opt.density_wrapped_optax(
            optax.adam(config.learning_rate), beta=config.beta
        )
    raise ValueError(f"Unknown optimizer {config.optimizer!r}.")


def run(
    config: RunConfig, init_params: problem.Params | None = None, log_every: int = 10
) -> tuple[problem.Params, list[dict[str, float]]]:
    """Run the optimization, returning the lowest-loss params and the history."""
    challenge = problem.build_challenge(config.num_terms, config.wavelengths)
    loss_fn = problem.build_loss(config.loss, challenge)
    optimizer = build_optimizer(config)

    def objective(params: problem.Params) -> tuple[jax.Array, jax.Array]:
        response, _ = challenge.component.response(params)
        return loss_fn(response), challenge.eval_metric(response)

    @jax.jit
    def step_fn(state: Any) -> tuple[Any, Any, jax.Array, jax.Array]:
        params = optimizer.params(state)
        (loss, metric), grad = jax.value_and_grad(objective, has_aux=True)(params)
        state = optimizer.update(grad=grad, value=loss, params=params, state=state)
        return state, params, loss, metric

    if init_params is None:
        init_params = challenge.component.init(jax.random.PRNGKey(config.seed))
    state = optimizer.init(init_params)
    best_loss, best_params = float("inf"), init_params
    history: list[dict[str, float]] = []
    start = time.monotonic()
    for i in range(config.steps):
        state, params, loss, metric = step_fn(state)
        entry = {
            "step": i,
            "loss": float(loss),
            "eval_metric": float(metric),
            "seconds": round(time.monotonic() - start, 2),
        }
        history = [*history, entry]
        if entry["loss"] < best_loss:
            best_loss, best_params = entry["loss"], params
        if i % log_every == 0 or i == config.steps - 1:
            print(json.dumps(entry), flush=True)
    return best_params, history


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    defaults = RunConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--init", type=pathlib.Path, help="Design to start from.")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default=defaults.optimizer)
    parser.add_argument("--loss", choices=problem.LOSS_NAMES, default=defaults.loss)
    parser.add_argument(
        "--wavelengths", type=float, nargs="+", default=list(defaults.wavelengths)
    )
    for name in ("beta", "penalty", "learning_rate"):
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=float, default=getattr(defaults, name))
    for name in ("steps", "seed", "num_terms"):
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=int, default=getattr(defaults, name))
    return parser.parse_args()


def main() -> None:
    """Run an optimization from the command line and save its outputs."""
    args = parse_args()
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(RunConfig)}
    config = RunConfig(**{**values, "wavelengths": tuple(args.wavelengths)})
    init = problem.load_params(args.init) if args.init else None
    with lock.simulation_lock():
        params, history = run(config, init)
    problem.save_params(params, args.output_dir / "params.json")
    record = {
        "config": dataclasses.asdict(config),
        "init": str(args.init) if args.init else "random",
        "history": history,
    }
    (args.output_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
