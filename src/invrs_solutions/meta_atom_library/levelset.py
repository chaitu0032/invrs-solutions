"""Level-set fine-tuning of a meta-atom library, in short resumable segments.

Complements `optimize.py` where a run is too long for a single hold of the simulation
lock: the optimizer state, including the L-BFGS history, is saved when the time limit
is reached and restored with `--resume`.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from collections.abc import Callable
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
from totypes import json_utils

from invrs_solutions.meta_atom_library import lock, problem

StepFn = Callable[[Any], tuple[Any, Any, jax.Array, jax.Array]]


@dataclasses.dataclass(frozen=True)
class LevelsetConfig:
    """Settings of a level-set optimization run."""

    penalty: float = 1.0
    smoothing_factor: int = 2
    length_scale: int = 0
    steps: int = 30
    max_seconds: float = 270.0
    seed: int = 0
    num_terms: int = 100
    wavelengths: tuple[float, ...] = problem.DEFAULT_WAVELENGTHS
    loss: str = "relative"
    wavelength_chunk: int = 0


@dataclasses.dataclass(frozen=True)
class Progress:
    """Best design so far, with the state needed to continue the run."""

    state: Any
    best_params: problem.Params
    history: tuple[dict[str, float], ...] = ()

    @property
    def best_loss(self) -> float:
        """Return the lowest loss in the history."""
        return min((entry["loss"] for entry in self.history), default=float("inf"))


def with_length_scale(params: problem.Params, length_scale: int) -> problem.Params:
    """Return params declaring the given minimum width and spacing, if nonzero."""
    if length_scale == 0:
        return params
    density = dataclasses.replace(
        params["density"], minimum_width=length_scale, minimum_spacing=length_scale
    )
    return {**params, "density": density}


def build_optimizer(config: LevelsetConfig) -> Any:
    """Return the level-set optimizer described by `config`."""
    return invrs_opt.levelset_lbfgsb(
        penalty=config.penalty, smoothing_factor=config.smoothing_factor
    )


def build_step(config: LevelsetConfig, optimizer: Any) -> StepFn:
    """Return a jitted function that evaluates the current design and updates."""
    challenge = problem.build_challenge(config.num_terms, config.wavelengths)
    loss_fn = problem.build_loss(config.loss, challenge)

    def objective(params: problem.Params) -> tuple[jax.Array, jax.Array]:
        response = problem.simulate(challenge, params, config.wavelength_chunk)
        return loss_fn(response), challenge.eval_metric(response)

    @jax.jit
    def step_fn(state: Any) -> tuple[Any, Any, jax.Array, jax.Array]:
        params = optimizer.params(state)
        (loss, metric), grad = jax.value_and_grad(objective, has_aux=True)(params)
        state = optimizer.update(grad=grad, value=loss, params=params, state=state)
        return state, params, loss, metric

    return step_fn


def start(
    config: LevelsetConfig, optimizer: Any, init_params: problem.Params | None
) -> Progress:
    """Return the initial progress from a design, or from a random one if `None`."""
    if init_params is None:
        challenge = problem.build_challenge(config.num_terms, config.wavelengths)
        init_params = challenge.component.init(jax.random.PRNGKey(config.seed))
    params = with_length_scale(init_params, config.length_scale)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    return Progress(state=optimizer.init(params), best_params=params)


def advance(
    config: LevelsetConfig, step_fn: StepFn, progress: Progress, begin: float
) -> Progress:
    """Step until `config.steps` total steps or the time limit is reached."""
    slowest = 0.0
    while len(progress.history) < config.steps:
        step_begin = time.monotonic()
        if step_begin - begin + slowest > config.max_seconds:
            break
        state, params, loss, metric = step_fn(progress.state)
        entry = {
            "step": len(progress.history),
            "loss": float(loss),
            "eval_metric": float(metric),
            "seconds": round(time.monotonic() - begin, 2),
        }
        print(json.dumps(entry), flush=True)
        improved = entry["loss"] < progress.best_loss
        progress = Progress(
            state=state,
            best_params=params if improved else progress.best_params,
            history=(*progress.history, entry),
        )
        slowest = max(slowest, time.monotonic() - step_begin)
    return progress


def save(
    output_dir: pathlib.Path, config: LevelsetConfig, init: str, progress: Progress
) -> None:
    """Save the best design, the history, and the optimizer state."""
    problem.save_params(progress.best_params, output_dir / "params.json")
    record = {
        "config": dataclasses.asdict(config),
        "init": init,
        "history": progress.history,
        "peak_memory_gb": problem.peak_memory_gb(),
    }
    (output_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    (output_dir / "state.json").write_text(json_utils.json_from_pytree(progress.state))


def load(output_dir: pathlib.Path) -> tuple[Progress, str]:
    """Load progress saved by `save`, and the description of its initial design."""
    record = json.loads((output_dir / "run.json").read_text())
    state = json_utils.pytree_from_json((output_dir / "state.json").read_text())
    progress = Progress(
        state=jax.tree_util.tree_map(jnp.asarray, state),
        best_params=problem.load_params(output_dir / "params.json"),
        history=tuple(record["history"]),
    )
    return progress, record["init"]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    defaults = LevelsetConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init", type=pathlib.Path, help="Design to start from.")
    group.add_argument("--resume", action="store_true", help="Continue output-dir.")
    parser.add_argument("--loss", choices=problem.LOSS_NAMES, default=defaults.loss)
    parser.add_argument(
        "--wavelengths", type=float, nargs="+", default=list(defaults.wavelengths)
    )
    for name in ("penalty", "max_seconds"):
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=float, default=getattr(defaults, name))
    for name in (
        "smoothing_factor",
        "length_scale",
        "steps",
        "seed",
        "num_terms",
        "wavelength_chunk",
    ):
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=int, default=getattr(defaults, name))
    return parser.parse_args()


def main() -> None:
    """Run or continue a level-set optimization from the command line."""
    args = parse_args()
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(LevelsetConfig)}
    config = LevelsetConfig(**{**values, "wavelengths": tuple(args.wavelengths)})
    optimizer = build_optimizer(config)
    init_params = problem.load_params(args.init) if args.init else None
    with lock.simulation_lock():
        begin = time.monotonic()
        if args.resume:
            progress, init = load(args.output_dir)
        else:
            progress = start(config, optimizer, init_params)
            init = str(args.init) if args.init else "random"
        step_fn = build_step(config, optimizer)
        progress = advance(config, step_fn, progress, begin)
        held = time.monotonic() - begin
    save(args.output_dir, config, init, progress)
    print(json.dumps({"lock_held_seconds": round(held, 1)}))


if __name__ == "__main__":
    main()
