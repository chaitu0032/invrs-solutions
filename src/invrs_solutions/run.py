"""Run an optimiser on an invrs-gym challenge and record the outcome.

uv run python -m invrs_solutions.run <challenge> [--steps N] [--optimizer NAME]
"""

import argparse
import contextlib
import dataclasses
import os
import time
from pathlib import Path
from typing import Any

DEFAULT_THREADS = "2"
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, DEFAULT_THREADS)

import jax  # noqa: E402

from invrs_solutions import (  # noqa: E402
    challenges,
    designs,
    fdfd_solver,
    locking,
    objective,
    optimizers,
    records,
)

PyTree = Any
DEFAULT_RESULTS_DIR = Path("results")


@dataclasses.dataclass(frozen=True)
class Step:
    """The outcome of one optimisation step, for the continuous-valued design."""

    step: int
    stage: str
    loss: float
    eval_metric: float
    seconds: float


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """The outcome for a fully binary design, on the challenge's default grid."""

    params: PyTree
    response: Any
    aux: Any
    loss: float
    eval_metric: float
    minimum_width: int
    minimum_spacing: int


def optimize(
    challenge: Any, params: PyTree, stages: list[optimizers.Stage]
) -> tuple[PyTree, list[Step]]:
    """Run `stages` in order and return the final physical params and step history.

    Each stage passes on the variables of its lowest-loss step.
    """
    variables, history = params, []
    for stage in stages:
        variables, steps = _run_stage(challenge, variables, stage, len(history))
        history = history + steps
    return stages[-1].to_params(variables), history


def _run_stage(
    challenge: Any, variables: PyTree, stage: optimizers.Stage, offset: int
) -> tuple[PyTree, list[Step]]:
    value_and_grad = objective.make_value_and_grad(challenge, stage.to_params)
    state = stage.optimizer.init(variables)
    best_loss, best, history = float("inf"), variables, []
    for i in range(stage.steps):
        start = time.perf_counter()
        current = stage.optimizer.params(state)
        (loss, metric), grad = value_and_grad(current)
        state = stage.optimizer.update(grad=grad, value=loss, params=current, state=state)
        jax.block_until_ready(state)
        step = Step(
            offset + i, stage.label, float(loss), float(metric), time.perf_counter() - start
        )
        history = [*history, step]
        print(
            f"{step.step:4d} {step.stage:9s} loss={step.loss:.5g} "
            f"eval={step.eval_metric:+.4f} {step.seconds:.1f}s",
            flush=True,
        )
        if step.loss < best_loss:
            best_loss, best = step.loss, current
    return best, history


def evaluate(challenge: Any, params: PyTree) -> Evaluation:
    """Binarise `params` and evaluate the result."""
    binary = designs.binarize(params)
    response, aux = challenge.component.response(binary)
    width, spacing = designs.length_scale(binary)
    return Evaluation(
        params=binary,
        response=response,
        aux=aux,
        loss=float(challenge.loss(response)),
        eval_metric=float(challenge.eval_metric(response)),
        minimum_width=width,
        minimum_spacing=spacing,
    )


def run(
    challenge_name: str,
    optimizer: str = optimizers.DENSITY_LBFGSB,
    steps: int = 100,
    seed: int = 0,
    *,
    grid_nm: int | None = None,
    init_from: Path | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    **stage_options: Any,
) -> records.Record:
    """Optimise a challenge, then save and return a record of the binary design."""
    start = time.perf_counter()
    if challenges.is_ceviche(challenge_name):
        fdfd_solver.install()
    challenge = challenges.make(challenge_name, grid_nm)
    params = challenge.component.init(jax.random.PRNGKey(seed))
    if init_from is not None:
        params = designs.load(init_from, like=params)
    stages = optimizers.make_stages(optimizer, steps, **stage_options)
    params, history = optimize(challenge, params, stages)

    final_challenge = challenge if grid_nm is None else challenges.make(challenge_name)
    if grid_nm is not None:
        like = final_challenge.component.init(jax.random.PRNGKey(seed))
        params = designs.resize_params(params, like)
    evaluation = evaluate(final_challenge, params)
    return records.write(
        results_dir=results_dir,
        challenge_name=challenge_name,
        challenge=final_challenge,
        optimizer=optimizer,
        seed=seed,
        grid_nm=grid_nm,
        init_from=init_from,
        history=history,
        params=params,
        evaluation=evaluation,
        runtime_s=time.perf_counter() - start,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenge", choices=challenges.NAMES)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--optimizer", choices=optimizers.NAMES, default=optimizers.DENSITY_LBFGSB)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grid-nm", type=int, help="coarser grid for full ceviche challenges")
    parser.add_argument("--init-from", type=Path, help="npz file with starting parameters")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--betas", type=float, nargs="+", default=optimizers.DEFAULT_BETAS)
    parser.add_argument("--penalty", type=float, default=optimizers.DEFAULT_PENALTY)
    parser.add_argument("--learning-rate", type=float, default=optimizers.DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="allow parallel runs; only for machines that are not shared",
    )
    args = parser.parse_args()
    if args.optimizer == optimizers.LEVELSET_LBFGSB and not args.no_lock:
        parser.error("levelset_lbfgsb can need about 14 GB; run it on an unshared machine")
    if challenges.is_ceviche(args.challenge):
        jax.config.update("jax_enable_x64", True)  # The FDFD solver is 64-bit already.
    lock = contextlib.nullcontext() if args.no_lock else locking.simulation_lock()
    with lock:
        record = run(
            args.challenge,
            args.optimizer,
            args.steps,
            args.seed,
            grid_nm=args.grid_nm,
            init_from=args.init_from,
            results_dir=args.results_dir,
            betas=tuple(args.betas),
            penalty=args.penalty,
            learning_rate=args.learning_rate,
        )
    print(record)


if __name__ == "__main__":
    main()
