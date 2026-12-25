"""Discrete refinement of nearly-binary ceviche designs within the length-scale limits.

uv run python -m invrs_solutions.refine <challenge> --init-from <run_dir>/params.npz

The design is a binary mask, and moves set small groups of pixels, with their symmetry
partners, solid or void. Moves are scored exactly but without simulation, using a Green's
matrix between the pixels that may move (see `refine_waves`). These are all pixels of small
designs, and the feature boundaries of large ones. Each round ends with a simulation, and
only simulated improvements are kept (see `refine_search`).
The best design is saved after each improvement, so a stopped run can be continued.
"""

import argparse
import contextlib
import dataclasses
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "2")

import jax
import numpy as np

from invrs_solutions import (
    challenges,
    designs,
    fdfd_solver,
    locking,
    records,
    refine_search,
    refine_waves,
    run,
)
from invrs_solutions.refine_search import DEFAULT_OPTIONS, Options

PyTree = Any
OPTIMIZER_NAME = "refine"
CHECKPOINT_DIR = "checkpoints"


@dataclasses.dataclass(frozen=True)
class Refinement:
    """A refined binary design, with one entry per simulation in `history` and `rounds`."""

    params: PyTree
    eval_metric: float
    history: tuple[run.Step, ...]
    rounds: tuple[refine_search.Round, ...]


def refine(
    challenge: Any,
    params: PyTree,
    max_simulations: int,
    seed: int = 0,
    options: Options = DEFAULT_OPTIONS,
) -> PyTree:
    """Return a binary design meeting the length scales, with the eval metric maximised."""
    return refine_with_history(challenge, params, max_simulations, seed, options).params


def refine_with_history(
    challenge: Any,
    params: PyTree,
    max_simulations: int,
    seed: int = 0,
    options: Options = DEFAULT_OPTIONS,
    save: Callable[[PyTree], None] = lambda params: None,
) -> Refinement:
    """As `refine`, also returning its history, and calling `save` with each new best."""
    found = designs.densities(params)
    if len(found) != 1:
        raise ValueError(f"Expected one density, got {len(found)}.")
    density = found[0]
    history: list[run.Step] = []
    rounds: list[refine_search.Round] = []

    def to_params(mask: np.ndarray) -> PyTree:
        array = np.where(mask, density.upper_bound, density.lower_bound).reshape(density.shape)
        return designs.map_densities(lambda d: designs.with_array(d, array), params)

    def report(result: refine_search.Round, state: refine_waves.State) -> None:
        loss = refine_waves.loss(challenge, state)
        step = run.Step(len(history), result.stage, loss, result.simulated_metric, result.seconds)
        history.append(step)
        rounds.append(result)
        print(_describe(len(rounds), result), flush=True)
        if result.is_best:
            save(to_params(state.mask))

    problem = refine_waves.make_problem(
        challenge, density, fdfd_solver.install(), options.clean_size
    )
    mask = designs.solid_mask(density).ravel()
    best = refine_search.optimize(problem, mask, max_simulations, seed, options, report)
    refined = to_params(best.mask)
    width, spacing = designs.length_scale(refined)
    if width < density.minimum_width or spacing < density.minimum_spacing:
        raise RuntimeError(f"The refined design has width {width} and spacing {spacing}.")
    return Refinement(refined, best.metric, tuple(history), tuple(rounds))


def _describe(number: int, result: refine_search.Round) -> str:
    change = result.simulated_metric - result.previous_metric
    predicted = result.predicted_metric - result.previous_metric
    return (
        f"{number:4d} {result.stage:14s} eval={result.simulated_metric:+.5f} "
        f"change={change:+.5f} predicted={predicted:+.5f} changed={result.changed} "
        f"limit={result.limit} violations={result.violations} "
        f"{'best ' if result.is_best else ''}{result.seconds:.1f}s"
    )


def run_refinement(
    challenge_name: str,
    init_from: Path,
    max_simulations: int,
    seed: int = 0,
    results_dir: Path = run.DEFAULT_RESULTS_DIR,
    options: Options = DEFAULT_OPTIONS,
    grid_nm: int | None = None,
    shift_nm: float | None = None,
) -> records.Record:
    """Refine a saved design, then save and return a record of the result.

    With `grid_nm`, a full ceviche challenge is refined on that coarser grid. The result is
    then resampled, evaluated and recorded on the default grid, on which its features may be
    slightly too small; refining it there repairs them.

    With `shift_nm`, the design is refined for the worst score of the spectrum moved by this
    much either way (see `challenges.make`), and recorded with its score on the default challenge.

    Until then, the best design so far is in `<results_dir>/<challenge>/checkpoints`.
    """
    start = time.perf_counter()
    if not challenges.is_ceviche(challenge_name):
        raise ValueError(f"Only ceviche challenges are supported, got {challenge_name!r}.")
    challenge = challenges.make(challenge_name, grid_nm, shift_nm)
    key = jax.random.PRNGKey(seed)
    like = challenge.component.init(key)
    params = designs.load(init_from, like=like)
    checkpoint = _checkpoint_path(results_dir / challenge_name, init_from, seed)
    print(f"Best design so far: {checkpoint}", flush=True)
    refinement = refine_with_history(
        challenge,
        params,
        max_simulations,
        seed,
        options,
        save=lambda best: _save_atomically(checkpoint, best),
    )
    evaluation = run.evaluate(challenge, refinement.params)
    if not np.isclose(evaluation.eval_metric, refinement.eval_metric, rtol=1e-3, atol=1e-3):
        raise RuntimeError(
            f"The gym gives an eval metric of {evaluation.eval_metric}, "
            f"but refinement gave {refinement.eval_metric}."
        )
    if grid_nm is not None or shift_nm is not None:
        print(
            f"Eval metric with grid_nm={grid_nm}, shift_nm={shift_nm}: {evaluation.eval_metric}",
            flush=True,
        )
        challenge = challenges.make(challenge_name)
        resampled = designs.resize_params(refinement.params, challenge.component.init(key))
        evaluation = run.evaluate(challenge, designs.binarize(resampled))
    record = records.write(
        results_dir=results_dir,
        challenge_name=challenge_name,
        challenge=challenge,
        optimizer=OPTIMIZER_NAME,
        seed=seed,
        grid_nm=grid_nm,
        init_from=init_from,
        history=list(refinement.history),
        params=evaluation.params,
        evaluation=evaluation,
        runtime_s=time.perf_counter() - start,
    )
    run_dir = results_dir / challenge_name / record.run_id
    _finish(run_dir, refinement, checkpoint, grid_nm)
    return record


def _finish(run_dir: Path, refinement: Refinement, checkpoint: Path, grid_nm: int | None) -> None:
    records.append_csv(run_dir / "rounds.csv", list(refinement.rounds))
    if grid_nm is None:
        checkpoint.unlink()  # The record holds the same design.
    else:
        checkpoint.replace(run_dir / f"params_{grid_nm}nm.npz")


def _checkpoint_path(directory: Path, init_from: Path, seed: int) -> Path:
    """Return a path that is distinct for processes running at the same time."""
    name = f"{init_from.parent.name}-refine-s{seed}-{os.getpid()}.npz"
    return directory / CHECKPOINT_DIR / name


def _save_atomically(path: Path, params: PyTree) -> None:
    """Save parameters so that `path` is always a complete file."""
    partial = path.with_name(f"partial-{path.name}")
    designs.save(partial, params)
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = [name for name in challenges.NAMES if challenges.is_ceviche(name)]
    parser.add_argument("challenge", choices=names)
    parser.add_argument("--init-from", type=Path, required=True, help="npz file to refine")
    parser.add_argument("--max-simulations", type=int, default=10)
    parser.add_argument("--max-hours", type=float, default=float("inf"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=run.DEFAULT_RESULTS_DIR)
    parser.add_argument("--steps", type=int, default=Options.steps, help="search steps per round")
    parser.add_argument("--temperature", type=float, default=Options.temperature)
    parser.add_argument(
        "--green-pixels",
        type=int,
        default=Options.green_pixels,
        help="most boundary pixels to move per round of a full-size design",
    )
    parser.add_argument(
        "--first-order",
        action="store_true",
        help="faster but less accurate rounds for full-size designs",
    )
    parser.add_argument(
        "--max-changed",
        type=int,
        default=Options.max_changed,
        help="first trust region in pixels, with --first-order",
    )
    parser.add_argument("--pool", type=int, default=Options.pool, help="moves per selection")
    parser.add_argument("--grid-nm", type=int, help="coarser grid, for full ceviche challenges")
    parser.add_argument(
        "--shift-nm",
        type=float,
        help="optimise the worst score of the spectrum moved by this much either way",
    )
    parser.add_argument(
        "--clean-size",
        type=int,
        help="minimum feature size in pixels with no edge roughness ignored; "
        "stricter than the challenge's own rule",
    )
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="allow parallel runs; only for machines that are not shared",
    )
    args = parser.parse_args()
    options = Options(
        steps=args.steps,
        temperature=args.temperature,
        green_pixels=args.green_pixels,
        first_order=args.first_order,
        max_changed=args.max_changed,
        pool=args.pool,
        max_seconds=3600 * args.max_hours,
        clean_size=args.clean_size,
    )
    jax.config.update("jax_enable_x64", True)
    with contextlib.nullcontext() if args.no_lock else locking.simulation_lock():
        record = run_refinement(
            args.challenge,
            args.init_from,
            args.max_simulations,
            args.seed,
            args.results_dir,
            options,
            args.grid_nm,
            args.shift_nm,
        )
    print(record)


if __name__ == "__main__":
    main()
