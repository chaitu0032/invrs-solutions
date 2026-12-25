"""Solve a full-resolution ceviche challenge by optimising on successively finer grids.

    uv run python -m invrs_solutions.pipeline ceviche_mode_converter --seed 0

Coarse grids are cheap but have more numerical dispersion, so each design is optimised
again on the next grid. Every level is recorded, evaluated on the challenge's 10 nm grid.
"""

import argparse
import contextlib
import dataclasses
from pathlib import Path

from invrs_solutions import run  # Imported first, as it caps the number of threads.

import jax  # isort: skip

from invrs_solutions import challenges, locking, optimizers, records


@dataclasses.dataclass(frozen=True)
class Level:
    """One grid of the pipeline; `grid_nm=None` is the challenge's default grid."""

    grid_nm: int | None
    steps: int
    betas: tuple[float, ...]


DEFAULT_LEVELS = (
    Level(40, 100, (4.0, 8.0, 16.0, 32.0)),
    Level(20, 50, (16.0, 32.0)),
    Level(None, 30, (32.0, 64.0)),
)


def solve(
    challenge_name: str,
    seed: int = 0,
    levels: tuple[Level, ...] = DEFAULT_LEVELS,
    results_dir: Path = run.DEFAULT_RESULTS_DIR,
    init_from: Path | None = None,
) -> list[records.Record]:
    """Optimise on each of `levels` in order, and return the record of each."""
    results: list[records.Record] = []
    for level in levels:
        record = run.run(
            challenge_name,
            optimizers.DENSITY_LBFGSB,
            level.steps,
            seed,
            grid_nm=level.grid_nm,
            init_from=init_from,
            results_dir=results_dir,
            betas=level.betas,
        )
        print(record, flush=True)
        init_from = results_dir / challenge_name / record.run_id / "params.npz"
        results = [*results, record]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = [n for n in challenges.NAMES if challenges.has_grid_option(n)]
    parser.add_argument("challenge", choices=names)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-level", type=int, default=0, help="number of levels to skip")
    parser.add_argument("--end-level", type=int, default=len(DEFAULT_LEVELS))
    parser.add_argument("--step-scale", type=float, default=1.0, help="multiplies step counts")
    parser.add_argument("--init-from", type=Path, help="npz file with starting parameters")
    parser.add_argument("--results-dir", type=Path, default=run.DEFAULT_RESULTS_DIR)
    parser.add_argument("--no-lock", action="store_true", help="allow parallel runs")
    args = parser.parse_args()
    levels = tuple(
        dataclasses.replace(level, steps=max(1, round(level.steps * args.step_scale)))
        for level in DEFAULT_LEVELS[args.start_level : args.end_level]
    )
    if not levels:
        parser.error("no levels selected")
    jax.config.update("jax_enable_x64", True)
    with contextlib.nullcontext() if args.no_lock else locking.simulation_lock():
        solve(args.challenge, args.seed, levels, args.results_dir, args.init_from)


if __name__ == "__main__":
    main()
