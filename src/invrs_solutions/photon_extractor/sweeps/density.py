"""Baseline sweep: `density_lbfgsb` at fixed beta and with beta continuation.

Run one configuration with:

    python -m invrs_solutions.photon_extractor.sweeps.density \
        --config continuation_2_4_8_16 --terms 400 --grid 0.01 --out OUT_DIR
"""

import argparse
import json
import math
import pathlib
from collections.abc import Sequence

import jax

from invrs_solutions.photon_extractor import guard, optimize, problem
from invrs_solutions.photon_extractor.stages import Stage, density_stage

FIXED_BETAS = (2.0, 4.0, 8.0)
SCHEDULES = {
    "continuation_2_8": (2.0, 8.0),
    "continuation_2_4_8_16": (2.0, 4.0, 8.0, 16.0),
    "continuation_4_8_16_32": (4.0, 8.0, 16.0, 32.0),
}


def make_stages(betas: Sequence[float], total_steps: int) -> tuple[Stage, ...]:
    """Split `total_steps` across `betas`, giving earlier stages any remainder."""
    if total_steps < len(betas):
        raise ValueError(f"{total_steps} steps cannot cover {len(betas)} stages.")
    share, extra = divmod(total_steps, len(betas))
    return tuple(
        density_stage(f"beta_{beta:g}", beta, share + (index < extra))
        for index, beta in enumerate(betas)
    )


def configurations(total_steps: int = 120) -> dict[str, tuple[Stage, ...]]:
    """Return every named configuration, each using `total_steps` evaluations."""
    fixed = {f"fixed_{beta:g}": (beta,) for beta in FIXED_BETAS}
    return {
        name: make_stages(betas, total_steps)
        for name, betas in {**fixed, **SCHEDULES}.items()
    }


def config_names() -> tuple[str, ...]:
    """Return the names accepted by `configurations`."""
    return tuple(f"fixed_{beta:g}" for beta in FIXED_BETAS) + tuple(SCHEDULES)


def run(args: argparse.Namespace) -> dict:
    """Optimise, save the run, and re-score the binary design at `rescore_terms`."""
    with guard.simulation_slot():
        challenge = problem.make_challenge(args.terms, args.grid)
        initial = challenge.component.init(jax.random.PRNGKey(args.seed))
        result = optimize.run_stages(
            challenge,
            initial,
            configurations(args.steps)[args.config],
            time_budget_s=args.time_budget,
            log=lambda line: print(line, flush=True),
        )
        settings = {
            key: str(value) if isinstance(value, pathlib.Path) else value
            for key, value in vars(args).items()
            if value != math.inf
        }
        record = optimize.save_run(result, challenge, settings, args.out)
        binary = problem.binarize(result.params)
        rescored = []
        for terms in args.rescore_terms:
            jax.clear_caches()
            if guard.memory_exceeded():
                rescored.append({"requested_terms": terms, "skipped": "memory limit"})
                continue
            finer = problem.make_challenge(terms, args.grid)
            rescored.append(problem.evaluate(binary, finer))
        updated = {
            **record,
            "binary_rescored": rescored,
            "peak_rss_gb": round(guard.peak_rss_gb(), 2),
        }
        (args.out / "run.json").write_text(json.dumps(updated, indent=1))
    return updated


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=config_names(), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--terms", type=int, default=1200)
    parser.add_argument("--grid", type=float, default=problem.DEFAULT_GRID_UM)
    parser.add_argument("--time-budget", type=float, default=math.inf)
    parser.add_argument("--rescore-terms", type=int, nargs="*", default=[])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser.parse_args(argv)


def main() -> None:
    """Run one configuration and print its headline scores."""
    record = run(parse_args())
    print(
        "continuous",
        record["continuous"]["eval_metric"],
        "binary",
        record["binary"]["eval_metric"],
        "rescored",
        [(r.get("num_terms"), r.get("eval_metric")) for r in record["binary_rescored"]],
        "stop",
        record["stop_reason"],
        "peak GB",
        record["peak_rss_gb"],
    )


if __name__ == "__main__":
    main()
