"""Adam with a filter-and-project density and stepped beta (continuation).

Example:
    python -m invrs_solutions.photon_extractor.sweeps.adam --config lr0.03_b2-4-8-16 \
        --init rings --terms 300 --grid 0.01 --out results/photon_extractor/runs/adam_x
"""

import argparse
import json
import pathlib

from invrs_solutions.photon_extractor import guard, initial, optimize, problem
from invrs_solutions.photon_extractor.stages import Stage, adam_stage

LEARNING_RATES = (0.01, 0.03, 0.1)
BETA_SCHEDULES: dict[str, tuple[float, ...]] = {
    "b4": (4.0,),
    "b2-4-8-16": (2.0, 4.0, 8.0, 16.0),
    "b2-8-32": (2.0, 8.0, 32.0),
}
DEFAULT_TOTAL_STEPS = 120


def _stages(
    learning_rate: float, betas: tuple[float, ...], total_steps: int
) -> tuple[Stage, ...]:
    """Return one Adam stage per beta, sharing `total_steps` evenly."""
    steps = max(1, total_steps // len(betas))
    return tuple(
        adam_stage(f"adam_lr{learning_rate:g}_beta{beta:g}", learning_rate, beta, steps)
        for beta in betas
    )


def configurations(
    total_steps: int = DEFAULT_TOTAL_STEPS,
) -> dict[str, tuple[Stage, ...]]:
    """Return every learning-rate and beta-schedule pairing, by name."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be positive, got {total_steps}.")
    return {
        f"lr{rate:g}_{name}": _stages(rate, betas, total_steps)
        for rate in LEARNING_RATES
        for name, betas in BETA_SCHEDULES.items()
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=sorted(configurations()), required=True)
    parser.add_argument("--init", choices=sorted(initial.INITIALIZERS), default="noise")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--terms", type=int, default=1200)
    parser.add_argument("--grid", type=float, default=problem.DEFAULT_GRID_UM)
    parser.add_argument("--steps", type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument("--time-budget", type=float, default=float("inf"))
    parser.add_argument(
        "--score-terms",
        type=int,
        nargs="*",
        default=[],
        help="Extra term counts, ascending, at which to re-score the binary design.",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    return parser.parse_args()


def _rescore(
    result: optimize.RunResult, args: argparse.Namespace
) -> list[dict[str, object]]:
    """Score the binary design at each extra term count, saving as it goes."""
    scores: list[dict[str, object]] = []
    for terms in sorted(args.score_terms):
        if guard.memory_exceeded():
            print(f"Skipping {terms} terms: peak {guard.peak_rss_gb():.2f} GB")
            break
        challenge = problem.make_challenge(terms, args.grid)
        score = problem.evaluate(problem.binarize(result.params), challenge)
        scores = [*scores, {**score, "peak_rss_gb": round(guard.peak_rss_gb(), 2)}]
        (args.out / "rescore.json").write_text(json.dumps(scores, indent=1))
        print(
            json.dumps({"terms": terms, "eval_metric": score["eval_metric"]}),
            flush=True,
        )
    return scores


def main() -> None:
    """Run one configuration while holding the machine's simulation slot."""
    args = _parse_args()
    settings = {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
        if value != float("inf")
    }
    with guard.simulation_slot():
        challenge = problem.make_challenge(args.terms, args.grid)
        result = optimize.run_stages(
            challenge,
            initial.make_initial(args.init, challenge, args.seed),
            configurations(args.steps)[args.config],
            time_budget_s=args.time_budget,
            log=lambda line: print(line, flush=True),
        )
        record = optimize.save_run(
            result, challenge, {"optimizer": "adam", **settings}, args.out
        )
        print(
            json.dumps(
                {
                    "continuous": record["continuous"]["eval_metric"],
                    "binary": record["binary"]["eval_metric"],
                    "stop_reason": record["stop_reason"],
                    "seconds": record["seconds"],
                }
            ),
            flush=True,
        )
        _rescore(result, args)


if __name__ == "__main__":
    main()
