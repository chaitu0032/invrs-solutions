"""Runs a list of searches in a fixed time, then repairs, fine-tunes and scores.

Searches may use fewer Fourier terms or a coarser grid. Every score used for ranking
comes from the unmodified challenge at its default settings, on verified legal designs.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from invrs_solutions.photon_extractor import (
    initial,
    models,
    optimize,
    problem,
    study,
)
from invrs_solutions.photon_extractor.sweeps import lowmem_levelset, neural, population

MIN_RUN_S = 300.0
FILTERED = ("density", "adam")  # Families whose filter follows the feature limits.


@dataclasses.dataclass(frozen=True)
class Search:
    """One search; `steps` counts simulator calls."""

    family: str
    config: str
    seed: int
    steps: int
    init: str = "noise"
    filter_px: int | None = None  # Filter width; None means the 50 nm limit.

    @property
    def name(self) -> str:
        """Return a folder-safe identifier."""
        width = "" if self.filter_px is None else f"_f{self.filter_px}"
        return f"{self.family}_{self.config}_{self.init}_s{self.seed}{width}"


@dataclasses.dataclass(frozen=True)
class Plan:
    """Settings shared by all searches in a job, and the searches themselves."""

    searches: tuple[Search, ...]
    hours: float
    starts: tuple[str, ...] = ()  # Runs already in the output folder, to fine-tune.
    terms: int = 1200
    grid_um: float = problem.DEFAULT_GRID_UM
    cases: tuple[models.Case, ...] = ()  # Averaged over; empty means `terms` only.
    finish_top: int = 2
    finish_steps: int = 40
    finish_share: float = 0.3
    finish_from: str = "design"  # "design" (unrepaired) or "legal" (repaired).
    finish_options: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    score_terms: int = 1200  # Lower only in smoke tests, whose scores mean nothing.


def load_plan(path: pathlib.Path) -> Plan:
    """Read a plan; unknown keys raise, so typing errors do not pass silently."""
    raw: dict[str, Any] = json.loads(path.read_text())
    searches = tuple(Search(**item) for item in raw.pop("searches"))
    cases = tuple(models.Case(**item) for item in raw.pop("cases", ()))
    starts = tuple(raw.pop("starts", ()))
    plan = Plan(searches=searches, cases=cases, starts=starts, **raw)
    if plan.finish_from not in ("design", "legal"):
        raise ValueError(f"finish_from must be design or legal: {plan.finish_from!r}")
    ignoring = [s.name for s in searches if s.filter_px and s.family not in FILTERED]
    if ignoring:
        raise ValueError(f"These searches have no filter to widen: {ignoring}")
    return plan


def run_search(
    search: Search,
    plan: Plan,
    challenge: Any,
    step: Callable[..., Any],
    budget_s: float,
) -> optimize.RunResult:
    """Run one search of any family."""

    def log(line: str) -> None:
        print(search.name, line, flush=True)

    if search.family == "neural":
        options = neural.configurations()[search.config]
        return neural.optimize_design(
            challenge, search.seed, search.steps, budget_s, log, step, **options
        )
    if search.family == "population":
        evaluate = population.evaluator(challenge)
        return population.search(
            challenge, search.seed, search.steps, budget_s, log, evaluate=evaluate
        ).run
    start = initial.make_initial(search.init, challenge, search.seed)
    if search.filter_px is not None:
        # The optimisers set their filter from these limits; the simulation ignores
        # them, and repair and scoring use the challenge's own.
        start = dataclasses.replace(
            start, minimum_width=search.filter_px, minimum_spacing=search.filter_px
        )
    stages = study.FAMILIES[search.family](search.steps)[search.config]
    return optimize.run_stages(challenge, start, stages, budget_s, log, step)


def run_all(
    plan: Plan, built: Sequence[Any], out: pathlib.Path, deadline: float
) -> tuple[pathlib.Path, ...]:
    """Run searches until the deadline; finished ones are skipped on a restart."""
    challenge = problem.make_challenge(plan.terms, plan.grid_um)
    step = models.averaged_value_and_grad_fn(built or (challenge,))
    folders = tuple(out / name for name in plan.starts)
    missing = [f.name for f in folders if not (f / "run.json").exists()]
    if missing:
        raise FileNotFoundError(f"Starts without a run.json: {missing}")
    for search in plan.searches:
        folder = out / search.name
        if not (folder / "run.json").exists():
            remaining = deadline - time.time()
            if remaining < MIN_RUN_S:
                print(f"SKIPPED {search.name}: out of time", flush=True)
                continue
            try:
                result = run_search(search, plan, challenge, step, remaining)
                optimize.save_run(result, challenge, dataclasses.asdict(search), folder)
            except Exception as error:  # noqa: BLE001 - reported, then next search
                print(f"FAILED {search.name}: {error!r}", flush=True)
                continue
        folders = (*folders, folder)
    return folders


def finish(
    folder: pathlib.Path,
    plan: Plan,
    challenge: Any,
    step: Callable[..., Any],
    budget_s: float,
) -> pathlib.Path:
    """Fine-tune the edges of a design with the low-memory level set.

    From an unrepaired design, the rising 50 nm penalty widens thin links and small
    holes, or closes them, while the simulation decides which is better.
    """
    target = folder.with_name(f"finished_{folder.name}")
    if (target / "run.json").exists():
        return target
    source = folder / f"{plan.finish_from}.npz"
    start = problem.place(problem.load_array(source), challenge)
    result = lowmem_levelset.optimize_design(
        challenge,
        start,
        plan.finish_steps,
        budget_s,
        lambda line: print("finish", folder.name, line, flush=True),
        value_and_grad=step,
        **plan.finish_options,
    )
    settings = {
        "finished_from": folder.name,
        "start": plan.finish_from,
        "steps": plan.finish_steps,
        **plan.finish_options,
    }
    optimize.save_run(result, challenge, settings, target)
    return target


def to_finish(
    plan: Plan,
    folders: Sequence[pathlib.Path],
    ranked: Sequence[tuple[float, pathlib.Path]],
) -> tuple[pathlib.Path, ...]:
    """Order runs for fine-tuning by the score of the design it will start from."""
    if plan.finish_from == "legal":
        return tuple(folder for _, folder in ranked)

    def unrepaired_score(folder: pathlib.Path) -> float:
        record = json.loads((folder / "run.json").read_text())
        return float(record["binary"]["eval_metric"])

    return tuple(sorted(folders, key=unrepaired_score, reverse=True))


def main() -> None:
    """Search, rank legal designs, fine-tune the best and write the ranking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    plan, start = load_plan(args.plan), time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    seconds = plan.hours * 3600
    built = tuple(models.build(case) for case in plan.cases)
    folders = run_all(plan, built, args.out, start + seconds * (1 - plan.finish_share))

    default = problem.make_challenge(plan.score_terms)
    ranked = study.rank(folders, default, built)
    _write(args.out, ranked)
    step = models.averaged_value_and_grad_fn(built or (default,))
    finished: tuple[pathlib.Path, ...] = ()
    for folder in to_finish(plan, folders, ranked)[: plan.finish_top]:
        remaining = start + seconds - time.time()
        if remaining < MIN_RUN_S:
            print("SKIPPED fine-tuning: out of time", flush=True)
            break
        finished = (*finished, finish(folder, plan, default, step, remaining))
    both = (*ranked, *study.rank(finished, default, built))
    _write(args.out, tuple(sorted(both, key=lambda pair: -pair[0])))


def _write(out: pathlib.Path, ranked: tuple[tuple[float, pathlib.Path], ...]) -> None:
    """Save and print the ranking of legal designs."""
    rows = [{"design": f.name, "mean_eval_metric_32bit": score} for score, f in ranked]
    (out / "ranking.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(
            "RANK", row["design"], round(row["mean_eval_metric_32bit"], 3), flush=True
        )


if __name__ == "__main__":
    main()
