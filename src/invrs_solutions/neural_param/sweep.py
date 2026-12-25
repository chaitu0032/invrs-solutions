"""Run many optimisations: first a search for the learning rates, then the comparison.

Every method gets the same number of learning rates and tuning seeds; `--extra` adds rates
for a method whose best rate is at an end of the range. The tuning seeds are not used in
the comparison. Finished runs are skipped, so a sweep can be resumed.

python -m invrs_solutions.neural_param.sweep tune metagrating --out results/runs
python -m invrs_solutions.neural_param.sweep compare metagrating --out results/runs
"""

import argparse
import dataclasses
import json
import multiprocessing
import os
import pathlib
import time
from concurrent import futures
from typing import Any

import numpy as np

from invrs_solutions.neural_param.parametrisations import CNN, METHODS, MLP, PIXEL

TUNE, COMPARE = "tune", "compare"
LEARNING_RATES = {
    PIXEL: (0.01, 0.03, 0.1, 0.3, 1.0, 3.0),
    MLP: (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01),
    CNN: (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01),
}
"""The first sweep had four rates for each method, and chose some at the ends of the range."""
FIRST_TUNING_SEED = 1000
RATES_FILE = "learning_rates.json"


@dataclasses.dataclass(frozen=True)
class Task:
    """One run of the sweep."""

    problem: str
    kind: str
    method: str
    seed: int
    learning_rate: float
    steps: int

    def path(self, out: pathlib.Path) -> pathlib.Path:
        """Return the path of the results, without a suffix."""
        # A point in the name would be taken for the start of a suffix, and be cut off.
        rate = f"{self.learning_rate:g}".replace(".", "p")
        name = f"{self.method}-s{self.seed}-lr{rate}"
        return out / self.problem / self.kind / name


def tuning_tasks(problem: str, steps: int, num_seeds: int) -> list[Task]:
    """Return the runs that choose the learning rates."""
    return [
        Task(problem, TUNE, method, seed, rate, steps)
        for seed in range(FIRST_TUNING_SEED, FIRST_TUNING_SEED + num_seeds)
        for method in METHODS
        for rate in LEARNING_RATES[method]
    ]


def comparison_tasks(
    problem: str, steps: int, seeds: list[int], rates: dict[str, float]
) -> list[Task]:
    """Return the runs that are compared, with the chosen learning rates."""
    return [
        Task(problem, COMPARE, method, seed, rates[method], steps)
        for seed in seeds
        for method in METHODS
    ]


def best_legal_loss(record: dict[str, Any]) -> float:
    """Return the lowest log of the loss among the legal designs of a run."""
    return min(s["log_loss"] for s in record["history"] if s["stage"] == "legal")


def losses_by_rate(records: list[dict[str, Any]], method: str) -> dict[float, float]:
    """Return the mean of `best_legal_loss` over the tuning seeds, for each rate."""
    tasks = [r["task"] for r in records if r["task"]["method"] == method]
    if not tasks:
        raise ValueError(f"There are no tuning runs of {method!r}.")
    return {
        rate: float(
            np.mean(
                [
                    best_legal_loss(r)
                    for r in records
                    if (r["task"]["method"], r["task"]["learning_rate"]) == (method, rate)
                ]
            )
        )
        for rate in sorted({task["learning_rate"] for task in tasks})
    }


def choose_rates(records: list[dict[str, Any]]) -> dict[str, float]:
    """Return, for each method, the rate with the lowest mean loss of legal designs."""
    losses = {method: losses_by_rate(records, method) for method in METHODS}
    return {method: min(found, key=found.__getitem__) for method, found in losses.items()}


def summarise_tuning(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the mean loss for each rate, and which choices lie at an end of the range."""
    return {
        "mean_log_loss": {method: losses_by_rate(records, method) for method in METHODS},
        "chosen_at_an_end": rates_at_an_end(records),
    }


def rates_at_an_end(records: list[dict[str, Any]]) -> list[str]:
    """Return the methods whose best rate is the lowest or highest that was tried."""
    best = choose_rates(records)
    tried = {method: list(losses_by_rate(records, method)) for method in METHODS}
    return [m for m in METHODS if best[m] in (min(tried[m]), max(tried[m]))]


def extra_tasks(problem: str, steps: int, num_seeds: int, extra: list[str]) -> list[Task]:
    """Return tuning runs with further rates, each given as `method=rate`."""
    pairs = [text.split("=", 1) for text in extra]
    return [
        Task(problem, TUNE, method, seed, float(rate), steps)
        for seed in range(FIRST_TUNING_SEED, FIRST_TUNING_SEED + num_seeds)
        for method, rate in pairs
    ]


def load(out: pathlib.Path, problem: str, kind: str) -> list[dict[str, Any]]:
    """Return the records of all finished runs of one kind."""
    return [json.loads(p.read_text()) for p in sorted((out / problem / kind).glob("*.json"))]


def execute(task: Task, out: pathlib.Path) -> str:
    """Do one run in this process, unless it is finished, and write its results."""
    path = task.path(out)
    if path.with_suffix(".json").exists():
        return f"skipped {path.name}"
    import jax

    from invrs_solutions.neural_param import optimise, problems

    ceviche = problems.is_ceviche(task.problem)
    jax.config.update("jax_enable_x64", ceviche)
    jax.config.update("jax_cpu_enable_async_dispatch", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    problem = _PROBLEMS.get(task.problem) or problems.make(task.problem)
    _PROBLEMS[task.problem] = problem  # Compiled simulations are kept between runs.
    settings = optimise.Settings(task.method, task.seed, task.learning_rate, task.steps)
    start = time.perf_counter()
    result = optimise.run(problem, settings)
    seconds = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path.with_suffix(".npz"),
        legal=result.legal,
        legal_extra=result.legal_extra,
        grey=result.grey.astype(np.float32),
        grey_extra=result.grey_extra,
    )
    record = {
        "task": dataclasses.asdict(task),
        "settings": dataclasses.asdict(settings),
        "num_variables": result.num_variables,
        "search_legal_metric": result.legal_metric,
        "seconds": seconds,
        "history": [dataclasses.asdict(step) for step in result.history],
    }
    # The record is written last, and marks the run as finished.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path.with_suffix(".json"))
    return f"{path.parent.parent.name}/{path.name}: {result.legal_metric:+.4f} {seconds:.0f}s"


_PROBLEMS: dict[str, Any] = {}


def execute_all(tasks: list[Task], out: pathlib.Path, workers: int) -> int:
    """Do all runs, in parallel if asked; return the number of failures."""
    if workers == 1:
        failures = 0
        for task in tasks:
            try:
                print(execute(task, out), flush=True)
            except (FloatingPointError, RuntimeError) as error:
                failures += 1
                print(f"FAILED {task}: {error!r}", flush=True)
        return failures
    context = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(workers, mp_context=context) as pool:
        pending = {pool.submit(execute, task, out): task for task in tasks}
        failures = 0
        for future in futures.as_completed(pending):
            error = future.exception()
            failures += error is not None
            text = future.result() if error is None else f"FAILED {pending[future]}: {error!r}"
            print(text, flush=True)
    return failures


def main() -> None:
    """Run one kind of sweep for one or more problems."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=(TUNE, COMPARE))
    parser.add_argument("problems", nargs="+")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--tuning-seeds", type=int, default=2)
    parser.add_argument("--extra", nargs="*", default=[], help="more rates: method=rate")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tasks: list[Task] = []
    for problem in args.problems:
        if args.kind == TUNE:
            budget = (problem, args.steps, args.tuning_seeds)
            tasks = [*tasks, *tuning_tasks(*budget), *extra_tasks(*budget, args.extra)]
            continue
        records = load(args.out, problem, TUNE)
        rates = choose_rates(records)
        (args.out / problem / RATES_FILE).write_text(json.dumps(rates, indent=1))
        print(problem, rates, "at an end of the range:", rates_at_an_end(records), flush=True)
        seeds = list(range(args.seeds))
        tasks = [*tasks, *comparison_tasks(problem, args.steps, seeds, rates)]
    failures = execute_all(tasks, args.out, args.workers)
    print(f"{len(tasks) - failures} of {len(tasks)} runs finished", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
