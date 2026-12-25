"""Successive halving over many always-feasible runs, for a machine with many cores.

    python -m invrs_solutions.population ceviche_waveguide_bend --brush-size 9 \\
        --members 64 --plan 60@20 60@20 60@10 200@10 --workers 32 --max-hours 3 --no-lock

Each item of the plan is one rung. Members with the best eval metric at the end of a rung
continue to the next. Halving is asynchronous: whenever a worker is free, it continues the
best member that qualifies among those which have finished a rung so far, or else starts a new
member. Workers therefore never wait for a rung to be complete.

Every segment runs in its own single-threaded process, so one failure does not affect others.
Members save checkpoints about once a minute, and running the same command again continues.
Members finishing the plan are recorded as usual. If time runs out, the best others are too.
"""

import argparse
import contextlib
import csv
import dataclasses
import itertools
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent import futures
from pathlib import Path
from typing import Any

from invrs_solutions import feasible_run, latent, locking

WORKER = "worker"
SINGLE_THREAD = {
    name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
}
DEFAULT_KEEP = 0.5
DEFAULT_RECORD = 4


@dataclasses.dataclass(frozen=True)
class Task:
    """One segment of one member, or its early finish."""

    config: feasible_run.Config
    checkpoint: Path
    log: Path
    results_dir: Path
    num_segments: int
    stop_at: float
    finish: bool = False


@dataclasses.dataclass(frozen=True)
class Status:
    """What is known of a member from its checkpoint."""

    scores: tuple[float, ...] = ()
    step: int = 0
    on_default_grid: bool = False
    best_metric: float = -math.inf
    run_id: str = ""


# ---------------------------------------------------------------------------------------
# Scheduling.
# ---------------------------------------------------------------------------------------


def next_member(
    scores: list[tuple[float, ...]], started: set[int], busy: set[int], num_rungs: int, keep: float
) -> int | None:
    """Return the member that should run next, or `None` if there is none for now.

    Args:
        scores: For each member, its score at the end of each rung it has finished.
        started: Members which have begun; the others have no scores.
        busy: Members that are running, or that failed and must not continue.
        num_rungs: The number of rungs.
        keep: The fraction of members that continue after each rung.
    """
    interrupted = [m for m in sorted(started - busy) if not scores[m]]
    if interrupted:  # Stopped in the first rung by a previous time limit.
        return interrupted[0]
    for rung in reversed(range(num_rungs - 1)):
        finished = [m for m in range(len(scores)) if len(scores[m]) > rung]
        ranked = sorted(finished, key=lambda m: (-scores[m][rung], m))
        for member in ranked[: math.floor(keep * len(ranked) + 1e-9)]:
            if len(scores[member]) == rung + 1 and member not in busy:
                return member
    unstarted = [m for m in range(len(scores)) if m not in started and m not in busy]
    return unstarted[0] if unstarted else None


def run_population(
    configs: list[feasible_run.Config],
    *,
    keep: float,
    workers: int,
    directory: Path,
    results_dir: Path,
    execute: Callable[[Task], bool],
    deadline: float = math.inf,
    num_recorded: int = DEFAULT_RECORD,
) -> list[Status]:
    """Run successive halving and return the final status of each member.

    `execute` carries out a task and returns whether it succeeded. The state is kept only in
    checkpoints, so an interrupted population continues when this is called again.
    """
    if not 0 < keep <= 1:
        raise ValueError(f"`keep` must be in (0, 1], got {keep}.")
    if workers < 1 or not configs:
        raise ValueError("At least one worker and one member are needed.")
    num_rungs = len(configs[0].plan)
    paths = [directory / f"member{i:04d}.npz" for i in range(len(configs))]
    _check_configs(configs, paths)

    def task(member: int, num_segments: int, finish: bool = False) -> Task:
        return Task(
            config=configs[member],
            checkpoint=paths[member],
            log=paths[member].with_suffix(".log"),
            results_dir=results_dir,
            num_segments=num_segments,
            stop_at=deadline,
            finish=finish,
        )

    statuses = [read_status(path) for path in paths]
    started = {i for i, path in enumerate(paths) if path.exists()}
    failed: set[int] = set()
    running: dict[futures.Future[bool], int] = {}
    with futures.ThreadPoolExecutor(workers) as pool:
        while True:
            while len(running) < workers and time.time() < deadline:
                busy = failed | set(running.values())
                scores = [status.scores for status in statuses]
                member = next_member(scores, started, busy, num_rungs, keep)
                if member is None:
                    break
                started = started | {member}
                future = pool.submit(execute, task(member, len(scores[member]) + 1))
                running = {**running, future: member}
            if not running:
                break
            done, _ = futures.wait(running, return_when=futures.FIRST_COMPLETED)
            for future in done:
                member = running[future]
                if not future.result():
                    failed = failed | {member}
                    print(f"member {member} failed; see {task(member, 0).log}", flush=True)
                statuses = [
                    read_status(paths[i]) if i == member else status
                    for i, status in enumerate(statuses)
                ]
                print(_describe(member, statuses[member]), flush=True)
            running = {f: m for f, m in running.items() if f not in done}
            write_summary(directory / "population.csv", configs, statuses, failed)

        # Members which ran out of time are not recorded yet. Prefer those furthest along.
        ranked = sorted(range(len(configs)), key=lambda m: _standing(statuses[m]), reverse=True)
        best = [m for m in ranked[:num_recorded] if statuses[m].step and not statuses[m].run_id]
        list(pool.map(execute, [task(m, num_rungs, finish=True) for m in best]))
    statuses = [read_status(path) for path in paths]
    write_summary(directory / "population.csv", configs, statuses, failed)
    return statuses


def read_status(checkpoint: Path) -> Status:
    if not checkpoint.exists():
        return Status()
    summary = feasible_run.read_summary(checkpoint)
    metric = summary["best_metric"]
    return Status(
        scores=tuple(summary["scores"]),
        step=summary["step"],
        on_default_grid=summary["grid_nm"] is None,
        best_metric=-math.inf if metric is None else metric,
        run_id=summary["run_id"],
    )


def write_summary(
    path: Path, configs: list[feasible_run.Config], statuses: list[Status], failed: set[int]
) -> None:
    """Write one row for each member that has started, best first."""
    order = sorted(range(len(configs)), key=lambda m: _standing(statuses[m]), reverse=True)
    varied = [
        field.name
        for field in dataclasses.fields(latent.Settings)
        if len({getattr(config.settings, field.name) for config in configs}) > 1
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["member", *varied, "step", "best_metric", "scores", "run_id", "failed"])
        for member in order:
            status = statuses[member]
            if status.step or member in failed:
                settings = [getattr(configs[member].settings, name) for name in varied]
                scores = " ".join(f"{score:.4f}" for score in status.scores)
                row = [status.step, status.best_metric, scores, status.run_id, member in failed]
                writer.writerow([member, *settings, *row])
    os.replace(partial, path)


def _check_configs(configs: list[feasible_run.Config], paths: list[Path]) -> None:
    """Raise if existing checkpoints were made with other settings."""
    for config, path in zip(configs, paths, strict=True):
        if path.exists() and feasible_run.read_summary(path)["config"] != config.to_json():
            raise ValueError(f"{path} belongs to other settings; choose another directory.")


def _standing(status: Status) -> tuple[bool, float]:
    """Order members by eval metric, those on the default grid first."""
    return status.on_default_grid and status.step > 0, status.best_metric


def _describe(member: int, status: Status) -> str:
    scores = " ".join(f"{score:+.4f}" for score in status.scores)
    return f"member {member}: step {status.step}, scores {scores or 'none'} {status.run_id}"


# ---------------------------------------------------------------------------------------
# Execution.
# ---------------------------------------------------------------------------------------


def execute_here(task: Task) -> bool:
    """Carry out `task` in this process, letting errors stop the population."""
    runner = feasible_run.Runner(
        task.config,
        results_dir=task.results_dir,
        checkpoint=task.checkpoint,
        stop_at=task.stop_at,
    )
    if task.finish:
        runner.finish()
    else:
        runner.run(max_segments=task.num_segments)
    return True


def execute_in_process(task: Task) -> bool:
    """Carry out `task` in a new process. Its output is added to the log of the member."""
    command = [
        *(sys.executable, "-W", "ignore", "-m", "invrs_solutions.population", WORKER),
        *("--config", task.config.to_json()),
        *("--checkpoint", str(task.checkpoint), "--results-dir", str(task.results_dir)),
        *("--segments", str(task.num_segments), "--stop-at", repr(task.stop_at)),
        *(["--finish"] if task.finish else []),
    ]
    environment = {**os.environ, **SINGLE_THREAD, "JAX_PLATFORMS": "cpu"}
    task.log.parent.mkdir(parents=True, exist_ok=True)
    with task.log.open("a") as f:
        result = subprocess.run(
            command, check=False, stdout=f, stderr=subprocess.STDOUT, env=environment
        )
    return result.returncode == 0


def _worker_main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument("--stop-at", type=float, required=True)
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args(arguments)
    feasible_run.prepare_process()
    execute_here(
        Task(
            config=feasible_run.Config.from_json(args.config),
            checkpoint=args.checkpoint,
            log=Path(os.devnull),
            results_dir=args.results_dir,
            num_segments=args.segments,
            stop_at=args.stop_at,
            finish=args.finish,
        )
    )


# ---------------------------------------------------------------------------------------
# Command line.
# ---------------------------------------------------------------------------------------


def make_configs(
    base: feasible_run.Config, members: int, variations: dict[str, list[Any]]
) -> list[feasible_run.Config]:
    """Return configurations with successive seeds, taking each variation in turn."""
    combinations = [
        dict(zip(variations, values, strict=True))
        for values in itertools.product(*variations.values())
    ]
    return [
        dataclasses.replace(
            base,
            settings=dataclasses.replace(
                base.settings,
                seed=base.settings.seed + i,
                **combinations[i % len(combinations)],
            ),
        )
        for i in range(members)
    ]


def parse_variations(items: list[str]) -> dict[str, list[Any]]:
    """Parse items such as `brush_size=8,9` or `betas=4,8`, giving single-stage values."""
    types = {field.name: field.type for field in dataclasses.fields(latent.Settings)}
    variations: dict[str, list[Any]] = {}
    for item in items:
        name, _, values = item.partition("=")
        if name not in types or name == "seed" or not values:
            raise ValueError(f"Invalid variation {item!r}; use e.g. brush_size=8,9.")
        if types[name] in (int, float, str):
            parsed = [types[name](value) for value in values.split(",")]
        else:
            parsed = [(float(value),) for value in values.split(",")]
        variations = {**variations, name: parsed}
    return variations


def main() -> None:
    if sys.argv[1:2] == [WORKER]:
        _worker_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    feasible_run.add_arguments(parser)
    parser.add_argument("--members", type=int, required=True)
    parser.add_argument("--plan", nargs="+", required=True, help="rungs, e.g. 60@20 60@10")
    parser.add_argument("--keep", type=float, default=DEFAULT_KEEP)
    parser.add_argument("--vary", nargs="+", default=[], help="e.g. brush_size=8,9 betas=4,8")
    parser.add_argument("--workers", type=int, default=1, help="processes, one thread each")
    parser.add_argument("--max-hours", type=float, default=math.inf)
    parser.add_argument("--record", type=int, default=DEFAULT_RECORD, help="if out of time")
    parser.add_argument("--directory", type=Path, help="checkpoints; default in results")
    args = parser.parse_args()
    if args.workers > 1 and not args.no_lock:
        parser.error("several workers need --no-lock, for machines that are not shared")
    try:
        base = feasible_run.Config(
            challenge=args.challenge,
            settings=feasible_run.settings_from(args),
            plan=feasible_run.parse_plan(args.plan),
            init_from="" if args.init_from is None else str(args.init_from),
            objective=args.objective,
            density_start=(
                feasible_run.parse_plan([args.density_start])[0] if args.density_start else None
            ),
        )
        if args.init_from and not args.init_noise:
            raise ValueError("Members need --init-noise to differ when using --init-from.")
        configs = make_configs(base, args.members, parse_variations(args.vary))
    except ValueError as error:
        parser.error(str(error))
    with contextlib.nullcontext() if args.no_lock else locking.simulation_lock():
        if args.workers == 1:
            feasible_run.prepare_process()
        run_population(
            configs,
            keep=args.keep,
            workers=args.workers,
            directory=args.directory or args.results_dir / "population" / args.challenge,
            results_dir=args.results_dir,
            execute=execute_here if args.workers == 1 else execute_in_process,
            deadline=time.time() + 3600 * args.max_hours,
            num_recorded=args.record,
        )


if __name__ == "__main__":
    main()
