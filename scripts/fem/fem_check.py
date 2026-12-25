"""Cross-check official ceviche results with an independent finite-element solver.

    python scripts/fem/fem_check.py --output results/fem_check \\
        ceviche_waveguide_bend=<run folder> ceviche_power_splitter=<run folder>

Each run folder needs `params_binary.npz` and `power.csv`. A coarse smoke case runs first,
and nothing else runs if its trust checks fail. The signed distance to the transmission
window reported here is a cross-check only: the official score comes only from the
challenge's own solver. `verdicts.py` says which differences are expected.
"""

import os

THREADS = (
    "NPROC",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NGS_NUM_THREADS",  # Without it, NGSolve starts one busy thread per core of the host.
)
for _name in THREADS:  # Work is split over processes, one thread each.
    os.environ[_name] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import multiprocessing  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent import futures  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

import outlines  # noqa: E402
import problem as problems  # noqa: E402
import verdicts  # noqa: E402

REFERENCE = "reference"
# Largest element, largest element at outlines (both nm) and order, coarse to fine.
LEVELS = ((100.0, 20.0, 2), (60.0, 15.0, 3), (45.0, 10.0, 4), (35.0, 8.0, 5))
SMOKE_LEVEL = 1
THICK_ABSORBER = (900.0, 6.0)  # Repeats a level, to show the absorbing layer has no effect.
MAX_ABSORBER_EFFECT = 1e-3
CROSS_CHECK = "cross-check, not an official score"


@dataclasses.dataclass(frozen=True)
class Design:
    challenge: str
    folder: Path

    @property
    def run_id(self) -> str:
        return self.folder.name


@dataclasses.dataclass(frozen=True)
class Task:
    """One mesh, solved at every wavelength. `geometry` may be the straight reference."""

    design: Design
    geometry: str
    level: int
    thick_absorber: bool = False


@dataclasses.dataclass(frozen=True)
class Case:
    """The raw solutions of a task, and what it cost."""

    task: Task
    solutions: tuple[Any, ...]
    seconds: float
    peak_gb: float


def run(task: Task) -> Case:
    import solver

    start = time.perf_counter()
    problem = problems.load(task.design.challenge, task.design.folder / "params_binary.npz")
    geometry = task.geometry
    if geometry == REFERENCE:
        problem, geometry = problems.straight_reference(problem), outlines.STAIRCASE
    absorber = solver.Absorber(*THICK_ABSORBER) if task.thick_absorber else solver.Absorber()
    level = solver.Level(*LEVELS[task.level])
    discretisation = solver.Discretisation(problem, geometry, level, absorber)
    solutions = tuple(discretisation.solve(w) for w in problem.wavelengths_nm)
    seconds = time.perf_counter() - start
    scale = 1024**3 if sys.platform == "darwin" else 1024**2
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    print(
        f"{task.design.challenge} {task.geometry} level={task.level} "
        f"thick_absorber={task.thick_absorber} unknowns={solutions[0].unknowns} "
        f"seconds={seconds:.0f} peak_gb={peak:.1f}",
        flush=True,
    )
    return Case(task, solutions, seconds, peak)


def powers(case: Case, reference: Case) -> np.ndarray:
    """Return power leaving each port over the reference's incident power, per wavelength."""
    return np.array(
        [
            [abs(w.leaving) ** 2 * w.unit_power / _incident(ref) for w in solution.waves]
            for solution, ref in zip(case.solutions, reference.solutions, strict=True)
        ]
    )


def trust_checks(case: Case, reference: Case, limits: verdicts.Limits) -> list[verdicts.Check]:
    """Return the checks that must hold before the powers of `case` mean anything."""
    power = powers(case, reference)
    pairs = list(zip(case.solutions, reference.solutions, strict=True))
    checks = [
        verdicts.Check("linear residual", max(s.residual for s in case.solutions), limits.residual),
        verdicts.Check(
            "net power out of a closed box",
            _largest([s.net_outflow / _incident(r) for s, r in pairs]),
            limits.net_outflow,
        ),
        verdicts.Check(
            "guided power above 1", max(0.0, float(power.sum(1).max() - 1)), limits.excess_power
        ),
        verdicts.Check(
            "launched amplitude over exact, minus 1",
            _largest([s.launch_ratio - 1 for s in case.solutions]),
            limits.launch_error,
        ),
    ]
    if case.task.geometry == REFERENCE:
        checks += [
            verdicts.Check(
                "straight transmission minus 1",
                _largest(power[:, 1] - 1),
                limits.transmission_error,
            ),
            verdicts.Check("straight reflection", float(power[:, 0].max()), limits.reflection),
        ]
    return checks


def tasks_for(design: Design) -> list[Task]:
    kinds = (REFERENCE, *outlines.GEOMETRIES)
    levels = [Task(design, kind, level) for level in range(len(LEVELS)) for kind in kinds]
    thick = [Task(design, kind, SMOKE_LEVEL, True) for kind in (REFERENCE, outlines.STAIRCASE)]
    return [*levels, *thick]


def smoke(design: Design, pool: futures.Executor, output: Path) -> bool:
    """Run the straight waveguide and the design coarsely; return whether checks pass."""
    kinds = (REFERENCE, outlines.STAIRCASE)
    reference, case = pool.map(run, [Task(design, kind, SMOKE_LEVEL) for kind in kinds])
    official = problems.official_powers(design.folder / "power.csv", _problem(design))
    print(f"Smoke case {design.challenge}: official then finite-element power, per wavelength")
    for wavelength, a, b in zip(
        _problem(design).wavelengths_nm, official, powers(case, reference), strict=True
    ):
        print(f"  {wavelength:.0f} nm  {np.round(a, 5)}  {np.round(b, 5)}")
    checks = [
        (item, check)
        for item in (reference, case)
        for check in trust_checks(item, reference, verdicts.SMOKE)
    ]
    write_csv(output / "smoke_trust.csv", [_trust_row(item, check) for item, check in checks])
    return all(check.passed for _, check in checks)


def summarise(
    design: Design, cases: dict[Task, Case], record: float | None
) -> dict[str, list[dict[str, Any]]]:
    """Return the rows of each output table for one design."""
    problem = _problem(design)
    official = problems.official_powers(design.folder / "power.csv", problem)
    last = len(LEVELS) - 1
    tables: dict[str, list[dict[str, Any]]] = {"power": [], "metric": [], "levels": [], "trust": []}
    thick = _powers_of(design, cases, outlines.STAIRCASE, SMOKE_LEVEL, True)
    thin = _powers_of(design, cases, outlines.STAIRCASE, SMOKE_LEVEL, False)
    absorber = verdicts.Check(
        "power change with a thicker absorber", _largest(thick - thin), MAX_ABSORBER_EFFECT
    )
    reference = cases[Task(design, REFERENCE, last)]
    reference_checks = trust_checks(reference, reference, verdicts.CONVERGED)
    tables["trust"] += [_trust_row(reference, check) for check in [*reference_checks, absorber]]
    for geometry in outlines.GEOMETRIES:
        by_level = [_powers_of(design, cases, geometry, k, False) for k in range(last + 1)]
        final = cases[Task(design, geometry, last)]
        checks = trust_checks(final, reference, verdicts.CONVERGED)
        tables["trust"] += [_trust_row(final, check) for check in checks]
        fem = by_level[-1]
        error = np.abs(fem - by_level[-2])
        metric = problems.window_metric(problem, fem)
        verdict, reason = verdicts.judge(
            official=official,
            fem=fem,
            numerical_error=float(error.max()),
            trusted=all(check.passed for check in [*reference_checks, absorber, *checks]),
            fem_metric=metric,
            record=record,
        )
        names = {"challenge": design.challenge, "run_id": design.run_id, "geometry": geometry}
        tables["metric"].append(
            {
                **names,
                "distance_from_official_powers": problems.window_metric(problem, official),
                "distance_from_fem_powers": metric,
                "distance_from_fem_powers_is": CROSS_CHECK,
                "record": record,
                "largest_power_change_between_last_levels": float(error.max()),
                "verdict": verdict,
                "reason": reason,
            }
        )
        for w, wavelength in enumerate(problem.wavelengths_nm):
            for p in range(len(problem.ports)):
                place = {**names, "wavelength_nm": wavelength, "port": p + 1}
                a, b = official[w, p], fem[w, p]
                tables["power"].append(
                    {
                        **place,
                        "official_db": float(verdicts.decibels(a)),
                        "fem_db": float(verdicts.decibels(b)),
                        "fem_minus_official_db": float(verdicts.decibels(b) - verdicts.decibels(a)),
                        "official_power": a,
                        "fem_power": b,
                        "fem_minus_official_power": b - a,
                        "fem_change_between_last_levels": error[w, p],
                    }
                )
                tables["levels"] += [
                    {
                        **place,
                        "level": k,
                        "order": LEVELS[k][2],
                        "max_element_nm": LEVELS[k][0],
                        "unknowns": cases[Task(design, geometry, k)].solutions[w].unknowns,
                        "fem_power": by_level[k][w, p],
                    }
                    for k in range(last + 1)
                ]
    return tables


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parse_args()
    context = multiprocessing.get_context("spawn")
    with futures.ProcessPoolExecutor(
        args.workers, mp_context=context, max_tasks_per_child=1
    ) as pool:
        if not smoke(args.designs[0], pool, args.output):
            print(f"STOPPED: smoke checks failed, see {args.output / 'smoke_trust.csv'}")
            return 1
        print("Smoke checks passed.", flush=True)
        if args.smoke_only:
            return 0
        tasks = [task for design in args.designs for task in tasks_for(design)]
        tasks.sort(key=lambda task: -task.level)  # The longest first, to fill the machine.
        cases = {}
        for case in pool.map(run, tasks):  # Kept as they arrive, in case a later one fails.
            cases[case.task] = case
            write_csv(args.output / "raw.csv", [r for c in cases.values() for r in _raw_rows(c)])
    tables: dict[str, list[dict[str, Any]]] = {}
    for design in args.designs:
        for name, rows in summarise(design, cases, args.record.get(design.challenge)).items():
            tables.setdefault(name, []).extend(rows)
    for name, rows in tables.items():
        write_csv(args.output / f"{name}.csv", rows)
    write_csv(args.output / "cost.csv", [_cost_row(case) for case in cases.values()])
    for row in tables["metric"]:
        print(
            f"{row['challenge']} {row['geometry']}: {row['verdict'].upper()}, {row['reason']}; "
            f"distance {row['distance_from_fem_powers']:.4f} ({CROSS_CHECK}), "
            f"{row['distance_from_official_powers']:.4f} from the official powers"
        )
    for row in tables["trust"]:
        if not row["passed"]:
            print(f"FAILED CHECK: {row}")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("designs", nargs="+", type=_design, help="challenge=run_folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, help="processes, of one thread each")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--record", type=_record, action="append", default=[], metavar="challenge=value"
    )
    args = parser.parse_args()
    args.record = dict(args.record)
    return args


def _design(text: str) -> Design:
    challenge, _, folder = text.partition("=")
    path = Path(folder)
    missing = [n for n in ("params_binary.npz", "power.csv") if not (path / n).is_file()]
    if not folder or missing:
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected challenge=folder, where the folder has params_binary.npz and "
            f"power.csv; missing {missing}"
        )
    return Design(challenge, path.resolve())


def _record(text: str) -> tuple[str, float]:
    challenge, _, value = text.partition("=")
    return challenge, float(value)


def _problem(design: Design) -> problems.Problem:
    return problems.load(design.challenge, design.folder / "params_binary.npz")


def _incident(reference: Any) -> float:
    first = reference.waves[0]
    return abs(first.entering) ** 2 * first.unit_power


def _powers_of(
    design: Design, cases: dict[Task, Case], geometry: str, level: int, thick: bool
) -> np.ndarray:
    reference = cases[Task(design, REFERENCE, level, thick)]
    return powers(cases[Task(design, geometry, level, thick)], reference)


def _largest(values: Any) -> float:
    return float(np.max(np.abs(values)))


def _trust_row(case: Case, check: verdicts.Check) -> dict[str, Any]:
    return {
        "challenge": case.task.design.challenge,
        "geometry": case.task.geometry,
        "level": case.task.level,
        "check": check.name,
        "value": check.value,
        "limit": check.limit,
        "passed": check.passed,
    }


def _raw_rows(case: Case) -> list[dict[str, Any]]:
    return [
        {
            **_cost_row(case),
            "wavelength_nm": solution.wavelength_nm,
            "port": port + 1,
            "entering_power_unnormalised": abs(waves.entering) ** 2 * waves.unit_power,
            "leaving_power_unnormalised": abs(waves.leaving) ** 2 * waves.unit_power,
            "net_outflow_unnormalised": solution.net_outflow,
            "residual": solution.residual,
        }
        for solution in case.solutions
        for port, waves in enumerate(solution.waves)
    ]


def _cost_row(case: Case) -> dict[str, Any]:
    task = case.task
    return {
        "challenge": task.design.challenge,
        "geometry": task.geometry,
        "level": task.level,
        "thick_absorber": task.thick_absorber,
        "unknowns": case.solutions[0].unknowns,
        "seconds": round(case.seconds, 1),
        "peak_gb": round(case.peak_gb, 2),
    }


if __name__ == "__main__":
    sys.exit(main())
