"""Time solves without counting compilation, and write tables of results."""

import json
import pathlib
import time
from typing import Any

import jax

from invrs_solutions.born_series import solver


def timed_solve(
    system: solver.System, source: jax.Array, *, tolerance: float, **options: Any
) -> tuple[solver.Solution, float]:
    """Return the solution and the seconds it took, without compilation."""
    # A tolerance of 1 stops before the first iteration, but compiles the same program.
    jax.block_until_ready(solver.solve(system, source, tolerance=1.0, **options))
    start = time.perf_counter()
    solution = jax.block_until_ready(solver.solve(system, source, tolerance=tolerance, **options))
    return solution, time.perf_counter() - start


def device_name() -> str:
    """Return the name of the device that runs the solver."""
    return str(jax.devices()[0].device_kind)


def peak_gb() -> float | None:
    """Return the largest device memory used by this process so far, if it is known."""
    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    return None if peak is None else peak / 1e9


class Table:
    """Rows of results, rewritten to a JSON file after each addition."""

    def __init__(self, path: pathlib.Path) -> None:
        self._path = path
        self._rows: list[dict[str, Any]] = []
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict[str, Any]) -> None:
        """Append a row, print it and save the table."""
        self._rows = [*self._rows, row]
        print(json.dumps(row), flush=True)
        self._path.write_text("[\n" + ",\n".join(map(json.dumps, self._rows)) + "\n]\n")
