"""Parallel runs must not corrupt the shared results table."""

import csv
import dataclasses
from concurrent import futures

from invrs_solutions import records


@dataclasses.dataclass(frozen=True)
class Row:
    worker: int
    text: str


def _append(args):
    path, worker = args
    for _ in range(20):
        records.append_csv(path, [Row(worker, "x" * 200)])


def test_parallel_appends_keep_one_header_and_every_row(tmp_path):
    path = tmp_path / "results.csv"
    with futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(_append, [(path, worker) for worker in range(4)]))
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 80
    assert {row["worker"] for row in rows} == {"0", "1", "2", "3"}
