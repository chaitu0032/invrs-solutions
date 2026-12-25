"""Saving of run outputs, and the shared results table."""

import csv
import dataclasses
import datetime
import fcntl
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from invrs_solutions import challenges, designs, plotting

RESULTS_CSV = "results.csv"


@dataclasses.dataclass(frozen=True)
class Record:
    """One row of `results.csv`. Unless noted, values are for the binary design."""

    challenge: str
    run_id: str
    optimizer: str
    seed: int
    steps: int
    grid_nm: int | None  # Optimisation grid; `None` is the challenge default.
    init_from: str
    eval_metric_continuous: float  # Best value among steps, before binarising.
    eval_metric: float
    loss: float
    minimum_width: int
    minimum_spacing: int
    solved: bool | None
    runtime_s: float


def write(
    *,
    results_dir: Path,
    challenge_name: str,
    challenge: Any,
    optimizer: str,
    seed: int,
    grid_nm: int | None,
    init_from: Path | None,
    history: list[Any],
    params: Any,
    evaluation: Any,
    runtime_s: float,
) -> Record:
    """Save params, history and a figure, and append a row to the results table."""
    stamp = datetime.datetime.now().strftime("%m%d-%H%M%S")
    run_id = f"{optimizer}-s{seed}-{stamp}-{uuid.uuid4().hex[:4]}"  # Unique in parallel sweeps.
    run_dir = results_dir / challenge_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    designs.save(run_dir / "params.npz", params)
    designs.save(run_dir / "params_binary.npz", evaluation.params)
    append_csv(run_dir / "history.csv", history)
    if challenges.is_ceviche(challenge_name):
        append_csv(run_dir / "power.csv", port_powers(evaluation.response))
    plotting.save_figure(run_dir / "design.png", challenge_name, challenge, evaluation, history)
    record = Record(
        challenge=challenge_name,
        run_id=run_id,
        optimizer=optimizer,
        seed=seed,
        steps=len(history),
        grid_nm=grid_nm,
        init_from="" if init_from is None else str(init_from),
        eval_metric_continuous=max((s.eval_metric for s in history), default=float("nan")),
        eval_metric=evaluation.eval_metric,
        loss=evaluation.loss,
        minimum_width=evaluation.minimum_width,
        minimum_spacing=evaluation.minimum_spacing,
        solved=challenges.is_solved(challenge_name, evaluation.eval_metric),
        runtime_s=round(runtime_s, 1),
    )
    append_csv(results_dir / RESULTS_CSV, [record])
    return record


@dataclasses.dataclass(frozen=True)
class PortPower:
    """Fraction of input power leaving one port; port 1 is the input, i.e. reflection."""

    wavelength_nm: float
    port: int
    power: float


def port_powers(response: Any) -> list[PortPower]:
    """Return the power into each port at each wavelength of a ceviche response."""
    power = np.abs(np.asarray(response.s_parameters)[:, 0, :]) ** 2
    return [
        PortPower(float(wavelength), port + 1, float(value))
        for wavelength, row in zip(np.asarray(response.wavelengths_nm), power, strict=True)
        for port, value in enumerate(row)
    ]


def append_csv(path: Path, rows: list[Any]) -> None:
    """Append dataclass instances to a CSV file, writing a header if it is new.

    The file is locked while writing, as parallel runs share the results table.
    """
    if not rows:
        return
    names = [field.name for field in dataclasses.fields(rows[0])]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.DictWriter(f, names)
        if f.seek(0, os.SEEK_END) == 0:
            writer.writeheader()
        writer.writerows(dataclasses.asdict(row) for row in rows)
