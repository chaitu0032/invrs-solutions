"""Cross-check designs with Meep. Run as `mpirun -np N python -m mpi4py -m <module>`.

Writes one JSON file per design, updated after every simulation. All designs are done at
one resolution before the next one, and the polarisation scored by the gym comes first.

In fmmax, the first half of the amplitudes in a uniform layer belongs to Hx and the
second to Hy. The gym's "TE" excites the first one at normal incidence. It hence has its
electric field along y, which is axis 1 of the density; "TM" has it along x, axis 0.
"""

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import meep as mp
import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck import (
    design,
    extrapolate,
    fdtd,
    orders,
)

SCORED_POLARIZATION = "y"
GYM_LABELS = {"y": "TE", "x": "TM"}
METHOD = (
    "Meep FDTD, light incident from air. The air side of the grating lies on a grid "
    "plane; the silica side, whose height is generally not a multiple of the grid "
    "spacing, is handled by subpixel averaging. Pixel edges coincide with grid planes."
)


def parse_args() -> argparse.Namespace:
    """Return the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument(
        "--reference-suffix",
        default="_reference.json",
        help="The efficiencies for `a.json` are read from `a<suffix>`, if it exists.",
    )
    parser.add_argument("--resolutions", type=int, nargs="+", default=[25, 50, 75])
    parser.add_argument(
        "--polarizations", nargs="+", choices=("x", "y"), default=["y", "x"]
    )
    parser.add_argument("--tolerance", type=float, default=5e-4)
    parser.add_argument("--min-time", type=float, default=120.0)
    parser.add_argument("--max-time", type=float, default=400.0)
    parser.add_argument("--no-dispersion-correction", action="store_true")
    parser.add_argument("--no-padding-check", action="store_true")
    return parser.parse_args()


def load_reference(path: pathlib.Path, suffix: str) -> np.ndarray | None:
    """Return the reference efficiencies which belong to a design, if there are any."""
    reference = path.with_name(path.stem + suffix)
    return design.load_reference(reference) if reference.exists() else None


def check_padding(
    grating: design.Grating, base: dict[str, Any], settings: fdtd.Settings
) -> dict[str, Any]:
    """Repeat a run with thicker absorbers and twice the padding."""
    larger = dataclasses.replace(
        settings,
        pml_cells=settings.pml_cells * 3 // 2,
        pad_cells=settings.pad_cells * 2,
    )
    run = fdtd.simulate(grating, base["polarization"], larger)
    keys = ("total_efficiency", "uniformity_error", "eval_metric")
    return {"run": run, "differences": {key: abs(run[key] - base[key]) for key in keys}}


def summarise(record: dict[str, Any], reference: np.ndarray | None) -> dict[str, Any]:
    """Return `record` with extrapolations and comparisons for the runs so far."""
    results = {}
    for polarization, label in GYM_LABELS.items():
        runs = [r for r in record["runs"] if r["polarization"] == polarization]
        if not runs:
            continue
        limit = extrapolate.extrapolate(runs, record["padding_check"])
        best = limit or max(runs, key=lambda run: run["resolution"])
        entry: dict[str, Any] = {"gym_label": label, "extrapolated": limit}
        if reference is not None:
            efficiency = np.asarray(best["order_efficiencies"])
            entry["comparison"] = orders.compare(efficiency, reference)
        results[polarization] = entry
    return {**record, "results": results}


def save(path: pathlib.Path, record: dict[str, Any]) -> None:
    """Write `record` from the master process, replacing the file in one step."""
    if not mp.am_master():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1))
    temporary.replace(path)


def main() -> None:
    """Runs all simulations, and saves after each of them."""
    args = parse_args()
    gratings = {path: design.load_design(path) for path in args.designs}
    references = {p: load_reference(p, args.reference_suffix) for p in gratings}
    records: dict[pathlib.Path, dict[str, Any]] = {
        path: {
            "design": path.name,
            "method": METHOD,
            "meep_version": mp.__version__,
            "thickness_grating_um": grating.thickness,
            "scored_polarization": SCORED_POLARIZATION,
            "order_axes": "order_efficiencies[m + 3][n + 3]: m along x, n along y",
            "padding_check": None,
            "runs": [],
        }
        for path, grating in gratings.items()
    }

    def store(path: pathlib.Path, record: dict[str, Any]) -> None:
        records[path] = summarise(record, references[path])
        save(args.out / f"{path.stem}.json", records[path])

    coarsest = min(args.resolutions)
    for resolution in sorted(set(args.resolutions)):
        settings = fdtd.Settings(
            resolution=resolution,
            corrected=not args.no_dispersion_correction,
            tolerance=args.tolerance,
            min_time=args.min_time,
            max_time=args.max_time,
        )
        for path, grating in gratings.items():
            for polarization in args.polarizations:
                run = fdtd.simulate(grating, polarization, settings)
                record = records[path]
                store(path, {**record, "runs": [*record["runs"], run]})
                shown = ("eval_metric", "energy_balance", "converged", "seconds")
                shown_values = {key: run[key] for key in shown}
                print(f"RESULT {path.name} {resolution} {polarization} {shown_values}")
                first = polarization == args.polarizations[0]
                if resolution == coarsest and first and not args.no_padding_check:
                    check = check_padding(grating, run, settings)
                    store(path, {**records[path], "padding_check": check})


if __name__ == "__main__":
    main()
