"""Tests how far the gym's solver can be trusted for given designs.

    python -m invrs_solutions.photon_extractor.solver_check DESIGN... --out check.json

Each case changes one numerical setting: Fourier terms, vector formulation or the
absorbing border. The physics stays the same, so an accurate solver would give the
same powers every time. A wavelength scan shows whether a design relies on a resonance
that a small numerical shift could move. None of this is a leaderboard score.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any

import jax
import numpy as np
from totypes import types

from invrs_solutions.photon_extractor import bare_reference, problem
from invrs_solutions.photon_extractor.models import Case, build

SPECTRUM_UM = tuple(round(0.617 + 0.005 * i, 3) for i in range(9))


def settings_suite() -> tuple[Case, ...]:
    """Vary one setting at a time, cheap cases first in each group.

    A wider cell needs more terms for the same resolution: 1984 terms in a 3.6 um cell
    match 1200 in the default 2.8 um one.
    """
    spectrum = tuple(Case(wavelength_um=w) for w in SPECTRUM_UM)
    others = ("JONES_DIRECT", "NORMAL", "POL", "FFT")
    formulations = tuple(Case(formulation=name) for name in others)
    borders = (Case(terms=1984, pml_um=0.8), Case(terms=1984, padding_um=0.65))
    terms = tuple(Case(terms=n) for n in (2400, 2800, 3200))
    large = (Case(terms=2800, pml_um=0.8), Case(terms=2400, formulation="NORMAL"))
    return (*spectrum, *formulations, *borders, *terms, *large)


def surrogate_suite() -> tuple[Case, ...]:
    """Return candidates for a cheap stand-in for Meep, and the official settings."""
    return (
        Case(),
        *(Case(terms=n, formulation="FFT") for n in (1200, 1600, 2000, 2800)),
        *(Case(wavelength_um=w) for w in (0.617, 0.622, 0.627)),
        Case(terms=2400),
    )


def ranking_suite() -> tuple[Case, ...]:
    """Return the official settings and the formulation closest to Meep."""
    return (Case(), Case(formulation="FFT"))


SUITES = {
    "settings": settings_suite,
    "surrogates": surrogate_suite,
    "ranking": ranking_suite,
}


def recentre(design: np.ndarray, challenge: Any) -> types.Density2DArray:
    """Put a design on the challenge's grid, adding void if the cell is wider."""
    seed = challenge.component.seed_density
    margin, odd = divmod(seed.array.shape[0] - design.shape[0], 2)
    if margin < 0 or odd:
        raise ValueError(f"Cannot centre {design.shape} on {seed.array.shape}.")
    return problem.place(np.pad(design, margin), challenge)


def run_case(case: Case, designs: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Score every design under one case, and bare diamond against theory."""
    challenge = build(case)
    respond = jax.jit(challenge.component.response)
    pitch = challenge.component.spec.pitch
    rows = []
    for name, design in designs.items():
        began = time.time()
        response, _ = respond(recentre(design, challenge))
        collected = np.asarray(response.collected_power, np.float64)
        bare = np.asarray(response.bare_substrate_collected_power, np.float64)
        rows.append(
            {
                "design": name,
                **dataclasses.asdict(case),
                "eval_metric": float(collected.sum() / bare.sum()),
                # Per unit dipole moment, so that different cells can be compared.
                "collected": (collected / pitch**2).tolist(),
                "bare": (bare / pitch**2).tolist(),
                "seconds": round(time.time() - began, 1),
            }
        )
    return rows


def main() -> None:
    """Run every case, saving after each; one failure does not stop the rest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=pathlib.Path)
    parser.add_argument("--suite", choices=sorted(SUITES), default="settings")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    designs = {path.stem: problem.load_array(path) for path in args.designs}
    exact = {
        dipole: bare_reference.collected_power(dipole, 80.0, 0.05)
        for dipole in bare_reference.DIRECTIONS
    }
    rows: list[dict[str, Any]] = []
    for case in SUITES[args.suite]():
        try:
            rows = [*rows, *run_case(case, designs)]
        except Exception as error:  # noqa: BLE001 - a large case may run out of memory
            print("FAILED", case, repr(error)[:300], flush=True)
            jax.clear_caches()
            continue
        report = {"exact_bare_at_637nm": exact, "rows": rows}
        args.out.write_text(json.dumps(report, indent=1))
        for row in rows[-len(designs) :]:
            bare = [round(value, 4) for value in row["bare"]]
            print(case, row["design"], round(row["eval_metric"], 3), bare, flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
