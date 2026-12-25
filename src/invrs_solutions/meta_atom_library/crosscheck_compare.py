"""Compare the metagrating of a design between solvers, from transmissions alone.

Reads files of `crosscheck_rcwa` and `crosscheck_fdtd`. The efficiencies are computed
here with numpy, not with the challenge's code. The film, whose transmission is known in
closed form, measures the error of the time-domain simulations themselves.
"""

import argparse
import collections
import itertools
import json
import pathlib
from typing import Any

import numpy as np

from invrs_solutions.meta_atom_library import crosscheck_fdtd as fdtd

Table = dict[float, np.ndarray]  # From wavelength to (atom, polarization) transmissions.


def relative_efficiency(linear: np.ndarray, rotated: np.ndarray) -> np.ndarray:
    """Return the share of transmitted power in order +1, per wavelength.

    `linear` has shape (atom, wavelength, polarization). Without mixing of x and y, both
    circular polarizations give the same result. Rotating an atom swaps x and y.
    """
    sign = np.where(rotated, -1, 1)[:, None]
    conserved = (linear[..., 0] + linear[..., 1]) / 2
    converted = (linear[..., 0] - linear[..., 1]) / 2 * sign
    spectra = np.fft.fft(np.stack([conserved, converted]), axis=1)
    orders = (abs(spectra) ** 2).sum(axis=0)
    return np.asarray(orders[1] / orders.sum(axis=0))


def best_rotation(linear: np.ndarray) -> np.ndarray:
    """Return which atoms to rotate for the highest mean relative efficiency."""
    choices = [
        np.array([*r, False])
        for r in itertools.product([False, True], repeat=linear.shape[0] - 1)
    ]
    return max(choices, key=lambda r: relative_efficiency(linear, r).mean())


def film_transmission(solid: complex, substrate: float, phase: float) -> complex:
    """Return the film's transmission relative to a bare substrate, by Airy's formula.

    `phase` is the free-space phase over the thickness of the film.
    """
    n, below = np.sqrt(solid), np.sqrt(substrate)
    enter, leave = 2 * below / (below + n), 2 * n / (n + 1)
    echo = (n - below) / (n + below) * (n - 1) / (n + 1) * np.exp(2j * n * phase)
    film = enter * leave * np.exp(1j * n * phase) / (1 - echo)
    return complex(film / (2 * below / (below + 1) * np.exp(1j * phase)))


def load_rcwa(paths: list[pathlib.Path]) -> tuple[dict[int, Table], dict[float, Any]]:
    """Return transmissions by number of terms, and the constants by wavelength."""
    tables: dict[int, Table] = collections.defaultdict(dict)
    constants = {}
    for path in paths:
        with np.load(path) as data:
            wavelength = round(float(data["wavelength"]), 4)
            tables[int(data["num_terms"])][wavelength] = data["transmission"]
            constants[wavelength] = {
                "solid": complex(data["solid"]),
                "substrate": complex(data["substrate"]).real,
                "phase": 2 * np.pi * float(data["thickness"]) / wavelength,
            }
    return dict(tables), constants


def load_fdtd(
    paths: list[pathlib.Path], constants: dict[float, Any]
) -> tuple[dict[int, Table], dict[int, dict[float, float]]]:
    """Return transmissions by resolution, and the error of the film by wavelength.

    Transmissions are relative to the bare substrate, times its known transmission.
    Wavelengths at which some simulation is missing are left out.
    """
    raw: dict[tuple[int, float], dict[str, np.ndarray]] = collections.defaultdict(dict)
    for path in paths:
        with np.load(path) as data:
            key = int(data["resolution"]), round(float(data["wavelength"]), 4)
            raw[key][str(data["atom"])] = data["amplitude"]
    tables: dict[int, Table] = collections.defaultdict(dict)
    errors: dict[int, dict[float, float]] = collections.defaultdict(dict)
    for (resolution, wavelength), fields in sorted(raw.items()):
        names = [str(i) for i in range(len(fields) - 2)]
        if not {fdtd.BARE, fdtd.FILM, *names} <= set(fields) or len(names) != 8:
            continue
        known = constants[wavelength]
        below = np.sqrt(known["substrate"])
        ratios = np.stack([fields[x] / fields[fdtd.BARE] for x in names])
        # In the challenge's units, the bare substrate transmits 2 / (n + 1).
        tables[resolution][wavelength] = ratios * 2 / (below + 1)
        film = fields[fdtd.FILM] / fields[fdtd.BARE]
        errors[resolution][wavelength] = float(
            abs(film - film_transmission(**known)).max()
        )
    return dict(tables), dict(errors)


def phase_aligned_error(linear: np.ndarray, reference: np.ndarray) -> float:
    """Return the rms difference per wavelength, after removing a common phase."""
    overlap = (linear.conj() * reference).sum(axis=(0, 2), keepdims=True)
    difference = linear * overlap / abs(overlap) - reference
    return float(np.sqrt((abs(difference) ** 2).mean()))


def compare(rcwa: dict[int, Table], other: dict[str, Table]) -> dict[str, Any]:
    """Return the relative efficiencies of every solver and setting."""
    reference = rcwa[min(rcwa)]
    everything = {f"rcwa {n} terms": table for n, table in sorted(rcwa.items())}
    full = np.stack([reference[w] for w in sorted(reference)], axis=1)
    rotated = best_rotation(full)
    report = {}
    for name, table in {**everything, **other}.items():
        wavelengths = sorted(table)
        linear = np.stack([table[w] for w in wavelengths], axis=1)
        baseline = np.stack([reference[w] for w in wavelengths], axis=1)
        efficiency = relative_efficiency(linear, rotated)
        report[name] = {
            "minimum": float(efficiency.min()),
            "minimum_reference": float(relative_efficiency(baseline, rotated).min()),
            "mean": float(efficiency.mean()),
            "transmission_rms_difference": phase_aligned_error(linear, baseline),
            "same_best_rotation": bool((best_rotation(linear) == rotated).all()),
            "relative_efficiency": dict(
                zip(map(str, wavelengths), efficiency.tolist(), strict=True)
            ),
        }
    return report


def main() -> None:
    """Compare all results below a directory and print one line per setting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    rcwa, constants = load_rcwa(sorted(args.directory.glob("rcwa_*.npz")))
    tables, film_errors = load_fdtd(sorted(args.directory.glob("fdtd_*.npz")), constants)
    other = {f"fdtd {r} per um": table for r, table in tables.items()}
    for coarse, fine in itertools.combinations(sorted(tables), 2):
        # Errors of the grid fall with the square of its spacing.
        weight = fine**2 / (fine**2 - coarse**2)
        shared = tables[coarse].keys() & tables[fine].keys()
        other[f"fdtd {coarse} and {fine} extrapolated"] = {
            w: weight * tables[fine][w] + (1 - weight) * tables[coarse][w]
            for w in shared
        }
    settings = compare(rcwa, other)
    report = {"settings": settings, "film_error": film_errors}
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for name, row in settings.items():
        print(
            f"CROSSCHECK {name:32} min {row['minimum']:.4f} "
            f"(rcwa {row['minimum_reference']:.4f}) mean {row['mean']:.4f} "
            f"rms {row['transmission_rms_difference']:.4f} "
            f"wavelengths {len(row['relative_efficiency'])} "
            f"same rotation {row['same_best_rotation']}"
        )
    for resolution, errors in film_errors.items():
        print(f"FILM error at {resolution} per um: {max(errors.values()):.4f}")


if __name__ == "__main__":
    main()
