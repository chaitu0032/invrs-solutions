"""Scores designs with Meep, a finite-difference solver unrelated to the gym's.

    mpirun -np 8 python meep_check.py ours.npz record.npz --resolution 50 --out out.json

This checks that a design's lead is physical, not a quirk of the Fourier modal method.
The leaderboard score still comes from the challenge itself. Geometry, dipoles and the
collection window follow `invrs_gym.challenges.extractor`; the script imports nothing
from this package, because Meep comes from conda. Each design file is an `.npz` whose
`binary` array is the challenge's 560 x 560 grid.
"""

import argparse
import json
import pathlib
import time
from typing import Any

import meep as mp
import numpy as np
from skimage import measure

WAVELENGTH = 0.637
SPECTRUM = tuple(round(0.617 + 0.0025 * i, 4) for i in range(17))  # 637 nm is index 8.
INDEX_OXIDE, INDEX_GAP, INDEX_DIAMOND = 1.46, 3.31, 2.4102
PITCH, WIDTH_PML = 2.8, 0.4  # Micrometres, as are all lengths here.
GAP, OXIDE = 0.25, 0.13
SOURCE_DEPTH, SOURCE_FWHM, SOURCE_WIDTH = 0.1, 0.05, 0.2
MONITOR_HEIGHT = GAP + OXIDE + 0.4  # Above the diamond, with or without a design.
MONITOR_WIDTH = 1.5
TOP, BOTTOM = 1.4, -1.1  # Cell limits in z, absorbing layers included.
OUTLINE_TOLERANCE_PX = 0.3  # A pixel is 5 nm.
TOLERANCE = 1e-7  # Of the monitors' Fourier transforms, when a run may stop.
CHECK_EVERY, GROWTH_LIMIT = 2.0, 100.0  # Meep time units; energy over its lowest.
DRIFT_CHECKS, DRIFT_LIMIT = 5, 5e-3  # Settled: moved less than this in five checks.
BARE = "bare"
# The design has four-fold symmetry, so the y dipole repeats the x dipole.
DIPOLES = {"x": (mp.Ex, 2), "z": (mp.Ez, 1)}


def outlines(design: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Trace a design as (corners in micrometres, is solid), largest outline first.

    Holes come after the solid around them, so drawing in order gives the design.
    """
    traced = [
        measure.approximate_polygon(contour, OUTLINE_TOLERANCE_PX)[:-1]
        for contour in measure.find_contours(np.pad(design, 1).astype(float), 0.5)
    ]
    areas = [signed_area(corners) for corners in traced]
    order = sorted(range(len(traced)), key=lambda i: -abs(areas[i]))
    pixel = PITCH / design.shape[0]
    # The design is padded with void, so the largest outline surrounds solid; the
    # outlines of holes run the other way.
    return [
        ((traced[i] - 0.5) * pixel - PITCH / 2, areas[i] * areas[order[0]] > 0)
        for i in order
    ]


def signed_area(corners: np.ndarray) -> float:
    """Return a polygon's area, negative if its corners run clockwise."""
    x, y = corners.T
    return float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) / 2)


def layers(design: np.ndarray | None) -> list[mp.GeometricObject]:
    """Return the diamond and, unless `design` is None, the patterned layers.

    The patterns are prisms, not a pixel grid, so that Meep averages the permittivity
    of cells that an edge or a layer boundary cuts through.
    """
    diamond = mp.Block(
        size=mp.Vector3(mp.inf, mp.inf, -BOTTOM),
        center=mp.Vector3(z=BOTTOM / 2),
        material=mp.Medium(index=INDEX_DIAMOND),
    )
    if design is None:
        return [diamond]
    prisms = [
        mp.Prism(
            vertices=[mp.Vector3(x, y, base) for x, y in corners],
            height=thickness,
            axis=mp.Vector3(z=1),
            material=mp.Medium(index=index) if solid else mp.air,
        )
        for index, thickness, base in ((INDEX_GAP, GAP, 0), (INDEX_OXIDE, OXIDE, GAP))
        for corners, solid in outlines(design)
    ]
    return [diamond, *prisms]


def source(dipole: str, bandwidth: float) -> mp.Source:
    """Return the gym's Gaussian dipole: 50 nm wide in the plane, flat in z.

    `bandwidth` is relative to the frequency; it sets how short the pulse is.
    """
    component, _ = DIPOLES[dipole]
    frequency = 1 / WAVELENGTH
    return mp.Source(
        mp.GaussianSource(frequency, fwidth=bandwidth * frequency),
        component=component,
        center=mp.Vector3(z=-SOURCE_DEPTH),
        size=mp.Vector3(SOURCE_WIDTH, SOURCE_WIDTH),
        amp_func=lambda p: np.exp(-4 * np.log(2) * (p.x**2 + p.y**2) / SOURCE_FWHM**2),
    )


class Settled:
    """Stop condition: the monitors have converged, or the fields have started to grow.

    In some designs a mode grows from rounding noise, at any Courant number. It comes from
    averaging the permittivity across slanted edges, which accuracy needs: without the
    averaging it does not appear. Meep only stops once it reaches infinity, which ends the
    whole job. This stops early, and keeps the spectrum from when the energy was lowest.
    A shorter pulse (a larger `--bandwidth`) can finish a run before the mode matters.
    """

    def __init__(self, monitor: mp.DftFlux, max_time: float) -> None:
        """Watch `monitor` for at most `max_time` after the source has ended."""
        self.grew = False
        self.history: list[tuple[float, list[float]]] = []  # Energy and spectrum.
        self._monitor = monitor
        self._converged = mp.stop_when_dft_decayed(
            tol=TOLERANCE, maximum_run_time=max_time
        )
        self._next = 0.0

    def __call__(self, simulation: mp.Simulation) -> bool:
        """Return whether to stop; Meep calls this on every step."""
        converged = self._converged(simulation)
        now = simulation.meep_time()
        if now >= max(self._next, simulation.fields.last_source_time()):
            energy = simulation.field_energy_in_box(
                center=simulation.geometry_center, size=simulation.cell_size
            )
            self.history = [*self.history, (energy, mp.get_fluxes(self._monitor))]
            self._next = now + CHECK_EVERY
            lowest = min(energy for energy, _ in self.history)
            self.grew = not energy <= GROWTH_LIMIT * lowest
        return self.grew or converged

    def quietest(self) -> tuple[list[float], float]:
        """Return the spectrum at the lowest energy, and its recent relative drift."""
        energies = [energy for energy, _ in self.history]
        index = energies.index(min(energies))
        now = np.array(self.history[index][1])
        before = np.array(self.history[max(0, index - DRIFT_CHECKS)][1])
        drift = float(np.max(np.abs(now / before - 1))) if index else float("inf")
        return [float(flux) for flux in now], drift


def collected_power(
    design: np.ndarray | None,
    dipole: str,
    resolution: int,
    max_time: float,
    bandwidth: float = 0.2,
) -> dict[str, Any]:
    """Return the flux through the window above the design, in arbitrary units."""
    odd = -1 if dipole == "x" else 1  # The x dipole flips under a mirror in x.
    simulation = mp.Simulation(
        resolution=resolution,
        cell_size=mp.Vector3(PITCH, PITCH, TOP - BOTTOM),
        geometry_center=mp.Vector3(z=(TOP + BOTTOM) / 2),
        boundary_layers=[mp.PML(WIDTH_PML)],
        geometry=layers(design),
        sources=[source(dipole, bandwidth)],
        symmetries=[mp.Mirror(mp.X, phase=odd), mp.Mirror(mp.Y)],
    )
    region = mp.FluxRegion(
        center=mp.Vector3(z=MONITOR_HEIGHT),
        size=mp.Vector3(MONITOR_WIDTH, MONITOR_WIDTH),
    )
    monitor = simulation.add_flux([1 / w for w in SPECTRUM], region)
    began = time.time()
    settled = Settled(monitor, max_time)
    simulation.run(until_after_sources=settled)
    spectrum, drift = [float(flux) for flux in mp.get_fluxes(monitor)], 0.0
    if settled.grew:
        spectrum, drift = settled.quietest()
    usable = drift < DRIFT_LIMIT
    return {
        "flux": spectrum[SPECTRUM.index(WAVELENGTH)] if usable else None,
        "spectrum": spectrum if usable else None,
        "fields_grew": settled.grew,
        "drift": drift if settled.grew and np.isfinite(drift) else None,
        "bandwidth": bandwidth,
        "meep_time": float(simulation.meep_time()),
        "seconds": round(time.time() - began, 1),
    }


def eval_metric(rows: list[dict[str, Any]], name: str, resolution: int) -> float | None:
    """Return collected power over bare diamond's, both summed over the dipoles."""

    def total(structure: str) -> float | None:
        fluxes = {
            row["dipole"]: row["flux"]
            for row in rows
            if (row["structure"], row["resolution"]) == (structure, resolution)
        }
        if set(fluxes) != set(DIPOLES) or None in fluxes.values():
            return None
        return sum(count * fluxes[d] for d, (_, count) in DIPOLES.items())

    ours, bare = total(name), total(BARE)
    return None if ours is None or not bare else ours / bare


def main() -> None:
    """Simulate every structure and dipole, saving after each; resume if restarted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=pathlib.Path)
    parser.add_argument("--resolution", type=int, nargs="+", required=True)
    parser.add_argument("--max-time", type=float, default=300.0)
    parser.add_argument("--bandwidth", type=float, default=0.2)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    structures: dict[str, np.ndarray | None] = {BARE: None}
    for path in args.designs:
        with np.load(path) as data:
            structures = {**structures, path.stem: data["binary"].astype(bool)}
    saved = json.loads(args.out.read_text()) if args.out.exists() else {"rows": []}
    rows: list[dict[str, Any]] = saved["rows"]
    done = {(row["structure"], row["dipole"], row["resolution"]) for row in rows}
    for resolution in args.resolution:
        for name, design in structures.items():
            for dipole in DIPOLES:
                key = (name, dipole, resolution)
                if key in done:
                    continue
                result = collected_power(
                    design, dipole, resolution, args.max_time, args.bandwidth
                )
                labels = {"structure": name, "dipole": dipole, "resolution": resolution}
                rows = [*rows, {**labels, **result}]
                scores = {
                    f"{s}@{r}": eval_metric(rows, s, r)
                    for r in args.resolution
                    for s in structures
                    if s != BARE
                }
                if mp.am_master():
                    text = json.dumps(
                        {
                            "eval_metric": scores,
                            "wavelengths_um": SPECTRUM,
                            "rows": rows,
                        },
                        indent=1,
                    )
                    args.out.write_text(text)
                    print("DONE", *key, result["flux"], scores, flush=True)


if __name__ == "__main__":
    main()
