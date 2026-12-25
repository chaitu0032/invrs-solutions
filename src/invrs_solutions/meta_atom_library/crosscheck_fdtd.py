"""Transmission of one meta-atom from Meep, a finite-difference time-domain solver.

Independent of the challenge's solver, which expands fields in plane waves: here
Maxwell's equations are stepped in time on a grid. Only numpy and Meep are needed. The
unit cell is periodic, and light arrives from the substrate at normal incidence. Results
are divided by those of the bare substrate, which removes source and propagation. The
tiny loss that the challenge adds to its materials (extinction 1e-4) is left out.
"""

import argparse
import functools
import pathlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np

BARE, FILM = "bare", "film"  # No solid at all, and a full layer of it.
PML_SUBSTRATE, PML_AIR = 0.9, 0.6
SOURCE_GAP, SUBSTRATE_GAP, AIR_GAP = 0.1, 0.5, 0.4
MONITOR_HEIGHT = 0.3  # Above the atom, um.
RELATIVE_BANDWIDTH = 0.3
CHECK_INTERVAL, MAX_TIME = 5.0, 600.0  # Some atoms ring for long.


class Structure:
    """Permittivity averaged over the grid cell around any point of the Yee grid.

    All interfaces are parallel to the axes. The permittivity seen by a field component
    is therefore averaged arithmetically across that component's direction, and then
    harmonically along it, which keeps the error of second order in the grid spacing.
    """

    def __init__(
        self,
        atom: np.ndarray,
        pitch: float,
        resolution: int,
        layer: tuple[float, float],
        materials: tuple[float, float],
    ) -> None:
        """Describe a layer (bottom, top) with materials (substrate, solid) in air."""
        self.spacing, self.layer, self.substrate = 1 / resolution, layer, materials[0]
        self.points = round(2 * pitch * resolution)  # Half cells per period.
        image = np.where(atom, materials[1], 1.0)
        # Repeat pixels until half a grid cell is a whole number of them.
        repeat = self.points // np.gcd(self.points, image.shape[0])
        image = image.repeat(repeat, axis=0).repeat(repeat, axis=1)
        half = image.shape[0] // self.points
        # Pixels of the cell around each point; the center of the period is a grid point.
        centers = np.arange(self.points)[:, None] * half + image.shape[0] // 2
        self.cells = (centers + np.arange(-half, half)) % image.shape[0]
        self.image = image
        self.cache: dict[tuple[float, float], np.ndarray] = {}

    def shares(self, z: float) -> tuple[float, float]:
        """Return the shares of a cell at height z in the substrate and in the layer."""
        low, high = z - self.spacing / 2, z + self.spacing / 2
        bottom, top = (min(max(edge, low), high) for edge in self.layer)
        shares = (bottom - low) / self.spacing, (top - bottom) / self.spacing
        return round(shares[0], 6), round(shares[1], 6)

    def average(self, substrate: float, layer: float) -> np.ndarray:
        """Return (x, y, component) permittivities at one height, given the shares."""
        air = 1 - substrate - layer
        outside = substrate * self.substrate + air
        rows = self.image[:, self.cells].mean(axis=-1)  # (pixel x, point y)
        columns = self.image[self.cells].mean(axis=1)  # (point x, pixel y)
        inverse_x = (1 / (outside + layer * rows))[self.cells].mean(axis=1)
        inverse_y = (1 / (outside + layer * columns))[:, self.cells].mean(axis=-1)
        mean = rows[self.cells].mean(axis=1)
        inverse_z = substrate / self.substrate + air + layer / mean
        return 1 / np.stack([inverse_x, inverse_y, inverse_z], axis=-1)

    def __call__(self, x: float, y: float, z: float) -> np.ndarray:
        """Return the permittivities for Ex, Ey and Ez at a point of the Yee grid."""
        shares = self.shares(z)
        if shares not in self.cache:
            self.cache = {**self.cache, shares: self.average(*shares)}
        i, j = (round(2 * u / self.spacing) % self.points for u in (x, y))
        return np.asarray(self.cache[shares][i, j])


def settled(
    amplitude: Callable[[], np.ndarray], tolerance: float
) -> tuple[Callable[[Any], bool], list[float]]:
    """Return a stopping condition on the amplitude, and the changes it has seen."""
    changes: list[float] = []
    state = {"next": 0.0, "last": np.zeros(2, dtype=complex)}

    def condition(sim: Any) -> bool:
        now = sim.round_time()
        if now < state["next"]:
            return False
        current = amplitude()
        scale = max(abs(current).max(), np.finfo(float).tiny)
        changes.append(float(abs(current - state["last"]).max() / scale))
        state.update(next=now + CHECK_INTERVAL, last=current)
        return max(changes[-2:]) < tolerance and len(changes) > 2 or now > MAX_TIME

    return condition, changes


def simulate(data: Any, name: str, resolution: int, tolerance: float) -> dict[str, Any]:
    """Return the mean transmitted Ex and Ey above atom `name`, for equal excitation."""
    import meep as mp

    mp.verbosity(0)
    pitch, height = float(data["pitch"]), float(data["thickness"])
    frequency = 1 / float(data["wavelength"])
    solid, substrate = complex(data["solid"]).real, complex(data["substrate"]).real
    # Whole grid cells, so that the interfaces lie at the same place in every run.
    length = PML_SUBSTRATE + SOURCE_GAP + SUBSTRATE_GAP + height + AIR_GAP + PML_AIR
    length = np.ceil(length * resolution) / resolution
    bottom = -length / 2 + PML_SUBSTRATE + SOURCE_GAP + SUBSTRATE_GAP
    if name == BARE:
        atom = np.zeros((1, 1), dtype=bool)
    elif name == FILM:
        atom = np.ones((1, 1), dtype=bool)
    else:
        atom = data["atoms"][int(name)]
    layer = (bottom, bottom + height)
    structure = Structure(atom, pitch, resolution, layer, (substrate, solid))

    @functools.cache
    def medium(*permittivities: float) -> Any:
        """Return the medium with these permittivities; creating one is slow."""
        return mp.Medium(epsilon_diag=mp.Vector3(*permittivities))

    def material(point: Any) -> Any:
        """Return the averaged medium at a point."""
        return medium(*structure(point.x, point.y, point.z).tolist())

    def slab(low: float, high: float, filling: Any) -> Any:
        """Return a laterally infinite block."""
        size = mp.Vector3(mp.inf, mp.inf, high - low)
        return mp.Block(size, center=mp.Vector3(0, 0, (low + high) / 2), material=filling)

    # Calling `material` takes most of the time, so only do it around the layer. No block
    # may leave the cell, because Meep repeats the geometry along z too.
    low, high = bottom - 1 / resolution, bottom + height + 1 / resolution
    base = slab(-length / 2, low, mp.Medium(epsilon=substrate))
    plane = mp.Vector3(pitch, pitch, 0)
    pulse = mp.GaussianSource(frequency, fwidth=RELATIVE_BANDWIDTH * frequency)
    source = mp.Vector3(0, 0, bottom - SUBSTRATE_GAP)
    sim = mp.Simulation(
        cell_size=mp.Vector3(pitch, pitch, length),
        resolution=resolution,
        geometry=[base, slab(low, high, material)],
        eps_averaging=False,  # Done by `Structure`; Meep's own fails for these shapes.
        boundary_layers=[
            mp.PML(PML_SUBSTRATE, direction=mp.Z, side=mp.Low),
            mp.PML(PML_AIR, direction=mp.Z, side=mp.High),
        ],
        k_point=mp.Vector3(),
        sources=[
            mp.Source(pulse, component=c, center=source, size=plane)
            for c in (mp.Ex, mp.Ey)
        ],
    )
    monitor = {"center": mp.Vector3(0, 0, bottom + height + MONITOR_HEIGHT), "size": plane}
    fields = sim.add_dft_fields([mp.Ex, mp.Ey], frequency, 0, 1, **monitor)
    sim.init_sim()
    weights = np.squeeze(sim.get_array_metadata(dft_cell=fields)[3])

    def amplitude() -> np.ndarray:
        """Return the zeroth order, i.e. the mean of the fields over the unit cell."""
        arrays = [sim.get_dft_array(fields, c, 0) for c in (mp.Ex, mp.Ey)]
        return np.array([(a * weights).sum() / weights.sum() for a in arrays])

    condition, changes = settled(amplitude, tolerance)
    sim.run(until_after_sources=condition)
    return {
        "amplitude": amplitude(),
        "time": sim.round_time(),
        "change": changes[-1],
    }


def main() -> None:
    """Simulate one atom, `bare` or `film`, described by a file of `crosscheck_rcwa`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=pathlib.Path)
    parser.add_argument("--atom", required=True, help=f"index, {BARE!r} or {FILM!r}")
    parser.add_argument("--resolution", type=int, required=True, help="cells per um")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    with np.load(args.inputs) as data:
        result = simulate(data, args.atom, args.resolution, args.tolerance)
        wavelength = float(data["wavelength"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        **result,
        atom=args.atom,
        resolution=args.resolution,
        wavelength=wavelength,
    )
    seconds = time.monotonic() - start
    print(f"{result} {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
