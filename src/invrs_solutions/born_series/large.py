"""Simulate whole metalenses that are far larger than a unit cell.

A lens of index 2.4 pillars is designed with the usual unit-cell library, and then solved as a
whole, with every pillar coupled to its neighbours. The light has its electric field along the
pillars, so the problem is scalar. The field just above the lens is propagated to the focal
plane exactly, through its plane-wave spectrum.

Example:
    python -m invrs_solutions.born_series.large --widths 100 1000 --output large.json
"""

import argparse
import dataclasses
import itertools
import math
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
from scipy import fft

from invrs_solutions.born_series import media, solver, timing


@dataclasses.dataclass(frozen=True)
class Lens:
    """Dimensions in micrometres. An f-number of 1 is a numerical aperture of 0.45."""

    width: float
    wavelength: float = 0.55
    index: float = 2.4  # Of the pillars and the substrate.
    thickness: float = 1.0
    pixel: float = 0.02
    cell: int = 11  # Pixels per pillar: 220 nm, below the wavelength in the substrate.
    f_number: float = 1.0

    @property
    def focal(self) -> float:
        """Return the focal length."""
        return self.width * self.f_number

    @property
    def cells(self) -> int:
        """Return the number of pillars."""
        return round(self.width / (self.cell * self.pixel))


@dataclasses.dataclass(frozen=True)
class Numerics:
    """Grid and absorber settings; lengths in micrometres."""

    oversample: int = 1
    border: float = 2.5
    side: float = 1.0  # Free space between the lens and the absorbers at its sides.
    buffer: float = 0.5  # Space below and above the lens.
    absorption: float = 4.0
    source_width: float = 0.04


FILLS = tuple(range(1, 11))  # Pillar widths in pixels.


def _profile(lens: Lens, numerics: Numerics) -> tuple[onp.ndarray, onp.ndarray, int]:
    """Return z in micrometres from the bottom of the pillars, a pillar mask, and the border."""
    step = lens.pixel / numerics.oversample
    border = round(numerics.border / step)
    below, inside = round(numerics.buffer / step), round(lens.thickness / step)
    total = fft.next_fast_len(2 * (border + below) + inside)
    z = (onp.arange(total) + 0.5 - border - below) * step
    return z, (z > 0) & (z < lens.thickness), border


def _solve(
    lens: Lens, numerics: Numerics, solid: onp.ndarray, aperture: onp.ndarray, border_x: int,
    dtype: Any, tolerance: float, method: str,
) -> tuple[onp.ndarray, onp.ndarray, solver.Solution, float]:
    """Return the field and its slope along z above the lens, the solution and the time.

    Args:
        lens: The lens, for its materials and wavelength.
        numerics: Numerical settings.
        solid: Whether each column of the grid is inside a pillar.
        aperture: Amplitude of the incident wave in each column.
        border_x: Points of absorber at each side; zero makes the columns periodic.
        dtype: Complex type of the computation.
        tolerance: Relative residual to reach.
        method: Solver method.
    """
    z, pillar, border = _profile(lens, numerics)
    k, step = 2 * onp.pi / lens.wavelength, lens.pixel / numerics.oversample
    core = lens.index**2
    shape = (solid.size, z.size)
    eps = onp.where(z < 0, core, 1.0)[None] + onp.outer(solid, pillar) * (core - 1)
    eps = eps + 1j * media.absorber(shape, (border_x, border), numerics.absorption)
    # A smooth sheet in the substrate, scaled to launch a wave of the aperture's amplitude.
    centre, width = -0.6 * numerics.buffer, numerics.source_width
    sheet = onp.exp(-0.5 * ((z - centre) / width) ** 2) / (width * onp.sqrt(2 * onp.pi))
    sheet = -2j * k * lens.index * onp.exp((k * lens.index * width) ** 2 / 2) * sheet
    system = solver.make_system(solver.Grid(shape, step), k, jnp.asarray(eps, dtype))
    drive = jnp.asarray(onp.outer(aperture, sheet), dtype)
    solution, seconds = timing.timed_solve(
        system, drive, method=method, tolerance=tolerance,
    )
    plane = int(onp.searchsorted(z, lens.thickness + 0.6 * numerics.buffer))
    rows = onp.asarray(solution.field[:, plane - 1 : plane + 1])
    # Averaging and differencing two rows is accurate to second order between them.
    return rows.mean(1), (rows[:, 1] - rows[:, 0]) / step, solution, seconds


def library(lens: Lens, numerics: Numerics) -> onp.ndarray:
    """Return the complex transmission of periodic pillars for each of `FILLS`."""
    result = []
    for fill in FILLS:
        solid = _pillar(lens, fill, numerics.oversample)
        field, _, solution, _ = _solve(
            lens, numerics, solid, onp.ones(solid.size), 0, jnp.complex128, 1e-8, solver.GMRES
        )
        if solution.residual > 1e-6:
            raise RuntimeError(f"The unit cell with fill {fill} did not converge.")
        result.append(field.mean())
    return onp.asarray(result)


def _pillar(lens: Lens, fill: int, oversample: int) -> onp.ndarray:
    start = (lens.cell - fill) // 2
    index = onp.arange(lens.cell)
    return onp.repeat((index >= start) & (index < start + fill), oversample)


def choose(lens: Lens, transmission: onp.ndarray) -> onp.ndarray:
    """Return the index into `FILLS` of each pillar, by matching the phase of an ideal lens."""
    x = (onp.arange(lens.cells) - (lens.cells - 1) / 2) * lens.cell * lens.pixel
    k = 2 * onp.pi / lens.wavelength
    ideal = onp.exp(-1j * k * (onp.hypot(x, lens.focal) - lens.focal))
    offsets = onp.exp(2j * onp.pi * onp.arange(16) / 16)
    overlap = onp.real(transmission[:, None, None] * onp.conj(ideal * offsets[:, None]))
    best = int(overlap.max(0).sum(1).argmax())
    return overlap[:, best].argmax(0)


def focus(lens: Lens, field: onp.ndarray, slope: onp.ndarray | None, step: float,
          distance: float) -> dict[str, float]:
    """Return the peak intensity and the power near the axis in the focal plane.

    Only waves that travel upwards are kept. `slope` is needed to separate them and to include
    obliquity; without it, all waves are taken to travel upwards.
    """
    k = 2 * onp.pi / lens.wavelength
    # Padding grows with the focal length, so that light at wide angles does not wrap around.
    size = fft.next_fast_len(2 * math.ceil(lens.f_number) * field.size)
    kx = 2 * onp.pi * onp.fft.fftfreq(size, step)
    kz = onp.sqrt(onp.maximum(k**2 - kx**2, 0))
    travels = kz > 1e-3 * k
    spectrum = onp.fft.fft(field, size)
    if slope is not None:
        safe = onp.where(travels, kz, 1)
        spectrum = (spectrum + onp.fft.fft(slope, size) / (1j * safe)) / 2
    spectrum = onp.where(travels, spectrum * onp.exp(1j * kz * distance), 0)
    image = onp.fft.ifft(spectrum)[: field.size]
    flux = onp.imag(onp.conj(image) * onp.fft.ifft(1j * kz * spectrum)[: field.size]) / k
    x = (onp.arange(field.size) + 0.5 - field.size / 2) * step
    # Three times the diffraction-limited full width at half maximum, 0.886 wavelength / (2 NA).
    aperture = onp.sin(onp.arctan(0.5 / lens.f_number))
    near = onp.abs(x) < 1.5 * 0.886 * lens.wavelength / (2 * aperture)
    return {"peak": float((onp.abs(image) ** 2).max()), "power": float(flux[near].sum() * step)}


def run(
    lens: Lens, numerics: Numerics = Numerics(), dtype: Any = jnp.complex64,
    tolerance: float = 1e-4, method: str = solver.GMRES,
) -> dict:
    """Design one lens, solve it as a whole and compare it with the unit-cell prediction."""
    step = lens.pixel / numerics.oversample
    transmission = library(lens, numerics)
    fills = choose(lens, transmission)
    columns = onp.concatenate([_pillar(lens, FILLS[i], numerics.oversample) for i in fills])
    side, border = round(numerics.side / step), round(numerics.border / step)
    pad = side + border
    extra = fft.next_fast_len(columns.size + 2 * pad) - columns.size
    pads = (extra // 2, extra - extra // 2)
    # The incident wave covers the lens and fades within half the space at its sides.
    x = (onp.arange(columns.size + extra) + 0.5 - (columns.size + extra) / 2) * step
    edge = (columns.size * step + numerics.side) / 2
    aperture = 1 / (1 + onp.exp((onp.abs(x) - edge) / 0.05))
    field, slope, solution, seconds = _solve(
        lens, numerics, onp.pad(columns, pads), aperture, border, dtype, tolerance, method
    )
    # The plane of the field lies 0.6 of the buffer above the lens.
    distance = lens.focal - 0.6 * numerics.buffer
    whole = focus(lens, field, slope, step, distance)
    local = onp.pad(onp.repeat(transmission[fills], lens.cell * numerics.oversample), pads)
    cells = focus(lens, local, None, step, distance)
    incident = lens.index * columns.size * step
    ideal = focus(
        lens, onp.abs(aperture) * onp.sqrt(lens.index) * onp.exp(
            -2j * onp.pi / lens.wavelength * (onp.hypot(x, lens.focal) - lens.focal)
        ), None, step, lens.focal,
    )
    return {
        "kind": "cross-check", "width_um": lens.width, "f_number": lens.f_number,
        "pillars": lens.cells,
        "oversample": numerics.oversample, "border": numerics.border,
        "grid": solution.field.shape, "points": int(onp.prod(solution.field.shape)),
        "dtype": str(jnp.dtype(dtype)), "tolerance": tolerance, "method": method,
        "iterations": int(solution.iterations), "residual": float(solution.residual),
        "seconds": seconds, "peak_gb_so_far": timing.peak_gb(), "device": timing.device_name(),
        "efficiency_full_wave": whole["power"] / incident,
        "efficiency_unit_cells": cells["power"] / incident,
        "peak_over_ideal_full_wave": whole["peak"] / ideal["peak"],
        "peak_over_ideal_unit_cells": cells["peak"] / ideal["peak"],
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=float, nargs="+", required=True)
    parser.add_argument("--f-numbers", type=float, nargs="+", default=[Lens(1.0).f_number])
    parser.add_argument("--oversample", type=int, default=1)
    parser.add_argument("--border", type=float, default=Numerics().border)
    parser.add_argument("--dtype", default="complex64")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--method", default=solver.GMRES)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    table = timing.Table(args.output)
    numerics = Numerics(oversample=args.oversample, border=args.border)
    for width, f_number in itertools.product(args.widths, args.f_numbers):
        lens = Lens(width, f_number=f_number)
        table.add(run(lens, numerics, jnp.dtype(args.dtype), args.tolerance, args.method))


if __name__ == "__main__":
    main()
