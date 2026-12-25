"""Run the five scattering cases that `IvoVellekoop/wavesim_benchmarks` uses to compare solvers.

Only the parameters of the cases were taken from there. This module writes our fields and
timings; the benchmark's own functions then compute the errors of all solvers alike.

Example:
    python -m invrs_solutions.born_series.benchmark --case cylinder --ppw 5 10 --output out
"""

import argparse
import dataclasses
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
from scipy import fft
from scipy.signal import windows

from invrs_solutions.born_series import media, solver, timing


@dataclasses.dataclass(frozen=True)
class Case:
    """A domain in units of the wavelength. Objects have index 1.2 and a radius of 6."""

    size: tuple[float, ...]
    periodic: tuple[bool, ...]
    radius: float = 0.0  # Zero for free space.
    polarisation: int | None = None  # Axis of the source's field in the vector form.
    source_axis: int = 0  # The source is the first plane along this axis.
    point: bool = False  # A point source at the centre instead of a plane.
    index: float = 1.2


CASES = {
    "scalar-1d": Case((50.0,), (False,), point=True),
    "scalar-2d": Case((50.0, 10.0), (False, True)),
    "cylinder": Case((24.0, 24.0), (False, False), radius=6.0),
    "vector-3d": Case((5.0, 3.0, 2.0), (False, True, True), polarisation=1),
    "sphere": Case((24.0,) * 3, (False,) * 3, radius=6.0, polarisation=1, source_axis=2),
}
# Wavelengths of absorber on each side of an axis that is not periodic, and its strength. The
# contrast of the objects is only 0.44, so a stronger absorber would set the convergence: with
# 2.5 wavelengths at strength 2, the cylinder takes 970 iterations instead of 470.
BORDER = 5.0
ABSORPTION = 0.7
BORN_SLACK = 1.2  # See `solver.background`.


def _source(case: Case, points: tuple[int, ...]) -> onp.ndarray:
    """Return a point, a uniform plane, or a plane with tapered edges around an object."""
    if case.point:
        source = onp.zeros(points)
        source[tuple(n // 2 for n in points)] = 1
        return source
    source = onp.ones(points)
    for axis, n in enumerate(points):
        profile = onp.ones(n)
        if axis == case.source_axis:
            profile = onp.arange(n) == 0
        elif case.radius:
            profile = windows.tukey(n, 0.5)
        source = source * onp.reshape(profile, [-1 if i == axis else 1 for i in range(len(points))])
    return source


def _object(case: Case, points: tuple[int, ...], spacing: float) -> onp.ndarray:
    """Return the permittivity, with each point either inside or outside the object."""
    centred = onp.ogrid[tuple(slice(1, n + 1) for n in points)]
    square = sum((c * spacing - n * spacing / 2) ** 2 for c, n in zip(centred, points, strict=True))
    return onp.where(square < case.radius**2, case.index**2, 1.0)


def run(
    case: Case, points_per_wavelength: int, method: str, dtype: Any = jnp.complex64,
    tolerance: float = 1e-5, border: float = BORDER,
) -> tuple[onp.ndarray, dict]:
    """Return the field on the case's own grid, and the cost.

    With an object, the field without it is subtracted and both solves count, as in the
    benchmark. Points per wavelength refer to vacuum.
    """
    spacing = 1 / points_per_wavelength
    points = tuple(round(length * points_per_wavelength) for length in case.size)
    pads = []
    for n, periodic in zip(points, case.periodic, strict=True):
        total = n if periodic else fft.next_fast_len(n + 2 * round(border / spacing))
        pads.append(((total - n) // 2, total - n - (total - n) // 2))
    shape = tuple(n + sum(pad) for n, pad in zip(points, pads, strict=True))
    window = tuple(slice(pad[0], pad[0] + n) for n, pad in zip(points, pads, strict=True))
    loss = media.absorber(shape, tuple(pad[0] for pad in pads), ABSORPTION)
    drive = onp.pad(_source(case, points), pads)
    if case.polarisation is not None:
        drive = onp.stack([drive * (axis == case.polarisation) for axis in range(len(points))])
    media_list = [_object(case, points, spacing)] if case.radius else []
    grid, slack = solver.Grid(shape, spacing), BORN_SLACK if method == solver.BORN else 1.0
    fields, iterations, seconds, residuals = [], [], [], []
    for eps in [*media_list, onp.ones(points)]:
        padded = jnp.asarray(onp.pad(eps, pads, constant_values=1.0) + 1j * loss, dtype)
        system = solver.make_system(
            grid, 2 * onp.pi, padded, vector=case.polarisation is not None, slack=slack
        )
        solution, elapsed = timing.timed_solve(
            system, jnp.asarray(drive, dtype), method=method, tolerance=tolerance,
        )
        part = solution.field if case.polarisation is None else solution.field[case.polarisation]
        fields.append(onp.asarray(part[window]))
        iterations.append(int(solution.iterations))
        residuals.append(float(solution.residual))
        seconds.append(elapsed)
    field = fields[0] - fields[1] if case.radius else fields[0]
    return field, {
        "ppw": points_per_wavelength, "method": method, "dtype": str(jnp.dtype(dtype)),
        "tolerance": tolerance, "grid": shape, "iterations": iterations,
        "residual": max(residuals), "seconds": sum(seconds), "device": timing.device_name(),
        "peak_gb_so_far": timing.peak_gb(),
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--ppw", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=[solver.GMRES, solver.BORN])
    parser.add_argument("--dtype", default="complex64")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="A folder.")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    table = timing.Table(args.output / f"{args.case}_{args.dtype}.json")
    for ppw in args.ppw:
        for method in args.methods:
            field, row = run(CASES[args.case], ppw, method, jnp.dtype(args.dtype), args.tolerance)
            name = f"{args.case}_{ppw}_{method}_{args.dtype}.npy"
            onp.save(args.output / name, field)
            table.add({"case": args.case, "field": name, **row})


if __name__ == "__main__":
    main()
