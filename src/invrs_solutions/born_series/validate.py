"""Validate the solver against the exact fields of a dielectric cylinder.

Example:
    python -m invrs_solutions.born_series.validate --output mie.json
"""

import argparse
import dataclasses
import pathlib

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.born_series import media, mie, solver, timing

# Points closer than this to the interface, in micrometres, are left out of the second error.
INTERFACE_ZONE = 0.1
METHODS = (solver.BORN, solver.COCR, solver.GMRES)
SLACK = {solver.BORN: 1.5, solver.COCR: 1.0, solver.GMRES: 1.0}  # See `solver.background`.


@dataclasses.dataclass(frozen=True)
class Case:
    """A cylinder of refractive index `index` in vacuum; lengths in micrometres."""

    index: complex
    radius: float
    wavelength: float = 1.0
    in_plane: bool = False
    spacing: float = 0.02
    margin: float = 0.5  # Vacuum between the cylinder and the absorber.
    absorber: float = 2.5
    strength: float = 4.0
    ramp: float = 3.0  # Power with which the absorption rises.


def run(
    case: Case, method: str, tolerance: float = 1e-8, max_iterations: int = 5000,
    slack: float | None = None,
) -> dict:
    """Solve one case, and compare the scattered field outside the absorber with Mie theory."""
    border = round(case.absorber / case.spacing)
    size = 2 * (border + round((case.radius + case.margin) / case.spacing))
    grid = solver.Grid((size, size), case.spacing)
    x, y = (axis - size * case.spacing / 2 for axis in grid.coordinates())
    k0, contrast = 2 * onp.pi / case.wavelength, case.index**2 - 1
    fraction = media.disc_fraction(x, y, case.spacing, case.radius)
    loss = 1j * media.absorber(grid.shape, (border, border), case.strength, case.ramp)
    scalar = 1 + contrast * fraction + loss
    wave = onp.exp(1j * k0 * x) * onp.ones_like(y)
    if case.in_plane:
        rho = onp.hypot(x, y)
        tensor = media.smoothed_tensor(fraction, (x / rho, y / rho), case.index**2, 1.0)
        incident = onp.stack([onp.zeros_like(wave), wave])
        excess = tensor - onp.eye(2)[:, :, None, None]
        source = k0**2 * onp.einsum("ij...,j...->i...", excess, incident)
        eps = tensor + loss * onp.eye(2)[:, :, None, None]
    else:
        source, eps = k0**2 * contrast * fraction * wave, scalar
    range_of = onp.concatenate([scalar.ravel(), [case.index**2]])
    if case.in_plane:
        # Averages of a metal and air along the normal can lie far outside the range of the two.
        harmonic = 1 / (fraction / case.index**2 + 1 - fraction)
        range_of = onp.concatenate([range_of, harmonic.ravel()])
    system = solver.make_system(
        grid, k0, jnp.asarray(eps), vector=case.in_plane, centre_from=jnp.asarray(range_of),
        slack=slack or SLACK[method],
    )
    solution, seconds = timing.timed_solve(
        system, jnp.asarray(source), method=method, tolerance=tolerance,
        max_iterations=max_iterations,
    )
    field = onp.asarray(solution.field)
    window = (..., slice(border, -border), slice(border, -border))
    exact = mie.scattered_field(
        x[border:-border], y[:, border:-border], k0, case.radius, case.index,
        in_plane=case.in_plane,
    )
    # Cells cut by the interface hold an average of a field that may jump there.
    whole = (fraction[window] == 0) | (fraction[window] == 1)
    rho = onp.hypot(x[border:-border], y[:, border:-border])
    away = whole & (onp.abs(rho - case.radius) > INTERFACE_ZONE)
    return {
        **dataclasses.asdict(case), "index": str(case.index), "method": method, "points": size,
        "relative_error": _error(field[window], exact, whole),
        "relative_error_away_from_interface": _error(field[window], exact, away),
        "slack": slack or SLACK[method],
        "iterations": int(solution.iterations), "residual": float(solution.residual),
        "seconds": seconds,
        "device": timing.device_name(),
    }


def _error(field: onp.ndarray, exact: onp.ndarray, where: onp.ndarray) -> float:
    difference = onp.linalg.norm((field - exact)[..., where])
    return float(difference / onp.linalg.norm(exact[..., where]))


def plain_series_scan() -> list[tuple[Case, float]]:
    """Return cases and slacks from which to pick good settings for the plain series."""
    return [
        (Case(2.4, 0.5, in_plane=p, strength=a, ramp=r), slack)
        for p in (False, True) for a, r in ((1.0, 2.0), (2.0, 2.0), (4.0, 3.0))
        for slack in (1.0, 1.2, 1.5, 2.0, 3.0)
    ]


def cases() -> list[Case]:
    """Return a grid refinement, an absorber check, and a sweep of index and size."""
    base = [Case(2.4, 0.5, in_plane=p, spacing=h) for p in (False, True)
            for h in (0.04, 0.02, 0.01, 0.005)]
    border = [Case(2.4, 0.5, in_plane=p, spacing=0.01, absorber=5.0) for p in (False, True)]
    index = [Case(n, 0.5, in_plane=p, spacing=0.01) for p in (False, True) for n in (1.5, 3.5)]
    size = [Case(2.4, r, spacing=0.02) for r in (1.0, 2.0, 4.0)]
    metal = [Case(0.2 + 3.4j, 0.5, in_plane=p, spacing=0.01) for p in (False, True)]
    return [*base, *border, *index, *size, *metal]


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--plain-scan", action="store_true", help="Tune the plain series only.")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    table = timing.Table(args.output)
    if args.plain_scan:
        for case, slack in plain_series_scan():
            table.add(run(case, solver.BORN, max_iterations=args.max_iterations, slack=slack))
        return
    for case in cases():
        for method in METHODS:
            table.add(run(case, method, max_iterations=args.max_iterations))


if __name__ == "__main__":
    main()
