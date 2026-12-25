"""Evaluate metalens designs with the vector form of the modified Born series.

Example:
    python -m invrs_solutions.born_series.crosscheck_metalens --output metalens.json \\
        --oversample 1 2 3 --sampling edges centres results/metalens/design.csv
"""

import argparse
import dataclasses
import itertools
import pathlib

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.born_series import metalens, solver, timing

BARE = "bare"  # The interface without a lens.
# Our lens is resonant: COCR reaches a residual of 1e-7 in 2600 iterations, but GMRES needs more
# than 12000 at 550 nm, even with cycles of 120.
METHOD = solver.COCR
RESTART = 10


def load(path: str) -> onp.ndarray:
    """Return a density, ambient side first, or the bare interface."""
    if path == BARE:
        density = onp.zeros((metalens.SPEC.grid_shape[0], 50))
        density[:, -1] = 1
        return density
    density = onp.loadtxt(path, delimiter=",")
    if not ((density >= 0) & (density <= 1)).all():
        raise ValueError(f"{path} has densities outside 0 to 1.")
    return density


def evaluate(
    density: onp.ndarray, settings: metalens.Settings, wavelengths: tuple[float, ...],
    in_plane: bool, dtype: str, tolerance: float, max_iterations: int,
    method: str = METHOD, restart: int = RESTART,
) -> dict:
    """Return the enhancement at each wavelength, which is not an official score, and its cost."""
    layout = metalens.make_layout(density, settings)
    values, iterations, residuals, seconds = [], [], [], []
    for wavelength in wavelengths:
        system, drive = metalens.prepare(
            layout, settings, wavelength, in_plane, dtype=jnp.dtype(dtype)
        )
        solution, elapsed = timing.timed_solve(
            system, drive, tolerance=tolerance, max_iterations=max_iterations,
            method=method, restart=restart,
        )
        values.append(
            metalens.enhancement(layout, settings, wavelength, solution.field, in_plane)
        )
        iterations.append(int(solution.iterations))
        residuals.append(float(solution.residual))
        seconds.append(elapsed)
    return {
        "field": "ex" if in_plane else "ey", **dataclasses.asdict(settings), "dtype": dtype,
        "method": method, "restart": restart,
        "tolerance": tolerance, "grid": layout.grid.shape, "wavelengths": wavelengths,
        "enhancement": values, "min": min(values), "iterations": iterations,
        "residual": max(residuals), "seconds": seconds, "peak_gb_so_far": timing.peak_gb(),
        "device": timing.device_name(),
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", help=f"CSV files, or {BARE!r}.")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--oversample", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--sampling", nargs="+", default=[metalens.EDGES])
    parser.add_argument("--border", type=float, nargs="+", default=[metalens.Settings().border])
    parser.add_argument(
        "--absorption", type=float, nargs="+", default=[metalens.Settings().absorption]
    )
    parser.add_argument("--wavelengths", type=float, nargs="+", default=metalens.WAVELENGTHS)
    parser.add_argument("--ey", action="store_true", help="Compute the scalar Ey response.")
    parser.add_argument("--dtype", default="complex128")
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--methods", nargs="+", default=[METHOD])
    parser.add_argument("--restart", type=int, nargs="+", default=[RESTART])
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    table = timing.Table(args.output)
    # A restart length means nothing to the other methods.
    methods = [(m, r) for m in args.methods
               for r in (args.restart if m == solver.GMRES else [RESTART])]
    variants = itertools.product(
        args.sampling, args.border, args.absorption, args.oversample, methods
    )
    for path, variant in itertools.product(args.designs, list(variants)):
        sampling, border, absorption, oversample, (method, restart) = variant
        settings = metalens.Settings(
            oversample=oversample, sampling=sampling, border=border, absorption=absorption
        )
        row = evaluate(
            load(path), settings, tuple(args.wavelengths), not args.ey, args.dtype,
            args.tolerance, args.max_iterations, method, restart,
        )
        table.add({"kind": "cross-check", "design": pathlib.Path(path).stem, **row})


if __name__ == "__main__":
    main()
