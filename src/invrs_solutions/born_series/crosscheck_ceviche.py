"""Score ceviche designs with the modified Born series and with the official solver.

Example:
    python -m invrs_solutions.born_series.crosscheck_ceviche --output ceviche.json \\
        --designs results/born_series/designs --oversample 1 2 3
"""

import argparse
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as onp
from totypes import types

from invrs_solutions.born_series import ceviche, solver, timing

CHALLENGES = ("waveguide_bend", "mode_converter", "beam_splitter", "power_splitter")
SOLVED = 1e-6  # Largest residual accepted as converged.


def official(device: ceviche.Device, design: onp.ndarray) -> dict:
    """Return the score and powers of the unmodified challenge, and the time it took."""
    component = device.challenge.component
    params = component.init(jax.random.PRNGKey(0))

    def replace(leaf: object) -> object:
        return jnp.asarray(design) if not isinstance(leaf, types.Density2DArray) else (
            types.Density2DArray(**{**vars(leaf), "array": jnp.asarray(design)})
        )

    params = jax.tree_util.tree_map(
        replace, params, is_leaf=lambda x: isinstance(x, types.Density2DArray)
    )
    start = time.perf_counter()
    response, _ = component.response(params)
    powers = onp.abs(onp.asarray(response.s_parameters)[:, 0, :]) ** 2
    seconds = time.perf_counter() - start
    metric = float(device.challenge.eval_metric(response))
    return {"kind": "official", "eval_metric": metric, "powers": powers.tolist(),
            "seconds": seconds}


def crosscheck(disc: ceviche.Discretisation, method: str, dtype: str, tolerance: float) -> dict:
    """Return the score from the Born series, which is not an official score."""
    slack = 1.5 if method == solver.BORN else 1.0
    powers, iterations, residuals, seconds = [], [], [], []
    for wavelength in disc.device.wavelengths:
        system, drive = ceviche.prepare(disc, wavelength, slack, jnp.dtype(dtype))
        solution, elapsed = timing.timed_solve(
            system, drive, method=method, tolerance=tolerance,
        )
        powers.append(onp.asarray(ceviche.port_powers(disc, wavelength, solution.field), float))
        iterations.append(int(solution.iterations))
        residuals.append(float(solution.residual))
        seconds.append(elapsed)
    return {
        "kind": "cross-check", "derivative": disc.derivative, "oversample": disc.oversample,
        "method": method, "dtype": dtype, "tolerance": tolerance, "grid": disc.grid.shape,
        "eval_metric": ceviche.eval_metric(disc.device, onp.stack(powers)),
        "iterations": iterations, "residual": max(residuals),
        "converged": max(residuals) <= max(tolerance, SOLVED),
        "seconds": seconds, "peak_gb_so_far": timing.peak_gb(), "device": timing.device_name(),
        "powers": onp.stack(powers).tolist(),
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--oversample", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--only", default="", help="Use only designs whose name contains this.")
    parser.add_argument("--extra", action="store_true", help="Also compare methods and precision.")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    table = timing.Table(args.output)
    found = [p for c in CHALLENGES for p in sorted(args.designs.glob(f"{c}_*"))]
    paths = [p for p in found if args.only in p.stem]
    if not paths:
        raise ValueError(f"No design in {args.designs} matches {args.only!r}.")
    for path in paths:
        name = next(c for c in CHALLENGES if path.stem.startswith(c))
        design = ceviche.load_design(path)
        device = ceviche.make_device(f"ceviche_{name}", design)
        label = {"design": path.stem}
        table.add({**label, **official(device, design)})
        runs = [(1, solver.FINITE_DIFFERENCE, solver.GMRES, "complex128", 1e-8)]
        runs += [(r, solver.SPECTRAL, solver.GMRES, "complex128", 1e-8) for r in args.oversample]
        if args.extra:
            runs += [(1, solver.SPECTRAL, solver.BORN, "complex128", 1e-8),
                     (1, solver.SPECTRAL, solver.COCR, "complex128", 1e-8),
                     (1, solver.SPECTRAL, solver.GMRES, "complex64", 1e-5)]
        for oversample, derivative, method, dtype, tolerance in runs:
            disc = ceviche.discretise(device, oversample, derivative)
            table.add({**label, **crosscheck(disc, method, dtype, tolerance)})


if __name__ == "__main__":
    main()
