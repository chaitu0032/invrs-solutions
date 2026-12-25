"""Score one binary design officially and write the summary, design and figure.

Example:
    python -m invrs_solutions.metalens.finalize best.npz --output-dir results/metalens
"""

import argparse
import json
import pathlib
import time

import jax.numpy as jnp
import numpy as onp

from invrs_solutions.metalens import evaluate, fast_solver, geometry, optimize, plot

SPECTRUM_WAVELENGTHS = tuple(onp.linspace(0.43, 0.67, 25).round(4).tolist())


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    density = geometry.binarize(optimize.load_density(args.design))
    report = geometry.geometry_report(density)
    start = time.time()
    official = evaluate.official_metrics(density)
    official_seconds = time.time() - start
    print(json.dumps({**official, **report}), flush=True)

    sim = fast_solver.FastSimParams(wavelengths=SPECTRUM_WAVELENGTHS)
    spectrum = fast_solver.enhancement_ex(jnp.asarray(density), sim)
    reduced = fast_solver.enhancement_ex(jnp.asarray(density))
    plot.save_figure(
        args.output_dir / "metalens.png",
        density,
        onp.stack([onp.asarray(SPECTRUM_WAVELENGTHS), onp.asarray(spectrum)]),
        dict(zip(fast_solver.DEFAULT_WAVELENGTHS, official["enhancement_ex"])),
        min(report["min_width_nm"], report["min_spacing_nm"]),
        official["eval_metric"],
    )
    onp.savetxt(args.output_dir / "design.csv", density, fmt="%d", delimiter=",")
    summary = {
        "challenge": "metalens",
        "official": official,
        "official_eval_seconds": round(official_seconds, 1),
        "reduced_solver_enhancement_ex": onp.asarray(reduced).tolist(),
        "geometry": report,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
