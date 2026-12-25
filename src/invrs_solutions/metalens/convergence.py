"""Check that a design's score is physical rather than an artefact of the settings.

Example:
    python -m invrs_solutions.metalens.convergence results/metalens/design.csv
"""

import argparse
import dataclasses
import json
import pathlib

import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.metalens import challenge as metalens_challenge

from invrs_solutions.metalens import fast_solver, optimize

# Terms and layers; 48 layers resolve each pixel row of the 50 row design.
RESOLUTIONS = ((200, 25), (280, 25), (400, 25), (280, 48), (560, 48), (700, 48))
EXTRA_GAP_PX = 150


def _enhancement(density: onp.ndarray, terms: int, layers: int, gap_px: int = 0) -> list[float]:
    """Return enhancements, optionally with `gap_px` more air on both sides of the lens."""
    spec = metalens_challenge.METALENS_SPEC
    gap = gap_px * spec.grid_spacing
    wide_spec = dataclasses.replace(
        spec,
        pml_lens_offset=spec.pml_lens_offset + gap,
        pml_source_offset=spec.pml_source_offset + gap,
    )
    padded = onp.pad(density, ((gap_px, gap_px), (0, 0)), mode="edge")
    sim = fast_solver.FastSimParams(terms, layers, solver="symmetric")
    result = fast_solver.enhancement_ex(jnp.asarray(padded), sim, wide_spec)
    return onp.asarray(result).round(3).tolist()


def convergence_report(density: onp.ndarray) -> dict[str, list[float]]:
    """Return enhancements at 450, 550 and 650 nm for several numerical settings."""
    report = {}
    for terms, layers in RESOLUTIONS:
        report = {**report, f"terms={terms} layers={layers}": _enhancement(density, terms, layers)}
        print(list(report.items())[-1], flush=True)
    # The same harmonics density needs terms in proportion to the cell width.
    terms = round(280 * (800 + 2 * EXTRA_GAP_PX) / 800 / 2) * 2
    key = f"terms={terms} layers=25, period 22 um instead of 16 um"
    report = {**report, key: _enhancement(density, terms, 25, EXTRA_GAP_PX)}
    print(key, report[key], flush=True)
    return report


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    report = convergence_report(optimize.load_density(args.design))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
