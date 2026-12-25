"""Score designs with the unmodified challenge at its default settings, in 64 bit.

Unlike `finalize`, this accepts published designs of any thickness and calls the
challenge exactly as the leaderboard does, with all wavelengths in one simulation. It
needs roughly 30 GB of memory; `evaluate` gives the same numbers with a third of that.

Example:
    python -m invrs_solutions.metalens.official_score --output scores.json a.npz b.csv
"""

import argparse
import dataclasses
import json
import pathlib
import time

import jax
import jax.numpy as jnp
from invrs_gym import challenges

from invrs_solutions.metalens import fast_solver, geometry, optimize

jax.config.update("jax_enable_x64", True)
# Keeps GPUs from using reduced-precision TF32 products in any 32 bit computation.
jax.config.update("jax_default_matmul_precision", "highest")


def official_score(path: pathlib.Path) -> dict[str, object]:
    """Return the official metrics, geometry and reduced-solver values of a design."""
    density = optimize.load_density(path)
    challenge = challenges.metalens()
    seed = challenge.component.seed_density
    masks = {} if density.shape == seed.shape else {"fixed_solid": None, "fixed_void": None}
    params = dataclasses.replace(seed, array=jnp.asarray(density, float), **masks)
    start = time.time()
    response, aux = challenge.component.response(params)
    metrics = challenge.metrics(response, params, aux)
    return {
        "design": path.stem,
        "eval_metric": float(challenge.eval_metric(response)),
        "enhancement_ex": [float(value) for value in response.enhancement_ex],
        "metrics": {key: float(value) for key, value in metrics.items()},
        "seconds": round(time.time() - start, 1),
        "reduced_solver": [float(v) for v in fast_solver.enhancement_ex(jnp.asarray(density))],
        "geometry": geometry.geometry_report(density),
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=pathlib.Path, nargs="+")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores: list[dict[str, object]] = []
    for path in args.designs:
        scores = [*scores, official_score(path)]
        print(json.dumps(scores[-1]), flush=True)
        args.output.write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    main()
