"""Leaderboard-equivalent evaluation of a binarized meta-atom library.

Settings follow `invrs_leaderboard/utils.py`: 64-bit precision, 300 Fourier terms
and 11 wavelengths between 450 and 650 nm. The metric at the challenge's default
settings (200 terms, 3 wavelengths) is reported alongside; it is easier to satisfy.
A design is compliant only if its measured width and spacing reach the challenge's
12 px minimum.
"""

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import imageruler
import jax
import jax.numpy as jnp
import numpy as np
from imageruler.imageruler import IgnoreScheme
from invrs_gym.challenges.library import challenge as library

from invrs_solutions.meta_atom_library import lock, problem

EVAL_WAVELENGTHS = tuple(round(0.45 + 0.02 * i, 2) for i in range(11))
EVAL_NUM_TERMS = 300
# Tolerates notches of 1-2 px at the edges of large features, as does the leaderboard.
LEADERBOARD_SCHEME = IgnoreScheme.LARGE_FEATURE_EDGES_STRICT
DEFAULT_NUM_TERMS = library.LIBRARY_SIM_PARAMS.approximate_num_terms


def binarize(params: problem.Params) -> problem.Params:
    """Return binary params that respect the fixed void frame.

    Symmetry is reported by `is_mirror_symmetric` rather than imposed, because
    published designs store some meta-atoms already rotated by 90 degrees.
    """
    density = params["density"]
    array = jnp.where(jnp.asarray(density.array) > 0.5, 1.0, 0.0)
    if density.fixed_void is not None:
        array = jnp.where(jnp.asarray(density.fixed_void), 0.0, array)
    return {**params, "density": dataclasses.replace(density, array=array)}


def is_mirror_symmetric(params: problem.Params) -> bool:
    """Return whether every meta-atom has a mirror axis along x or y."""
    atoms = np.asarray(params["density"].array) > 0.5
    return all(
        np.array_equal(atom, atom[::-1]) or np.array_equal(atom, atom[:, ::-1])
        for atom in atoms
    )


def length_scale(
    params: problem.Params, ignore_scheme: IgnoreScheme = LEADERBOARD_SCHEME
) -> tuple[int, int]:
    """Return the minimum width and spacing in pixels over all meta-atoms."""
    scales = [
        imageruler.minimum_length_scale(
            np.asarray(atom) > 0.5,
            periodic=(False, False),
            ignore_scheme=ignore_scheme,
        )
        for atom in params["density"].array
    ]
    widths, spacings = zip(*scales, strict=True)
    return int(min(widths)), int(min(spacings))


def broadband_response(
    params: problem.Params, num_terms: int, wavelengths: tuple[float, ...]
) -> tuple[library.LibraryChallenge, Any]:
    """Simulate one wavelength at a time, limiting memory, and join the results."""
    challenge = problem.build_challenge(num_terms, wavelengths)
    simulate = jax.jit(
        lambda p, w: challenge.component.response(p, wavelength=w)[0]
    )
    parts = [simulate(params, jnp.asarray([w])) for w in wavelengths]
    fields = {
        f.name: jnp.concatenate(
            [getattr(p, f.name) for p in parts], axis=0 if f.name == "wavelength" else 1
        )
        for f in dataclasses.fields(parts[0])
    }
    return challenge, type(parts[0])(**fields)


def evaluate(
    params: problem.Params,
    num_terms: int = EVAL_NUM_TERMS,
    wavelengths: tuple[float, ...] = EVAL_WAVELENGTHS,
) -> dict[str, Any]:
    """Return metrics of the binarized design as json-compatible values."""
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Evaluation requires 64-bit precision.")
    params = binarize(params)
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params)
    challenge, response = broadband_response(params, num_terms, wavelengths)
    metrics = challenge.metrics(response, params, {})
    width, spacing = length_scale(params)
    default_challenge, default_response = broadband_response(
        params, DEFAULT_NUM_TERMS, problem.DEFAULT_WAVELENGTHS
    )
    return {
        "eval_metric": float(challenge.eval_metric(response)),
        "eval_metric_challenge_defaults": float(
            default_challenge.eval_metric(default_response)
        ),
        "meets_length_scale": width >= library.MINIMUM_WIDTH
        and spacing >= library.MINIMUM_SPACING,
        **{key: np.asarray(value).tolist() for key, value in metrics.items()},
        "minimum_width_px": width,
        "minimum_spacing_px": spacing,
        "minimum_width_spacing_px_without_edge_tolerance": length_scale(
            params, IgnoreScheme.NONE
        ),
        "mirror_symmetric": is_mirror_symmetric(params),
        "thickness_um": float(params["thickness"].array),
        "optimal_rotation": int(
            library.optimal_rotation(response, challenge.component.spec)
        ),
        "wavelengths_um": list(wavelengths),
        "num_terms": num_terms,
    }


def main() -> None:
    """Evaluate a design file from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--num-terms", type=int, default=EVAL_NUM_TERMS)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with lock.simulation_lock():
        result = evaluate(problem.load_params(args.design), args.num_terms)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
