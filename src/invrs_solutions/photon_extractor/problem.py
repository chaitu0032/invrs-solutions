"""Builds the challenge at full or reduced fidelity and evaluates designs."""

import dataclasses
import pathlib
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym import challenges
from invrs_gym.challenges.extractor import challenge as extractor
from totypes import json_utils, types

MIN_FEATURE_UM = 0.05
DEFAULT_GRID_UM = extractor.EXTRACTOR_SPEC.grid_spacing


def make_challenge(
    num_terms: int = 1200, grid_um: float = DEFAULT_GRID_UM
) -> extractor.PhotonExtractorChallenge:
    """Return the challenge; feature limits stay at 50 nm whatever the grid."""
    pixels = round(MIN_FEATURE_UM / grid_um)
    return challenges.photon_extractor(
        minimum_width=pixels,
        minimum_spacing=pixels,
        spec=dataclasses.replace(extractor.EXTRACTOR_SPEC, grid_spacing=grid_um),
        sim_params=dataclasses.replace(
            extractor.EXTRACTOR_SIM_PARAMS, approximate_num_terms=num_terms
        ),
    )


def value_and_grad_fn(challenge: extractor.PhotonExtractorChallenge) -> Callable:
    """Return a jitted function giving `((loss, eval_metric), grad)`."""

    def loss_fn(params: types.Density2DArray) -> tuple[jax.Array, jax.Array]:
        response, _ = challenge.component.response(params)
        return challenge.loss(response), challenge.eval_metric(response)

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def binarize(params: types.Density2DArray) -> types.Density2DArray:
    """Threshold a density at one half."""
    return dataclasses.replace(params, array=jnp.where(params.array > 0.5, 1.0, 0.0))


def load_array(path: pathlib.Path) -> np.ndarray:
    """Read a design array from a run's `.npz` or a published totypes `.json`."""
    if path.suffix == ".npz":
        with np.load(path) as data:
            return data["binary"].astype(np.float32)
    return np.asarray(json_utils.pytree_from_json(path.read_text()).array)


def place(
    array: np.ndarray, challenge: extractor.PhotonExtractorChallenge
) -> types.Density2DArray:
    """Put a design on `challenge`'s grid by pixel repetition or averaging."""
    target = challenge.component.seed_density
    old, new = array.shape[0], target.array.shape[0]
    if new % old == 0:
        array = np.kron(array, np.ones((new // old, new // old)))
    elif old % new == 0:
        k = old // new
        array = array.reshape(new, k, new, k).mean(axis=(1, 3))
    else:
        raise ValueError(f"Grids {old} and {new} are not integer multiples.")
    # fmmax fails in 64-bit mode if the design is still 32-bit.
    dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    return dataclasses.replace(target, array=jnp.asarray(array, dtype))


def length_scale_nm(params: types.Density2DArray, grid_um: float) -> dict[str, float]:
    """Measure minimum solid width and spacing with imageruler, as the leaderboard does."""
    import imageruler

    width, spacing = imageruler.minimum_length_scale(
        np.asarray(params.array) > 0.5, periodic=params.periodic
    )
    scale = 1000 * grid_um
    return {"width": float(width * scale), "spacing": float(spacing * scale)}


def evaluate(
    params: types.Density2DArray, challenge: extractor.PhotonExtractorChallenge
) -> dict[str, Any]:
    """Return the eval metric and the challenge's other metrics as plain data."""
    response, aux = jax.jit(challenge.component.response)(params)
    metrics = challenge.metrics(response, params, aux)
    return {
        "num_terms": challenge.component.expansion.num_terms,
        "grid_um": challenge.component.spec.grid_spacing,
        "eval_metric": float(challenge.eval_metric(response)),
        "loss": float(challenge.loss(response)),
        **{k: np.asarray(v).tolist() for k, v in metrics.items()},
        "collected_power": np.asarray(response.collected_power).tolist(),
        "bare_collected_power": np.asarray(
            response.bare_substrate_collected_power
        ).tolist(),
    }
