"""Shared problem definition, evaluation and I/O for the diffractive splitter.

All optimisation scripts use these helpers, so that their results are comparable.
"""

import dataclasses
import pathlib
from collections.abc import Callable
from typing import Any

import imageruler
import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.diffract import splitter_challenge
from jax.scipy.special import logsumexp
from totypes import json_utils, types

# The L-BFGS-B optimizers use host callbacks, which may deadlock with asynchronous
# dispatch when few CPU threads are available. Must be set before the first computation.
jax.config.update("jax_cpu_enable_async_dispatch", False)
# By default, NVIDIA GPUs multiply 32-bit matrices with reduced (TF32) precision, which
# shifts the efficiencies by about 5e-4.
jax.config.update("jax_default_matmul_precision", "highest")

Params = dict[str, Any]
ValueAndGradFn = Callable[[Params], tuple[tuple[jnp.ndarray, jnp.ndarray], Params]]

DENSITY = "density"
THICKNESS_GRATING = "thickness_grating"

# The invrs-io leaderboard evaluates with 1000 terms and 64-bit precision, whereas the
# default challenge configuration (intended for optimisation) uses 800 terms.
DEFAULT_NUM_TERMS = 800
LEADERBOARD_NUM_TERMS = 1000

EFFICIENCY_FLOOR = 1e-6


def make_challenge(
    num_terms: int = DEFAULT_NUM_TERMS,
    symmetries: tuple[str, ...] = (),
    minimum_length: int = 10,
) -> splitter_challenge.DiffractiveSplitterChallenge:
    """Return the gym challenge, simulated with the given number of Fourier terms."""
    sim_params = dataclasses.replace(
        splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
        approximate_num_terms=num_terms,
    )
    return splitter_challenge.diffractive_splitter(
        minimum_width=minimum_length,
        minimum_spacing=minimum_length,
        sim_params=sim_params,
        symmetries=symmetries,
    )


def order_efficiencies(
    response: Any,
    splitting: tuple[int, int] = splitter_challenge.SPLITTING,
) -> jnp.ndarray:
    """Return the target order efficiencies for the polarization scored by the gym."""
    return splitter_challenge.extract_orders_for_splitting(
        response.transmission_efficiency,
        expansion=response.expansion,
        splitting=splitting,
        polarization=splitter_challenge.POLARIZATION,
    )[..., 0]


def log_uniformity_loss(efficiency: jnp.ndarray, exponent: float = 8.0) -> jnp.ndarray:
    """Return a smooth surrogate of `-log(total * (1 - uniformity_error))`.

    Since `1 - uniformity_error = 2 * min / (max + min)`, the eval metric is a function
    of the sum and the extrema only; the extrema are replaced by generalised means.
    """
    # Evaluate in log space, since the powers overflow for orders with no efficiency.
    log_efficiency = jnp.log(efficiency + EFFICIENCY_FLOOR).flatten()
    log_num = jnp.log(log_efficiency.size)
    log_max = (logsumexp(exponent * log_efficiency) - log_num) / exponent
    log_min = -(logsumexp(-exponent * log_efficiency) - log_num) / exponent
    log_total = jnp.log(jnp.sum(efficiency))
    return -(log_total + jnp.log(2.0) + log_min - jnp.logaddexp(log_max, log_min))


def make_value_and_grad(
    challenge: splitter_challenge.DiffractiveSplitterChallenge,
    loss: str = "gym",
    exponent: float = 8.0,
) -> ValueAndGradFn:
    """Return a jitted function giving `((loss, eval_metric), grad)`.

    Args:
        challenge: The challenge to be optimised.
        loss: Either `gym` for the challenge's own loss, or `log` for the surrogate of
            the eval metric.
        exponent: Exponent of the generalised means in the surrogate loss.
    """
    if loss not in ("gym", "log"):
        raise ValueError(f"`loss` must be 'gym' or 'log', but got {loss!r}")

    def loss_fn(params: Params) -> tuple[jnp.ndarray, jnp.ndarray]:
        response, _ = challenge.component.response(params)
        if loss == "gym":
            value = challenge.loss(response)
        else:
            value = log_uniformity_loss(order_efficiencies(response), exponent)
        return value, challenge.eval_metric(response)

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def binarize(params: Params) -> Params:
    """Return `params` with the density thresholded to its bounds."""
    density = params[DENSITY]
    midpoint = (density.lower_bound + density.upper_bound) / 2
    array = jnp.where(
        density.array > midpoint, density.upper_bound, density.lower_bound
    )
    array = jnp.asarray(array, density.array.dtype)
    return {**params, DENSITY: dataclasses.replace(density, array=array)}


def length_scale(params: Params) -> tuple[int, int]:
    """Return the `(width, spacing)` in pixels, measured as on the leaderboard."""
    density: types.Density2DArray = params[DENSITY]
    solid = onp.asarray(density.array) > (density.lower_bound + density.upper_bound) / 2
    width, spacing = imageruler.minimum_length_scale(solid, periodic=density.periodic)
    return int(width), int(spacing)


def evaluate(
    params: Params,
    num_terms: int,
    splitting: tuple[int, int] = splitter_challenge.SPLITTING,
) -> dict[str, Any]:
    """Return metrics of the binarized design, plus its per-order efficiencies."""
    challenge = make_challenge(num_terms)
    binary = binarize(params)
    response, aux = challenge.component.response(binary)
    metrics = challenge.metrics(response, binary, aux)
    width, spacing = length_scale(binary)
    return {
        "eval_metric": float(challenge.eval_metric(response)),
        **{key: float(value) for key, value in metrics.items()},
        "minimum_width_px": width,
        "minimum_spacing_px": spacing,
        "thickness_grating_um": float(params[THICKNESS_GRATING].array),
        "num_terms": num_terms,
        "x64": bool(jax.config.read("jax_enable_x64")),
        "order_efficiencies": onp.asarray(
            order_efficiencies(response, splitting)
        ).tolist(),
    }


def save_params(path: pathlib.Path, params: Params) -> None:
    """Serialise `params` in the json format used by the leaderboard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_utils.json_from_pytree(params))


def load_params(path: pathlib.Path) -> Params:
    """Load `params`, cast to the default floating point precision."""
    params = json_utils.pytree_from_json(path.read_text())
    dtype = jnp.zeros(()).dtype
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), params)
