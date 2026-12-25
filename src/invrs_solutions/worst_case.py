"""Training objectives aligned with the eval metric of ceviche challenges.

The eval metric is set by the worst port and wavelength, whereas the challenge loss is a mean
over wavelengths, and is nearly flat once the specification is met. The objectives here only
provide gradients for training. The loss and eval metric reported with them are those of the
unmodified challenge.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym.challenges.ceviche import challenge as ceviche_challenge
from invrs_gym.loss import transmission_loss

from invrs_solutions import objective

PyTree = Any

LOSS = "loss"
WORST = "worst"
AUTO = "auto"
OBJECTIVES = (LOSS, WORST, AUTO)
DEFAULT_SOFTNESS = 0.03


def make_value_and_grad(
    challenge: ceviche_challenge.CevicheChallenge, name: str, softness: float = DEFAULT_SOFTNESS
) -> objective.ValueAndGrad:
    """Return a function giving the loss and eval metric of a density, and a gradient.

    Args:
        challenge: The challenge.
        name: `loss` gives the gradient of the challenge loss. `worst` gives that of a smooth
            maximum, over ports and wavelengths, of the distances that define the eval metric.
            `auto` uses the loss until the specification is met, and then the worst case. For
            the last two, the gradient is scaled to unit root mean square, so that changing
            from one to the other does not upset Adam.
        softness: Scale of the smooth maximum, in units of the eval metric.
    """
    if name not in OBJECTIVES:
        raise ValueError(f"Unknown objective {name!r}; expected one of {OBJECTIVES}.")
    if not softness > 0:
        raise ValueError(f"`softness` must be positive, got {softness}.")
    if name == LOSS:
        return objective.make_value_and_grad(challenge, lambda params: params)
    wavelengths = np.asarray(challenge.component.ceviche_model.output_wavelengths)
    functions = [
        _single_wavelength(challenge, i, wavelengths, softness) for i in range(len(wavelengths))
    ]

    def value_and_grad(params: PyTree) -> tuple[tuple[jnp.ndarray, jnp.ndarray], PyTree]:
        # One wavelength at a time, so that one factorisation is held at a time.
        results = [jax.block_until_ready(fn(params)) for fn in functions]
        losses, metrics, worst = (
            jnp.asarray([values[i] for values, _, _ in results]) for i in range(3)
        )
        metric = jnp.amin(metrics)
        if name == WORST or metric > 0:
            weights = jax.nn.softmax(worst / softness)
            grads = [worst_grad for _, _, worst_grad in results]
        else:
            weights = jnp.full(len(results), 1 / len(results))
            grads = [loss_grad for _, loss_grad, _ in results]
        grad = jax.tree_util.tree_map(
            lambda *g: sum(w * x for w, x in zip(weights, g, strict=True)), *grads
        )
        return (jnp.mean(losses), metric), _with_unit_scale(grad)

    return value_and_grad


def smooth_worst_distance(
    transmission: jnp.ndarray, lower: jnp.ndarray, upper: jnp.ndarray, softness: float
) -> jnp.ndarray:
    """Return a smooth maximum of the scaled distances whose maximum is `-eval_metric`."""
    distance = transmission_loss.elementwise_signed_psuedodistance_to_window(
        transmission, window_lower_bound=lower, window_upper_bound=upper
    )
    scaled = distance / (upper - lower)
    return softness * jax.nn.logsumexp(scaled / softness)


def _single_wavelength(
    challenge: ceviche_challenge.CevicheChallenge,
    index: int,
    wavelengths: np.ndarray,
    softness: float,
) -> Any:
    shape = (len(wavelengths), 1, len(challenge.component.ceviche_model.ports))
    lower, upper = (
        ceviche_challenge._wavelength_bound(bound, shape)[index : index + 1]
        for bound in (challenge.transmission_lower_bound, challenge.transmission_upper_bound)
    )
    single = dataclasses.replace(
        challenge, transmission_lower_bound=lower, transmission_upper_bound=upper
    )

    def objectives(params: PyTree) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
        response, _ = challenge.component.response(
            params, wavelengths_nm=wavelengths[index : index + 1]
        )
        transmission = jnp.abs(response.s_parameters) ** 2
        worst = smooth_worst_distance(transmission, lower, upper, softness)
        return (single.loss(response), worst), single.eval_metric(response)

    @jax.jit
    def evaluate(params: PyTree) -> tuple[Any, PyTree, PyTree]:
        # Both gradients reuse one factorisation, so the second costs little.
        (loss, worst), pull_back, metric = jax.vjp(objectives, params, has_aux=True)
        one, zero = jnp.ones_like(loss), jnp.zeros_like(loss)
        (loss_grad,) = pull_back((one, zero.astype(worst.dtype)))
        (worst_grad,) = pull_back((zero, jnp.ones_like(worst)))
        return (loss, metric, worst), loss_grad, worst_grad

    return evaluate


def _with_unit_scale(grad: PyTree) -> PyTree:
    leaves = jax.tree_util.tree_leaves(grad)
    total = sum(jnp.sum(leaf**2) for leaf in leaves)
    scale = jnp.sqrt(total / sum(leaf.size for leaf in leaves))
    return jax.tree_util.tree_map(lambda g: g / jnp.where(scale > 0, scale, 1.0), grad)
