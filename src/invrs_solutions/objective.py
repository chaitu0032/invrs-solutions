"""Value-and-gradient functions for the challenge loss."""

import dataclasses
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym.challenges.ceviche import challenge as ceviche_challenge

PyTree = Any
# Maps variables to `((loss, eval_metric), gradient)`.
ValueAndGrad = Callable[[PyTree], tuple[tuple[jnp.ndarray, jnp.ndarray], PyTree]]


def make_value_and_grad(challenge: Any, to_params: Callable[[PyTree], PyTree]) -> ValueAndGrad:
    """Return a function giving the loss, eval metric and gradient for a challenge."""
    if isinstance(challenge, ceviche_challenge.CevicheChallenge):
        return _wavelength_by_wavelength(challenge, to_params)

    def loss_fn(variables: PyTree) -> tuple[jnp.ndarray, jnp.ndarray]:
        response, _ = challenge.component.response(to_params(variables))
        return challenge.loss(response), challenge.eval_metric(response)

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def _wavelength_by_wavelength(
    challenge: ceviche_challenge.CevicheChallenge, to_params: Callable[[PyTree], PyTree]
) -> ValueAndGrad:
    """Differentiate each wavelength in turn, so one factorisation is needed at a time.

    The ceviche loss is the mean of per-wavelength losses and the eval metric is the
    minimum over wavelengths, so the result equals that of the joint calculation.
    """
    wavelengths = np.asarray(challenge.component.ceviche_model.output_wavelengths)
    grad_fns = [_single_wavelength(challenge, i, wavelengths) for i in range(len(wavelengths))]

    @jax.jit
    def pull_back(variables: PyTree, params_grad: PyTree) -> PyTree:
        return jax.vjp(to_params, variables)[1](params_grad)[0]

    to_params_jit = jax.jit(to_params)

    def value_and_grad(variables: PyTree) -> tuple[tuple[jnp.ndarray, jnp.ndarray], PyTree]:
        params = to_params_jit(variables)
        # Block on each result, as asynchronous solves would hold several factorisations.
        results = [jax.block_until_ready(fn(params)) for fn in grad_fns]
        loss = jnp.mean(jnp.asarray([value for (value, _), _ in results]))
        eval_metric = jnp.amin(jnp.asarray([metric for (_, metric), _ in results]))
        grads = [grad for _, grad in results]
        mean_grad = jax.tree_util.tree_map(lambda *g: sum(g) / len(g), *grads)
        return (loss, eval_metric), pull_back(variables, mean_grad)

    return value_and_grad


def _single_wavelength(
    challenge: ceviche_challenge.CevicheChallenge, index: int, wavelengths: np.ndarray
) -> ValueAndGrad:
    shape = (len(wavelengths), 1, len(challenge.component.ceviche_model.ports))
    lower, upper = (
        ceviche_challenge._wavelength_bound(bound, shape)[index : index + 1]
        for bound in (challenge.transmission_lower_bound, challenge.transmission_upper_bound)
    )
    single = dataclasses.replace(
        challenge, transmission_lower_bound=lower, transmission_upper_bound=upper
    )

    def loss_fn(params: PyTree) -> tuple[jnp.ndarray, jnp.ndarray]:
        response, _ = challenge.component.response(
            params, wavelengths_nm=wavelengths[index : index + 1]
        )
        return single.loss(response), single.eval_metric(response)

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
