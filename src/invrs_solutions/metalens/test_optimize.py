"""Tests of the staged optimisation that need no simulation."""

import dataclasses

import jax.numpy as jnp
import numpy as onp
import pytest

from invrs_solutions.metalens import optimize


@pytest.mark.parametrize("beta", [8.0, 32.0, 64.0])
def test_adam_stage_starts_from_the_same_latents(beta: float) -> None:
    """Inverting the projection overflows for saturated pixels from a beta of about 19.

    Every Adam run of the first sweep became NaN at the start of the stage with beta 32.
    """
    config = optimize.RunConfig(optimizer="density_adam")
    params = optimize.initial_params(config)
    solid = onp.random.default_rng(0).uniform(size=params.array.shape) > 0.5
    saturated = dataclasses.replace(params, array=jnp.asarray(solid, jnp.float64))
    _, previous = optimize.start_stage(config, 4.0, None, saturated)

    optimizer, state = optimize.start_stage(config, beta, previous, saturated)

    assert onp.isfinite(optimizer.params(state).array).all()
    onp.testing.assert_allclose(
        state.latent_params.latents.latent_density.array,
        previous.latent_params.latents.latent_density.array,
        atol=1e-9,
    )
