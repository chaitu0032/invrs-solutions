"""Score a metalens design with the official invrs-gym simulator."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from invrs_gym.challenges.metalens import component as metalens_component

# 64 bit mode matches the evaluation settings of the invrs-gym leaderboard.
jax.config.update("jax_enable_x64", True)
# Keeps GPUs from using reduced-precision TF32 products in any 32 bit computation.
jax.config.update("jax_default_matmul_precision", "highest")


def official_metrics(
    density: onp.ndarray,
    num_terms: int = metalens_challenge.METALENS_SIM_PARAMS.approximate_num_terms,
    num_layers: int = metalens_challenge.METALENS_SIM_PARAMS.num_layers,
) -> dict[str, Any]:
    """Return the official eval metric and metrics of `density`.

    Wavelengths are simulated one by one, which leaves results unchanged and reduces
    peak memory threefold.
    """
    sim_params = dataclasses.replace(
        metalens_challenge.METALENS_SIM_PARAMS,
        approximate_num_terms=num_terms,
        num_layers=num_layers,
    )
    challenge = metalens_challenge.metalens(sim_params=sim_params)
    seed = challenge.component.seed_density
    # Published reference designs may have a different thickness, as the solver allows.
    masks = {} if density.shape == seed.shape else {"fixed_solid": None, "fixed_void": None}
    params = dataclasses.replace(seed, array=jnp.asarray(density, float), **masks)

    parts = [
        challenge.component.response(params, wavelength=wavelength[None])[0]
        for wavelength in sim_params.wavelength
    ]
    response = metalens_component.MetalensResponse(
        wavelength=sim_params.wavelength,
        enhancement_ex=jnp.concatenate([p.enhancement_ex for p in parts]),
        enhancement_ey=jnp.concatenate([p.enhancement_ey for p in parts]),
    )
    metrics = challenge.metrics(response, params, aux={})
    return {
        "eval_metric": float(challenge.eval_metric(response)),
        "loss": float(challenge.loss(response)),
        "enhancement_ex": onp.asarray(response.enhancement_ex).tolist(),
        "enhancement_ey": onp.asarray(response.enhancement_ey).tolist(),
        **{key: float(value) for key, value in metrics.items()},
    }
