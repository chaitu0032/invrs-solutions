"""Thin-element (scalar) model of the splitter, used to screen initial designs.

The patterned layer is treated as a phase mask, so that the diffraction efficiencies
follow from a single FFT. This ignores near-field effects, and is not used for scoring.
"""

import jax
import jax.numpy as jnp
from invrs_gym.challenges.diffract import splitter_challenge

from invrs_solutions.diffractive_splitter import core

REFRACTIVE_INDEX = 1.46
WAVELENGTH_UM = splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS.wavelength
# Normal-incidence transmission of the silica-air interface.
FRESNEL_TRANSMISSION = 1 - ((REFRACTIVE_INDEX - 1) / (REFRACTIVE_INDEX + 1)) ** 2


def order_efficiencies(params: core.Params) -> jnp.ndarray:
    """Return the `(7, 7)` thin-element efficiencies of the target orders."""
    height = params[core.THICKNESS_GRATING].array
    phase = 2 * jnp.pi / WAVELENGTH_UM * (REFRACTIVE_INDEX - 1) * height
    density = params[core.DENSITY].array
    # The gym interpolates the refractive index linearly, and so the phase as well.
    field = jnp.exp(1j * phase * density)
    amplitudes = jnp.fft.fft2(field, norm="forward")
    num_x, num_y = splitter_challenge.SPLITTING
    idx_x = jnp.arange(num_x) - num_x // 2
    idx_y = jnp.arange(num_y) - num_y // 2
    return FRESNEL_TRANSMISSION * jnp.abs(amplitudes[idx_x][:, idx_y]) ** 2


def eval_metric(efficiency: jnp.ndarray) -> jnp.ndarray:
    """Return the challenge's eval metric for the given order efficiencies."""
    high, low = jnp.amax(efficiency), jnp.amin(efficiency)
    return jnp.sum(efficiency) * 2 * low / (high + low)


def make_value_and_grad(exponent: float = 8.0) -> core.ValueAndGradFn:
    """Return the thin-element counterpart of `core.make_value_and_grad`."""

    def loss_fn(params: core.Params) -> tuple[jnp.ndarray, jnp.ndarray]:
        efficiency = order_efficiencies(params)
        loss = core.log_uniformity_loss(efficiency, exponent)
        return loss, eval_metric(efficiency)

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
