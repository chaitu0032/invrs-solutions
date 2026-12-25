"""Differentiable minimum width and spacing penalty for near-binary densities.

Geometric constraints in the style of Zhou et al., "Minimum length scale in topology
optimization by geometric constraints" (2015), as used for the photonics-opt-testbed
metalenses. The density is filtered with a cone; at the centre of a feature the filtered
value is flat, and it reaches a known threshold only if the feature is wide enough.
"""

import jax
import jax.numpy as jnp
import numpy as onp


def cone_kernel(radius: float) -> onp.ndarray:
    """Return a normalised conic filter kernel."""
    half = int(onp.ceil(radius))
    x, y = onp.mgrid[-half : half + 1, -half : half + 1]
    kernel = onp.maximum(1 - onp.hypot(x, y) / radius, 0)
    return kernel / kernel.sum()


def strip_threshold(radius: float, width: int) -> float:
    """Return the filtered value at the centre of a long strip `width` pixels wide."""
    profile = cone_kernel(radius).sum(axis=0)
    size = 4 * int(onp.ceil(radius)) + 2 * width + 1
    strip = onp.zeros(size)
    strip[size // 2 - width // 2 : size // 2 - width // 2 + width] = 1
    return float(onp.convolve(strip, profile, mode="same").max())


def length_scale_penalty(density: jnp.ndarray, min_px: int) -> jnp.ndarray:
    """Return a penalty that vanishes when all features are about `min_px` wide.

    Args:
        density: Array in `[0, 1]`, ambient side first in the last axis.
        min_px: Minimum width of both solid and void features, in pixels.

    Returns:
        The scalar penalty: a sum over pixels, roughly the count of violating pixels.
    """
    radius = float(min_px)
    kernel = jnp.asarray(cone_kernel(radius), density.dtype)
    pad = kernel.shape[0] // 2 + 1
    threshold = strip_threshold(radius, min_px)
    padded = jnp.pad(density, pad, mode="edge")
    filtered = jax.scipy.signal.convolve(padded, kernel, mode="same", method="direct")
    grad_x, grad_z = jnp.gradient(filtered)
    # Close to one only where the filtered field is flat, i.e. at feature centres.
    flat = jnp.exp(-(radius**3) * (grad_x**2 + grad_z**2))

    def one_phase(rho: jnp.ndarray, rho_filtered: jnp.ndarray) -> jnp.ndarray:
        deficit = jnp.maximum(threshold - rho_filtered, 0) / threshold
        inside = (slice(pad, -pad), slice(pad, -pad))
        return jnp.sum((rho * flat * deficit**2)[inside])

    return one_phase(padded, filtered) + one_phase(1 - padded, 1 - filtered)
