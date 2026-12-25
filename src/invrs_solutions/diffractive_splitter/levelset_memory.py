"""Low-memory evaluation of the Gaussian levelset function of invrs-opt.

invrs-opt evaluates every Gaussian basis function at every pixel. The gradient needs all
of these values, which is about 6 GB for this challenge (360 x 360 pixels after twofold
smoothing, 3 x 3 x 36 x 36 basis functions, 32-bit), and a step evaluates two gradients.
Since each Gaussian is a product of one factor per axis, the sum is also the product of
three small matrices, which is mathematically identical.
"""

import jax.numpy as jnp
import numpy as onp
from invrs_opt.parameterization import gaussian_levelset
from totypes import symmetry

original_phi_from_params = gaussian_levelset._phi_from_params


def _axis_kernel(
    size: int,
    num_control: int,
    periodic: bool,
    sigma: jnp.ndarray,
    smoothing_factor: int,
    pad_pixels: int,
) -> jnp.ndarray:
    """Return the Gaussian factors of one axis, with shape `(pixels, num_control)`."""
    index = onp.arange(
        -smoothing_factor * pad_pixels, smoothing_factor * (size + pad_pixels)
    )
    pixels = (0.5 + index) / smoothing_factor
    # As in invrs-opt, the outer control points of an axis that is not periodic lie
    # outside of the density, and those of a periodic axis are replicated three times.
    offset = 0.5 if periodic else -0.5
    control = (offset + onp.arange(num_control)) * (
        size / (num_control - (0 if periodic else 2))
    )
    shifts = (-size, 0, size) if periodic else (0,)
    distances = onp.stack([pixels[:, onp.newaxis] - control - s for s in shifts])
    return jnp.sum(jnp.exp(-(distances**2) / sigma**2), axis=0)


def phi_from_params(
    params: gaussian_levelset.GaussianLevelsetParams, pad_pixels: int
) -> jnp.ndarray:
    """Return the same levelset function as the function of invrs-opt it replaces."""
    metadata = params.metadata
    density = metadata.density_metadata
    amplitude = params.latents.amplitude
    length_scale = 0.5 * (density.minimum_width + density.minimum_spacing)
    fwhm = length_scale * metadata.length_scale_fwhm_factor
    # Use `jnp`, since the factor is traced when an optimizer update is jit-compiled.
    sigma = jnp.asarray(fwhm / (2 * onp.sqrt(2 * onp.log(2))))
    kernel_i, kernel_j = (
        jnp.asarray(
            _axis_kernel(
                size=metadata.density_shape[axis],
                num_control=amplitude.shape[axis],
                periodic=density.periodic[axis],
                sigma=sigma,
                smoothing_factor=metadata.smoothing_factor,
                pad_pixels=pad_pixels,
            ),
            amplitude.dtype,
        )
        for axis in (-2, -1)
    )
    phi = kernel_i @ amplitude @ kernel_j.T
    return jnp.asarray(symmetry.symmetrize(phi, tuple(density.symmetries)))


def apply() -> None:
    """Make invrs-opt use the low-memory function; has no effect if repeated."""
    gaussian_levelset._phi_from_params = phi_from_params
