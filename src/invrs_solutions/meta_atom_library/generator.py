"""Small convolutional generator that maps a noise vector to a latent library.

Follows the decoder of Hoyer, Sohl-Dickstein & Greydanus (2019), "Neural
reparameterization improves structural optimization": a dense layer produces a coarse
feature map, which alternates between tanh, upsampling, normalization and convolution
up to full resolution. Hidden layers have one trainable offset per pixel.

All kernels are stored with unit variance and scaled in the forward pass. Adam moves
every weight by about the learning rate, so with conventionally scaled weights a single
step would change the output by several logits and saturate the density.
"""

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp

from invrs_solutions.meta_atom_library import continuation, problem

Weights = dict[str, Any]

NOISE_DIM = 128
DENSE_CHANNELS = 32
HIDDEN_CHANNELS = (128, 64, 32, 32)
# One factor per convolution, including the last, which outputs one channel per atom.
UPSAMPLING = (1, 2, 2, 2, 1)
KERNEL_SIZE = 5
NORM_EPSILON = 1e-6
# Initial spatial standard deviation of the logits, about 0.07 in latent density.
INITIAL_CONTRAST = 0.3
# Separates the noise vector of a seed from the other random numbers of that seed.
NOISE_STREAM = 10**9


def template_params(challenge: Any) -> problem.Params:
    """Return params that supply the bounds and constraints of generated libraries."""
    component = challenge.component
    return {
        "thickness": component.spec.thickness_metasurface,
        "density": component.seed_density,
    }


def initial_fill_logits(challenge: Any, key: jax.Array, beta: float) -> jax.Array:
    """Return per-atom logits matching the challenge's own density initializer.

    The initializer ramps the mean density from 0.15 to 0.85 over the atoms. Undoing the
    projection at the initial `beta` gives latents of about 0.3 to 0.7 for beta = 2.
    """
    params = challenge.component.init(key)
    density = continuation.latents_from_params(params, beta)["density"]
    span = density.upper_bound - density.lower_bound
    fill = (jnp.mean(density.array, axis=(-2, -1)) - density.lower_bound) / span
    return jax.scipy.special.logit(fill)


def init_weights(key: jax.Array, fill_logits: jax.Array, grid_size: int) -> Weights:
    """Return random generator weights for square atoms of `grid_size` pixels."""
    total_upsampling = math.prod(UPSAMPLING)
    if grid_size % total_upsampling:
        raise ValueError(f"Grid {grid_size} is not a multiple of {total_upsampling}.")
    coarse_size = grid_size // total_upsampling
    channels = (DENSE_CHANNELS, *HIDDEN_CHANNELS, fill_logits.size)
    dense_key, *kernel_keys = jax.random.split(key, len(UPSAMPLING) + 1)
    kernels = tuple(
        jax.random.normal(k, (KERNEL_SIZE, KERNEL_SIZE, num_in, num_out))
        for k, num_in, num_out in zip(
            kernel_keys, channels[:-1], channels[1:], strict=True
        )
    )
    sizes = tuple(
        coarse_size * math.prod(UPSAMPLING[: i + 1])
        for i in range(len(HIDDEN_CHANNELS))
    )
    return {
        "dense": jax.random.normal(
            dense_key, (NOISE_DIM, coarse_size**2 * DENSE_CHANNELS)
        ),
        "kernels": kernels,
        "offsets": tuple(
            jnp.zeros((size, size, num))
            for size, num in zip(sizes, HIDDEN_CHANNELS, strict=True)
        ),
        "fill": fill_logits,
        "thickness_slope": jnp.zeros((NOISE_DIM,)),
        "thickness_bias": jnp.zeros(()),
    }


def weights_for_seed(challenge: Any, seed: int, beta: float) -> Weights:
    """Return the initial weights of the generator identified by `seed`."""
    init_key, weights_key = jax.random.split(jax.random.PRNGKey(seed))
    fill_logits = initial_fill_logits(challenge, init_key, beta)
    grid_size = challenge.component.seed_density.shape[-1]
    return init_weights(weights_key, fill_logits, grid_size)


def noise_for_seed(seed: int) -> jax.Array:
    """Return the fixed noise vector identified by `seed`."""
    key = jax.random.fold_in(jax.random.PRNGKey(seed), NOISE_STREAM)
    return jax.random.normal(key, (NOISE_DIM,))


def upsample(x: jax.Array, factor: int) -> jax.Array:
    """Return the feature map (height, width, channel) enlarged bilinearly."""
    height, width, channels = x.shape
    shape = (height * factor, width * factor, channels)
    return jax.image.resize(x, shape, method="bilinear")


def normalize(x: jax.Array) -> jax.Array:
    """Return `x` with zero mean and unit variance over all of its axes."""
    return (x - jnp.mean(x)) / jnp.sqrt(jnp.var(x) + NORM_EPSILON)


def convolve(x: jax.Array, kernel: jax.Array) -> jax.Array:
    """Convolve a feature map with `kernel`, scaled to preserve the variance."""
    fan_in = math.prod(kernel.shape[:-1])
    convolved = jax.lax.conv_general_dilated(
        x[jnp.newaxis],
        kernel / math.sqrt(fan_in),
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return convolved[0]


def density_logits(weights: Weights, noise: jax.Array) -> jax.Array:
    """Return logits of the latent density, with shape (atom, height, width)."""
    flat = noise @ weights["dense"] / math.sqrt(NOISE_DIM)
    coarse_size = math.isqrt(flat.size // DENSE_CHANNELS)
    x = flat.reshape(coarse_size, coarse_size, DENSE_CHANNELS)
    # The output layer has only a bias per atom: a bias per pixel would amount to
    # optimizing the pixels directly.
    offsets = (*weights["offsets"], 0.0)
    for factor, kernel, offset in zip(
        UPSAMPLING, weights["kernels"], offsets, strict=True
    ):
        x = convolve(normalize(upsample(jnp.tanh(x), factor)), kernel) + offset
    return jnp.moveaxis(weights["fill"] + INITIAL_CONTRAST * x, -1, 0)


def bounded(leaf: Any, logits: jax.Array) -> Any:
    """Return `leaf` with its array set within its bounds by a sigmoid."""
    span = leaf.upper_bound - leaf.lower_bound
    array = leaf.lower_bound + span * jax.nn.sigmoid(logits)
    return dataclasses.replace(leaf, array=array)


def generate(
    weights: Weights, noise: jax.Array, template: problem.Params
) -> problem.Params:
    """Return the latent density and bounded thickness for one noise vector."""
    # A mean rather than a sum keeps the thickness changing slowly under Adam.
    thickness = weights["thickness_bias"] + jnp.mean(weights["thickness_slope"] * noise)
    return {
        "thickness": bounded(template["thickness"], thickness),
        "density": bounded(template["density"], density_logits(weights, noise)),
    }
