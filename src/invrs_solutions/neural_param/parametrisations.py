"""Three maps from trainable variables to a latent image: pixels, coordinate MLP and CNN.

All of them return an unbounded image of the design's shape, which `pipeline` turns into a
density. `make` shifts and scales every map by constants, so that all three start from
fields with the same mean and contrast, whatever their architecture.
"""

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

PyTree = Any
Shape = tuple[int, int]
Periodic = tuple[bool, bool]

PIXEL = "pixel"
MLP = "mlp"
CNN = "cnn"
METHODS = (PIXEL, MLP, CNN)

INITIAL_FIELD_STD = 0.1
"""Contrast of the filtered field at the start, where the field spans -1 to 1."""
SMALL_LATENT = 1e-2
"""The filtered field is linear in latents of this size."""

MLP_FREQUENCIES, MLP_WIDTH, MLP_LAYERS = 128, 128, 3

# The decoder of Hoyer et al. 2019 (arXiv 1909.04240).
CNN_LATENT, CNN_DENSE, CNN_KERNEL = 128, 32, 5
CNN_FILTERS = (128, 64, 32, 16, 1)
CNN_ZOOM = (0.0, 1 / 3, 2 / 3, 1.0, 1.0)
"""Fraction of the total (logarithmic) upsampling that is done after each stage."""
CNN_OFFSET_SCALE = 10.0


@dataclasses.dataclass(frozen=True)
class Parametrisation:
    """Initial variables, and the function that maps variables to a latent image."""

    variables: PyTree
    apply: Callable[[PyTree], jnp.ndarray]

    @property
    def num_variables(self) -> int:
        """Return the number of trainable scalars."""
        return sum(leaf.size for leaf in jax.tree_util.tree_leaves(self.variables))


def make(
    method: str,
    key: jax.Array,
    shape: Shape,
    periodic: Periodic,
    length_px: int,
    linear_filter: Callable[[jnp.ndarray], jnp.ndarray],
) -> Parametrisation:
    """Return a parametrisation whose first field has zero mean and the standard contrast.

    Args:
        method: One of `METHODS`.
        key: Random key for the initial variables.
        shape: Shape of the design, in pixels.
        periodic: Whether each axis is periodic.
        length_px: The minimum feature size, which sets the scales of the networks.
        linear_filter: Maps a small latent image to the field, relative to that of a
            latent of zero.
    """
    if method == PIXEL:
        raw = _pixels(key, shape, linear_filter)
    elif method == MLP:
        raw = _coordinate_mlp(key, shape, periodic, length_px)
    elif method == CNN:
        raw = _decoder(key, shape, periodic, length_px)
    else:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}.")
    start = raw.apply(raw.variables)
    shift = jnp.mean(start)
    field = linear_filter(SMALL_LATENT * (start - shift) / jnp.std(start)) / SMALL_LATENT
    scale = INITIAL_FIELD_STD / (jnp.std(field) * jnp.std(start))
    return Parametrisation(raw.variables, lambda v: scale * (raw.apply(v) - shift))


def _pixels(key: jax.Array, shape: Shape, linear_filter: Callable) -> Parametrisation:
    """Return free pixels, which start as noise that varies on the filter's length."""
    noise = linear_filter(SMALL_LATENT * jax.random.normal(key, shape)) / SMALL_LATENT
    noise = noise - jnp.mean(noise)
    # With unit variance, a learning rate has the same meaning for every challenge.
    return Parametrisation(noise / jnp.std(noise), lambda v: v)


# ---------------------------------------------------------------------------------------
# Coordinate network with Fourier features.
# ---------------------------------------------------------------------------------------


def frequencies(key: jax.Array, shape: Shape, periodic: Periodic, length_px: int) -> np.ndarray:
    """Return frequencies in cycles per pixel, with shape `(n, 2)`.

    They fill a disc whose radius corresponds to alternating solid and void features of
    the minimum size. Along periodic axes they are whole numbers of cycles per period, so
    that the network's output is exactly periodic.
    """
    limit = 1 / (2 * length_px)
    if all(periodic):
        counts = [math.floor(n * limit) for n in shape]
        grid = np.mgrid[-counts[0] : counts[0] + 1, -counts[1] : counts[1] + 1]
        cycles = grid.reshape(2, -1).T
        # Opposite frequencies have the same sines and cosines, and zero has none.
        half = (cycles[:, 0] > 0) | ((cycles[:, 0] == 0) & (cycles[:, 1] > 0))
        lattice = cycles[half] / np.asarray(shape)
        lattice = lattice[np.hypot(*lattice.T) <= limit]
        order = np.asarray(jax.random.permutation(key, len(lattice)))
        return lattice[order[:MLP_FREQUENCIES]]
    if any(periodic):
        raise ValueError("Designs that are periodic along one axis only are not supported.")
    uniform = np.asarray(jax.random.uniform(key, (MLP_FREQUENCIES, 2)))
    radius, angle = limit * np.sqrt(uniform[:, 0]), 2 * np.pi * uniform[:, 1]
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def _coordinate_mlp(
    key: jax.Array, shape: Shape, periodic: Periodic, length_px: int
) -> Parametrisation:
    """Return an MLP that maps the Fourier features of a position to the latent there."""
    keys = jax.random.split(key, MLP_LAYERS + 2)
    positions = np.stack(np.mgrid[: shape[0], : shape[1]], axis=-1).reshape(-1, 2) + 0.5
    phases = 2 * np.pi * positions @ frequencies(keys[0], shape, periodic, length_px).T
    features = jnp.asarray(np.sqrt(2) * np.concatenate([np.sin(phases), np.cos(phases)], axis=1))
    features = features.astype(jnp.zeros(()).dtype)
    widths = [features.shape[1]] + [MLP_WIDTH] * MLP_LAYERS + [1]
    init = jax.nn.initializers.lecun_normal()
    layers = [
        {"weights": init(k, (m, n)), "bias": jnp.zeros((n,))}
        for k, m, n in zip(keys[1:], widths[:-1], widths[1:], strict=True)
    ]

    def apply(variables: PyTree) -> jnp.ndarray:
        x = features
        for layer in variables[:-1]:
            x = jax.nn.gelu(x @ layer["weights"] + layer["bias"])
        return (x @ variables[-1]["weights"] + variables[-1]["bias"]).reshape(shape)

    return Parametrisation(layers, apply)


# ---------------------------------------------------------------------------------------
# Convolutional decoder from a learned latent vector.
# ---------------------------------------------------------------------------------------


def interpolation_matrix(num_out: int, num_in: int, periodic: bool) -> np.ndarray:
    """Return the matrix that resamples `num_in` cells linearly to `num_out` cells."""
    position = (np.arange(num_out) + 0.5) * num_in / num_out - 0.5
    low = np.floor(position).astype(int)
    weight = position - low
    matrix = np.zeros((num_out, num_in))
    for index, share in ((low, 1 - weight), (low + 1, weight)):
        column = index % num_in if periodic else np.clip(index, 0, num_in - 1)
        np.add.at(matrix, (np.arange(num_out), column), share)
    return matrix


def _decoder(key: jax.Array, shape: Shape, periodic: Periodic, length_px: int) -> Parametrisation:
    """Return the decoder; its coarsest cells are about as large as the minimum feature."""
    sizes = [tuple(math.ceil(n / length_px ** (1 - zoom)) for n in shape) for zoom in CNN_ZOOM]
    base = sizes[0]
    keys = jax.random.split(key, 2 + len(CNN_FILTERS))
    num_dense = base[0] * base[1] * CNN_DENSE
    channels = (CNN_DENSE, *CNN_FILTERS)
    kernel_init = jax.nn.initializers.lecun_normal()
    dense_init = jax.nn.initializers.orthogonal(math.sqrt(max(num_dense / CNN_LATENT, 1.0)))
    variables = {
        "latent": jax.random.normal(keys[0], (CNN_LATENT,)),
        "dense": dense_init(keys[1], (CNN_LATENT, num_dense)),
        "dense_bias": jnp.zeros((num_dense,)),
        "kernels": [
            kernel_init(k, (CNN_KERNEL, CNN_KERNEL, *channels[i : i + 2]))
            for i, k in enumerate(keys[2:])
        ],
        "offsets": [jnp.zeros((*s, n)) for s, n in zip(sizes, CNN_FILTERS, strict=True)],
    }
    resamplers = [
        [jnp.asarray(interpolation_matrix(new[axis], old[axis], periodic[axis])) for axis in (0, 1)]
        for old, new in zip([base, *sizes[:-1]], sizes, strict=True)
    ]

    def apply(v: PyTree) -> jnp.ndarray:
        x = (v["latent"] @ v["dense"] + CNN_OFFSET_SCALE * v["dense_bias"]).reshape(*base, -1)
        for (rows, columns), kernel, offset in zip(
            resamplers, v["kernels"], v["offsets"], strict=True
        ):
            x = jnp.einsum("ai,bj,ijc->abc", rows, columns, jnp.tanh(x))
            x = (x - jnp.mean(x)) / jnp.sqrt(jnp.var(x) + 1e-6)
            x = _convolve(x, kernel, periodic) + CNN_OFFSET_SCALE * offset
        return x[..., 0]

    return Parametrisation(variables, apply)


def _convolve(x: jnp.ndarray, kernel: jnp.ndarray, periodic: Periodic) -> jnp.ndarray:
    margin = CNN_KERNEL // 2
    for axis in (0, 1):
        pads = [(margin, margin) if a == axis else (0, 0) for a in range(3)]
        x = jnp.pad(x, pads, mode="wrap" if periodic[axis] else "edge")
    layout = ("NHWC", "HWIO", "NHWC")
    return jax.lax.conv_general_dilated(
        x[jnp.newaxis], kernel, (1, 1), "VALID", dimension_numbers=layout
    )[0]
