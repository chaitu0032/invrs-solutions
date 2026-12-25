"""Utilities acting on challenge parameters: binarising, measuring, saving, resizing."""

import dataclasses
from pathlib import Path
from typing import Any, Callable

import imageruler
import jax
import jax.numpy as jnp
import numpy as np
from totypes import types

PyTree = Any


def is_custom_type(leaf: Any) -> bool:
    return isinstance(leaf, (types.Density2DArray, types.BoundedArray))


def is_density(leaf: Any) -> bool:
    return isinstance(leaf, types.Density2DArray)


def map_densities(fn: Callable[[Any], Any], params: PyTree) -> PyTree:
    """Apply `fn` to each density in `params`, leaving other leaves unchanged."""
    return jax.tree_util.tree_map(
        lambda leaf: fn(leaf) if is_density(leaf) else leaf, params, is_leaf=is_custom_type
    )


def densities(params: PyTree) -> list[types.Density2DArray]:
    leaves = jax.tree_util.tree_leaves(params, is_leaf=is_custom_type)
    return [leaf for leaf in leaves if is_density(leaf)]


def with_array(density: types.Density2DArray, array: Any) -> types.Density2DArray:
    return dataclasses.replace(density, array=jnp.asarray(array, density.array.dtype))


def solid_mask(density: types.Density2DArray) -> np.ndarray:
    """Return the thresholded density, with symmetries and fixed pixels imposed."""
    array = np.asarray(types.symmetrize_density(density).array)
    solid = array > (density.lower_bound + density.upper_bound) / 2
    if density.fixed_solid is not None:
        solid = solid | np.asarray(density.fixed_solid)
    if density.fixed_void is not None:
        solid = solid & ~np.asarray(density.fixed_void)
    return solid


def binarize(params: PyTree) -> PyTree:
    """Return `params` with every density fully solid or void."""
    return map_densities(
        lambda d: with_array(d, np.where(solid_mask(d), d.upper_bound, d.lower_bound)), params
    )


def length_scale(params: PyTree) -> tuple[int, int]:
    """Return minimum width and spacing in pixels, as the invrs leaderboard does."""
    scales = [
        imageruler.minimum_length_scale(layer, periodic=density.periodic)
        for density in densities(params)
        for layer in _layers(solid_mask(density))
    ]
    if not scales:
        raise ValueError("`params` contains no density arrays.")
    widths, spacings = zip(*scales, strict=True)
    return int(min(widths)), int(min(spacings))


def resize_like(density: types.Density2DArray, array: np.ndarray) -> types.Density2DArray:
    """Return `density` holding `array`, linearly resampled if the grids differ."""
    if array.shape != density.shape:
        array = np.asarray(jax.image.resize(jnp.asarray(array), density.shape, "linear"))
    return with_array(density, np.clip(array, density.lower_bound, density.upper_bound))


def save(path: Path, params: PyTree) -> None:
    """Save the parameter arrays to a compressed npz file, in tree order."""
    leaves = jax.tree_util.tree_leaves(params, is_leaf=is_custom_type)
    arrays = [np.asarray(leaf.array if is_custom_type(leaf) else leaf) for leaf in leaves]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"leaf_{i}": a.astype(np.float32) for i, a in enumerate(arrays)})


def load(path: Path, like: PyTree) -> PyTree:
    """Load parameters saved by `save`, resampling densities to the grid of `like`."""
    leaves, treedef = jax.tree_util.tree_flatten(like, is_leaf=is_custom_type)
    with np.load(path) as data:
        if len(data.files) != len(leaves):
            raise ValueError(f"{path} has {len(data.files)} arrays, expected {len(leaves)}.")
        arrays = [data[f"leaf_{i}"] for i in range(len(leaves))]
    return jax.tree_util.tree_unflatten(
        treedef, [_replace(leaf, a) for leaf, a in zip(leaves, arrays, strict=True)]
    )


def resize_params(params: PyTree, like: PyTree) -> PyTree:
    """Return `like` holding the values of `params`, resampled to the grid of `like`."""
    values = jax.tree_util.tree_leaves(params, is_leaf=is_custom_type)
    leaves, treedef = jax.tree_util.tree_flatten(like, is_leaf=is_custom_type)
    arrays = [np.asarray(v.array if is_custom_type(v) else v) for v in values]
    return jax.tree_util.tree_unflatten(
        treedef, [_replace(leaf, a) for leaf, a in zip(leaves, arrays, strict=True)]
    )


def _replace(leaf: Any, array: np.ndarray) -> Any:
    if is_density(leaf):
        return resize_like(leaf, array)
    if is_custom_type(leaf):
        return dataclasses.replace(leaf, array=jnp.asarray(array, jnp.asarray(leaf.array).dtype))
    return jnp.asarray(array, jnp.asarray(leaf).dtype)


def _layers(mask: np.ndarray) -> np.ndarray:
    return mask.reshape((-1,) + mask.shape[-2:])
