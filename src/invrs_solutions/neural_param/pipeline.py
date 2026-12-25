"""The part of the design pipeline that all parametrisations share.

latent image -> tanh -> symmetry -> fixed pixels -> Gaussian filter and tanh projection
(both from invrs-opt) -> fixed pixels
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from invrs_opt.parameterization import transforms
from totypes import types

FIELD_BETA = 1.0
"""Weak projection that shows the sign and size of the filtered field."""


def make_projection(template: Any) -> Callable[[jnp.ndarray, Any], jnp.ndarray]:
    """Return the map `(latent, beta) -> density array` for designs like `template`.

    The latent is bounded before the filter. Otherwise a network, whose output is easily
    made large, could evade both the filter and `beta`.
    """

    def project(latent: jnp.ndarray, beta: Any) -> jnp.ndarray:
        bounded = transforms.rescale_array_for_density(jnp.tanh(latent), template)
        density = types.symmetrize_density(dataclasses.replace(template, array=bounded))
        density = transforms.apply_fixed_pixels(density)
        density = transforms.density_gaussian_filter_and_tanh(density, beta)
        return transforms.apply_fixed_pixels(density).array

    return project


def make_linear_filter(template: Any) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Return the response of the filtered field to a small latent image."""

    def filtered(latent: jnp.ndarray) -> jnp.ndarray:
        bounded = transforms.rescale_array_for_density(jnp.tanh(latent), template)
        density = types.symmetrize_density(dataclasses.replace(template, array=bounded))
        projected = transforms.density_gaussian_filter_and_tanh(density, FIELD_BETA)
        return transforms.normalized_array_from_density(projected)

    return filtered


def beta_at(progress: float, start: float, end: float) -> float:
    """Return the projection strength, which grows geometrically with `progress`."""
    return start * (end / start) ** min(max(progress, 0.0), 1.0)
