"""Tests for the differentiable length-scale penalty."""

import jax.numpy as jnp
import numpy as onp

from invrs_solutions.metalens import length_scale


def _pillar(width: int) -> jnp.ndarray:
    density = onp.zeros((60, 50))
    density[:, 40:] = 1
    density[20 : 20 + width, 20:] = 1
    return jnp.asarray(density)


def test_penalty_falls_with_width_and_is_symmetric_in_phase() -> None:
    """Thin pillars cost more than wide ones, and as much as equally thin gaps."""
    values = [float(length_scale.length_scale_penalty(_pillar(w), 5)) for w in (2, 3, 4, 6)]
    assert values == sorted(values, reverse=True)
    assert values[0] > 5 and values[-1] < 1
    gap = float(length_scale.length_scale_penalty(1 - _pillar(2), 5))
    onp.testing.assert_allclose(gap, values[0], rtol=1e-6)
