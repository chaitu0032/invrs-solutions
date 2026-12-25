"""Named starting designs that respect the challenge's fixed pixels and symmetry.

Structured designs are softened (values between `SOFT_LOW` and `SOFT_HIGH`) so that
gradients are not suppressed by a saturated projection at the start of a run.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from totypes import types

SOFT_LOW = 0.3
SOFT_HIGH = 0.7
PILLAR_RADIUS_UM = 0.15
# Second-order grating period, wavelength / effective index: 0.637 um / ~2.55.
RING_PERIOD_UM = 0.25

Initializer = Callable[[Any, int], types.Density2DArray]


def _radius_um(challenge: Any) -> np.ndarray:
    """Return each pixel centre's distance from the dipole axis, in microns."""
    spec = challenge.component.spec
    size = challenge.component.seed_density.array.shape[0]
    offset = (np.arange(size) + 0.5) * spec.pitch / size - spec.pitch / 2
    return np.hypot(offset[:, np.newaxis], offset[np.newaxis, :])


def _finalize(array: np.ndarray | jax.Array, challenge: Any) -> types.Density2DArray:
    """Clip, symmetrise and apply the fixed pixels of the challenge's density."""
    seed = challenge.component.seed_density
    clipped = jnp.clip(
        jnp.asarray(array, jnp.float32), seed.lower_bound, seed.upper_bound
    )
    density = types.symmetrize_density(dataclasses.replace(seed, array=clipped))
    fixed = jnp.where(density.fixed_void, seed.lower_bound, density.array)
    fixed = jnp.where(density.fixed_solid, seed.upper_bound, fixed)
    return dataclasses.replace(density, array=fixed)


def _soften(mask: np.ndarray) -> np.ndarray:
    """Turn a solid/void mask into a mid-contrast density."""
    return np.where(mask, SOFT_HIGH, SOFT_LOW)


def noise(challenge: Any, seed: int) -> types.Density2DArray:
    """Return the gym's default noisy grey start."""
    return _finalize(
        challenge.component.init(jax.random.PRNGKey(seed)).array, challenge
    )


def grey(challenge: Any, seed: int) -> types.Density2DArray:
    """Return a uniform mid-density start; `seed` has no effect."""
    del seed
    return _finalize(
        np.full(challenge.component.seed_density.array.shape, 0.5), challenge
    )


def pillar(challenge: Any, seed: int) -> types.Density2DArray:
    """Return a central pillar over the defect; `seed` has no effect."""
    del seed
    return _finalize(_soften(_radius_um(challenge) < PILLAR_RADIUS_UM), challenge)


def rings(challenge: Any, seed: int) -> types.Density2DArray:
    """Return a bullseye grating with a solid centre; `seed` has no effect."""
    del seed
    phase = 2 * np.pi * _radius_um(challenge) / RING_PERIOD_UM
    amplitude = (SOFT_HIGH - SOFT_LOW) / 2
    return _finalize(0.5 + amplitude * np.cos(phase), challenge)


def noisy_rings(challenge: Any, seed: int) -> types.Density2DArray:
    """Return the bullseye plus seeded noise, so seeds explore nearby designs."""
    base = rings(challenge, seed).array
    perturbation = challenge.component.init(jax.random.PRNGKey(seed)).array - 0.5
    return _finalize(base + perturbation, challenge)


INITIALIZERS: dict[str, Initializer] = {
    "noise": noise,
    "grey": grey,
    "pillar": pillar,
    "rings": rings,
    "noisy_rings": noisy_rings,
}


def make_initial(name: str, challenge: Any, seed: int = 0) -> types.Density2DArray:
    """Return the named starting design on `challenge`'s grid."""
    if name not in INITIALIZERS:
        raise ValueError(f"Unknown start {name!r}; choose from {sorted(INITIALIZERS)}.")
    return INITIALIZERS[name](challenge, seed)
