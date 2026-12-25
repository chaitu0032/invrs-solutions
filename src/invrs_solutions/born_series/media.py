"""Permittivity on a grid: absorbing borders and averaging over grid cells."""

import numpy as onp


def absorber(
    shape: tuple[int, ...], points: tuple[int, ...], strength: float, power: float = 2.0
) -> onp.ndarray:
    """Return the imaginary permittivity of absorbing borders `points` wide on each side.

    It rises as `strength * depth ** power` with a relative depth from 0 to 1. A width of zero
    leaves an axis periodic.
    """
    loss = onp.zeros(shape)
    for axis, (size, width) in enumerate(zip(shape, points, strict=True)):
        if 2 * width >= size:
            raise ValueError(f"Absorbers of {width} points do not fit in {size} points.")
        index = onp.arange(size) + 0.5
        depth = onp.maximum(width - onp.minimum(index, size - index), 0) / max(width, 1)
        broadcast = [-1 if other == axis else 1 for other in range(len(shape))]
        ramp = (strength * depth**power).reshape(broadcast)
        # The larger of the two, so that corners do not raise the largest loss.
        loss = onp.maximum(loss, ramp)
    return loss


def disc_fraction(
    x: onp.ndarray, y: onp.ndarray, spacing: float, radius: float, samples: int = 16
) -> onp.ndarray:
    """Return the fraction of each grid cell that lies inside a disc at the origin."""
    offsets = ((onp.arange(samples) + 0.5) / samples - 0.5) * spacing
    total = onp.zeros(onp.broadcast_shapes(x.shape, y.shape))
    for dx in offsets:
        for dy in offsets:
            total += onp.hypot(x + dx, y + dy) < radius
    return total / samples**2


def smoothed_tensor(
    fraction: onp.ndarray, normal: tuple[onp.ndarray, onp.ndarray], inside: complex,
    outside: complex,
) -> onp.ndarray:
    """Return the averaged permittivity tensor, with shape `(2, 2, *grid)`.

    The average is harmonic along the interface normal and arithmetic across it, because the
    normal component of the displacement and the tangential component of the field are the
    continuous ones.
    """
    arithmetic = fraction * inside + (1 - fraction) * outside
    harmonic = 1 / (fraction / inside + (1 - fraction) / outside)
    nx, ny = normal
    change = harmonic - arithmetic
    return onp.stack(
        [
            onp.stack([arithmetic + change * nx * nx, change * nx * ny]),
            onp.stack([change * nx * ny, arithmetic + change * ny * ny]),
        ]
    )
