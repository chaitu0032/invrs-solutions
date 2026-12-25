"""Exact fields of a plane wave scattered by an infinite dielectric cylinder.

The wave `exp(i k0 n x)` hits a cylinder at the origin, with time dependence `exp(-i w t)`.
"""

import numpy as onp
from scipy import special


def _orders(k0: float, radius: float, index: float) -> onp.ndarray:
    size = k0 * radius * index
    limit = int(onp.ceil(size + 4 * size ** (1 / 3) + 10))
    return onp.arange(-limit, limit + 1)


def _coefficients(
    k0: float, radius: float, inside: complex, outside: float, in_plane: bool
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Return orders and the amplitudes of the scattered and internal waves of each."""
    n = _orders(k0, radius, max(abs(inside), outside))
    u, w = k0 * outside * radius, k0 * inside * radius
    # The normal derivative of Hz carries 1 / eps; that of Ez does not.
    a, b = (1 / outside, 1 / inside) if in_plane else (outside, inside)
    j, dj = special.jv(n, u), special.jvp(n, u)
    h, dh = special.hankel1(n, u), special.h1vp(n, u)
    ji, dji = special.jv(n, w), special.jvp(n, w)
    scattered = -(a * dj * ji - b * j * dji) / (a * dh * ji - b * h * dji)
    internal = (j + scattered * h) / ji
    phase = 1j ** (n % 4)
    return n, phase * scattered, phase * internal


def _polar_series(
    k: complex, orders: onp.ndarray, amplitudes: onp.ndarray, rho: onp.ndarray,
    theta: onp.ndarray, outgoing: bool,
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Return the sum of cylindrical waves, and its radial and azimuthal derivatives."""
    function, derivative = (
        (special.hankel1, special.h1vp) if outgoing else (special.jv, special.jvp)
    )
    total = onp.zeros((3, *rho.shape), dtype=complex)
    for n, amplitude in zip(orders, amplitudes, strict=True):
        angular = amplitude * onp.exp(1j * n * theta)
        value = function(n, k * rho) * angular
        total += onp.stack([value, k * derivative(n, k * rho) * angular, 1j * n / rho * value])
    return total[0], total[1], total[2]


def scattered_field(
    x: onp.ndarray, y: onp.ndarray, k0: float, radius: float, inside: complex,
    outside: float = 1.0, in_plane: bool = False,
) -> onp.ndarray:
    """Return the total field minus the incident wave.

    Args:
        x, y: Coordinates, broadcastable to one another; not the origin itself.
        k0: Free-space wavenumber.
        radius: Radius of the cylinder.
        inside: Refractive index of the cylinder.
        outside: Refractive index around it.
        in_plane: If false, the incident field is Ez = `exp(i k x)` and Ez is returned. If
            true, it is Ey = `exp(i k x)`, and `(Ex, Ey)` is returned, stacked.
    """
    x, y = onp.broadcast_arrays(x, y)
    rho, theta = onp.hypot(x, y), onp.arctan2(y, x)
    n, scattered, internal = _coefficients(k0, radius, inside, outside, in_plane)
    core = rho < radius
    wave = onp.exp(1j * k0 * outside * x)
    field = onp.zeros((3, *x.shape), dtype=complex)
    field[:, ~core] = _polar_series(k0 * outside, n, scattered, rho[~core], theta[~core], True)
    field[:, core] = _polar_series(k0 * inside, n, internal, rho[core], theta[core], False)
    if not in_plane:
        return field[0] - onp.where(core, wave, 0)
    # E = i / (k0 eps) curl(Hz z), scaled so that the incident Ey has unit amplitude.
    eps = onp.where(core, inside**2, outside**2)
    e_rho, e_theta = 1j * outside / (k0 * eps) * onp.stack([field[2], -field[1]])
    ex = e_rho * onp.cos(theta) - e_theta * onp.sin(theta)
    ey = e_rho * onp.sin(theta) + e_theta * onp.cos(theta)
    return onp.stack([ex, ey - onp.where(core, wave, 0)])
