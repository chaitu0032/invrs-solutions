"""Guided modes of a symmetric slab waveguide, with the electric field along the slab."""

import dataclasses
import math

import numpy as onp
from scipy import linalg, optimize


@dataclasses.dataclass(frozen=True)
class Mode:
    """Samples of a mode profile and its propagation constant."""

    profile: onp.ndarray
    beta: float


def exact(
    position: onp.ndarray, core: tuple[float, float], eps: tuple[float, float], k0: float,
    order: int,
) -> Mode:
    """Return guided mode `order`, from 1, sampled at `position`.

    Args:
        position: Coordinates across the waveguide.
        core: Edges of the core.
        eps: Permittivities of the core and the cladding.
        k0: Free-space wavenumber.
        order: 1 for the fundamental mode.
    """
    width, limit = core[1] - core[0], k0 * math.sqrt(eps[0] - eps[1])

    def mismatch(kappa: float) -> float:
        gamma = math.sqrt(max(limit**2 - kappa**2, 0.0))
        return kappa * width - (order - 1) * math.pi - 2 * math.atan2(gamma, kappa)

    if order < 1 or mismatch(limit) <= 0:
        raise ValueError(f"The waveguide does not guide mode {order}.")
    kappa = optimize.brentq(mismatch, 1e-12 * limit, limit, xtol=1e-14 * limit)
    gamma = math.sqrt(limit**2 - kappa**2)
    s = onp.asarray(position, dtype=float) - (core[0] + core[1]) / 2
    wave, parity = (onp.cos, 1.0) if order % 2 else (onp.sin, onp.sign(s))
    tail = parity * wave(kappa * width / 2) * onp.exp(-gamma * (onp.abs(s) - width / 2))
    profile = onp.where(onp.abs(s) <= width / 2, wave(kappa * s), tail)
    return Mode(profile, math.sqrt(k0**2 * eps[0] - kappa**2))


def finite_difference(eps: onp.ndarray, spacing: float, k0: float, order: int) -> Mode:
    """Return mode `order` of the three-point discretisation used by finite-difference solvers."""
    off = onp.full(eps.size - 1, 1 / spacing**2)
    values, vectors = linalg.eigh_tridiagonal(k0**2 * eps - 2 / spacing**2, off)
    return Mode(vectors[:, -order], math.sqrt(values[-order]))
