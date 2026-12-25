"""Exact guided modes of a symmetric slab waveguide, with Ez along the slab."""

import dataclasses
import math
from typing import Any

import numpy as np
from scipy import optimize


@dataclasses.dataclass(frozen=True)
class SlabMode:
    """Field `cos` or `sin(kappa s)` in the core, decaying as `exp(-gamma |s|)` outside."""

    centre: float
    half_width: float
    kappa: float
    gamma: float
    beta: float
    odd: bool

    def __call__(self, position: np.ndarray) -> np.ndarray:
        s = np.asarray(position, dtype=float) - self.centre
        wave = np.sin if self.odd else np.cos
        side = np.sign(s) if self.odd else 1.0
        tail = np.exp(-self.gamma * np.maximum(np.abs(s) - self.half_width, 0.0))
        outside = side * wave(self.kappa * self.half_width) * tail
        return np.where(np.abs(s) <= self.half_width, wave(self.kappa * s), outside)

    def coefficient(self, coordinate: Any) -> Any:
        """Return the same field as an NGSolve coefficient function of `coordinate`."""
        import ngsolve as ngs

        s = coordinate - self.centre
        distance = ngs.IfPos(s, s, -s)
        wave = ngs.sin if self.odd else ngs.cos
        edge = (math.sin if self.odd else math.cos)(self.kappa * self.half_width)
        side = ngs.IfPos(s, 1.0, -1.0) if self.odd else 1.0
        outside = side * edge * ngs.exp(-self.gamma * (distance - self.half_width))
        return ngs.IfPos(self.half_width - distance, wave(self.kappa * s), outside)


def solve(
    core: tuple[float, float], eps_core: float, eps_clad: float, k0: float, order: int
) -> SlabMode:
    """Return guided mode `order`, where 1 is the fundamental, for a core `(start, end)`."""
    width = core[1] - core[0]
    cutoff = k0 * math.sqrt(eps_core - eps_clad)

    def phase(kappa: float) -> float:
        gamma = math.sqrt(max(cutoff**2 - kappa**2, 0.0))
        return kappa * width - (order - 1) * math.pi - 2 * math.atan2(gamma, kappa)

    if order < 1 or phase(cutoff) <= 0:
        raise ValueError(f"The waveguide does not guide mode {order}.")
    kappa = optimize.brentq(phase, 1e-12 * cutoff, cutoff, xtol=1e-14 * cutoff)
    return SlabMode(
        centre=(core[0] + core[1]) / 2,
        half_width=width / 2,
        kappa=kappa,
        gamma=math.sqrt(cutoff**2 - kappa**2),
        beta=math.sqrt(k0**2 * eps_core - kappa**2),
        odd=order % 2 == 0,
    )
