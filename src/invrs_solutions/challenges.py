"""Construction of invrs-gym challenges, and their solution criteria."""

import dataclasses
import math
from typing import Any

import numpy as np
from invrs_gym import challenges as gym_challenges

from invrs_solutions.google_ceviche import prefabs

CEVICHE_PREFIX = "ceviche_"
LIGHTWEIGHT_PREFIX = "ceviche_lightweight_"
NAMES = (*gym_challenges.BY_NAME, *prefabs.PREFABS)

# Default feature size of 80 nm on a 10 nm grid.
FULL_GRID_NM = 10
FULL_MINIMUM_PIXELS = 8
CENTRE_WAVELENGTH_NM = 1280.0


def is_ceviche(name: str) -> bool:
    return name.startswith((CEVICHE_PREFIX, prefabs.PREFIX))


def has_grid_option(name: str) -> bool:
    """Return whether the challenge can be optimised on a coarser grid."""
    return name.startswith(CEVICHE_PREFIX) and not name.startswith(LIGHTWEIGHT_PREFIX)


def make(name: str, grid_nm: int | None = None, shift_nm: float | None = None) -> Any:
    """Return the named challenge, optionally on a coarser grid (full ceviche only).

    On a coarser grid, permittivities are adjusted so that waves propagate as on the default
    grid; see `coarse_permittivity`. The default grid always gives the unmodified challenge.

    With `shift_nm`, the eval metric is the worst one for the spectrum moved by minus this
    much, zero and plus this much. The grid error moves spectra by about 1 nm, so designs meant
    to work on finer grids need such a margin. This is for optimising, not for official scores.
    """
    if name not in NAMES:
        raise ValueError(f"Unknown challenge {name!r}; expected one of {sorted(NAMES)}.")
    if shift_nm is not None:
        return _make_shifted(name, grid_nm, shift_nm)
    if grid_nm is None:
        return prefabs.make(name) if name in prefabs.PREFABS else gym_challenges.BY_NAME[name]()
    if not has_grid_option(name):
        raise ValueError(f"`grid_nm` applies only to full ceviche challenges, got {name!r}.")
    pixels = max(2, round(FULL_MINIMUM_PIXELS * FULL_GRID_NM / grid_nm))
    factory = gym_challenges.BY_NAME[name]
    challenge = factory(grid_spacing_nm=grid_nm, minimum_width=pixels, minimum_spacing=pixels)
    model = challenge.component.ceviche_model
    model.spec = dataclasses.replace(
        model.spec,
        slab_permittivity=coarse_permittivity(model.spec.slab_permittivity, grid_nm),
        cladding_permittivity=coarse_permittivity(model.spec.cladding_permittivity, grid_nm),
    )
    return challenge


def _make_shifted(name: str, grid_nm: int | None, shift_nm: float) -> Any:
    if not has_grid_option(name):
        raise ValueError(f"`shift_nm` applies only to full ceviche challenges, got {name!r}.")
    if not shift_nm > 0:
        raise ValueError(f"`shift_nm` must be positive, got {shift_nm}.")
    default = make(name, grid_nm)
    model = default.component.ceviche_model
    official = np.asarray(model.output_wavelengths, dtype=float)
    # The gym splits the wavelengths evenly over the bands, in order.
    bands = official.reshape(np.shape(default.transmission_lower_bound)[0], -1)
    wavelengths = [
        float(w)
        for band in bands
        for w in np.unique(np.concatenate([band - shift_nm, band, band + shift_nm]))
    ]
    shifted = gym_challenges.BY_NAME[name](
        grid_spacing_nm=FULL_GRID_NM if grid_nm is None else grid_nm,
        minimum_width=default.component.seed_density.minimum_width,
        minimum_spacing=default.component.seed_density.minimum_spacing,
        wavelengths_nm=wavelengths,
    )
    shifted.component.ceviche_model.spec = model.spec
    return shifted


def coarse_permittivity(permittivity: float, grid_nm: float) -> float:
    """Return the permittivity with which a coarse grid acts like the default grid.

    A finite-difference grid of spacing `h` shortens a wave of wavenumber `k`. Averaged over
    directions, `k**2 * (1 - (k * h) ** 2 / 16)` equals the squared free-space wavenumber times
    the permittivity. The effect shifts the spectrum of a demultiplexer by several nanometres
    on a 20 nm grid. For one of our designs, this correction reduced the largest error in port
    power from 0.089 to 0.010 there.
    """
    wavenumber = 2 * math.pi / CENTRE_WAVELENGTH_NM
    excess = wavenumber**2 * permittivity * (grid_nm**2 - FULL_GRID_NM**2) / 16
    return permittivity * (1 - excess)


def is_solved(name: str, eval_metric: float) -> bool | None:
    """Return whether the challenge's own criterion is met, or `None` if it has none.

    The gym defines a criterion only for ceviche challenges: "Positive values indicate
    that the target specification has been achieved" (`CevicheChallenge.eval_metric`).
    The google prefabs define no criterion, so the gym's is applied to them.
    """
    return eval_metric > 0 if is_ceviche(name) else None
