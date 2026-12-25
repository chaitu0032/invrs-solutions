"""Tests of the coarse versions of challenges."""

import types

import numpy as np
import pytest
from scipy import optimize

from invrs_solutions import challenges

WAVENUMBER = 2 * np.pi / challenges.CENTRE_WAVELENGTH_NM


def _grid_wavenumber(permittivity, grid_nm):
    """Return the wavenumber of plane waves on a grid, averaged over their directions."""

    def solve(angle):
        def residual(k):
            sines = np.sin(k * grid_nm / 2 * np.array([np.cos(angle), np.sin(angle)]))
            return (4 / grid_nm**2 * sines**2).sum() - WAVENUMBER**2 * permittivity

        k = WAVENUMBER * np.sqrt(permittivity)
        return optimize.brentq(residual, 0.9 * k, 1.2 * k)

    return np.mean([solve(angle) for angle in np.linspace(0, np.pi / 2, 33)[:-1]])


@pytest.mark.parametrize("permittivity", [2.25, 12.25])
def test_corrected_coarse_grid_carries_waves_like_the_default_grid(permittivity):
    exact = _grid_wavenumber(permittivity, challenges.FULL_GRID_NM)
    plain = _grid_wavenumber(permittivity, 20)
    corrected = _grid_wavenumber(challenges.coarse_permittivity(permittivity, 20), 20)
    assert abs(corrected - exact) < 0.05 * abs(plain - exact)


def test_only_coarse_grids_are_corrected():
    name = "ceviche_wdm"
    default, same, coarse = (
        challenges.make(name, grid).component.ceviche_model for grid in (None, 10, 20)
    )
    assert default.slab_permittivity == same.slab_permittivity
    assert coarse.slab_permittivity == challenges.coarse_permittivity(default.slab_permittivity, 20)
    assert np.asarray(coarse.epsilon_r_bg()).max() == coarse.slab_permittivity


def test_shifts_add_wavelengths_to_each_band():
    name = "ceviche_wdm"
    default, shifted = (challenges.make(name, shift_nm=shift) for shift in (None, 2.0))
    model = shifted.component.ceviche_model
    bands = np.asarray(model.output_wavelengths, dtype=float).reshape(2, -1)
    np.testing.assert_allclose(bands[0], [1263, 1265, 1267, 1268, 1270, 1272, 1273, 1275, 1277])
    np.testing.assert_allclose(bands[1], bands[0] + 20)
    default_model = default.component.ceviche_model
    assert repr(model.spec) == repr(default_model.spec) and model.shape == default_model.shape
    np.testing.assert_array_equal(
        shifted.transmission_lower_bound, default.transmission_lower_bound
    )


def test_shifts_give_the_worst_score_of_the_moved_spectra():
    default, shifted = (challenges.make("ceviche_wdm", shift_nm=shift) for shift in (None, 2.0))

    def powers(nm):
        """Return invented port powers that meet the limits in the middle of each band only."""
        first = np.exp(-(((nm - 1270.0) / 12.0) ** 2))
        second = np.exp(-(((nm - 1291.0) / 12.0) ** 2))
        return np.stack([0 * nm, 0.9 * first, 0.9 * second], axis=-1)[:, np.newaxis, :]

    def score(challenge, nm):
        response = types.SimpleNamespace(s_parameters=np.sqrt(powers(nm)))
        return float(challenge.eval_metric(response))

    official, dense = (
        np.asarray(c.component.ceviche_model.output_wavelengths, dtype=float)
        for c in (default, shifted)
    )
    moved = [score(default, official + shift) for shift in (-2.0, 0.0, 2.0)]
    assert score(shifted, dense) == pytest.approx(min(moved), rel=1e-5)


def test_shifts_keep_a_coarse_grid():
    coarse, both = (challenges.make("ceviche_wdm", 20, shift) for shift in (None, 2.0))
    models = [c.component.ceviche_model for c in (coarse, both)]
    assert repr(models[0].spec) == repr(models[1].spec) and models[0].dl == models[1].dl
    sizes = [c.component.seed_density.minimum_width for c in (coarse, both)]
    assert sizes == [4, 4]


def test_invalid_shifts_are_rejected():
    with pytest.raises(ValueError, match="shift_nm"):
        challenges.make("ceviche_wdm", shift_nm=0.0)
    with pytest.raises(ValueError, match="full ceviche"):
        challenges.make("ceviche_lightweight_wdm", shift_nm=1.0)
