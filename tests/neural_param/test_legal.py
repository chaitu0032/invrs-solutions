"""Tests of the legaliser and of the measurements."""

import jax
import numpy as np
import pytest
from invrs_gym import challenges
from scipy import ndimage

from invrs_solutions.neural_param import measure
from invrs_solutions.neural_param.legal import Legaliser


def smooth_noise(shape: tuple[int, int], sigma: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(size=shape)
    return ndimage.gaussian_filter(noise, sigma, mode="wrap")


def legaliser_for(density) -> Legaliser:
    return Legaliser(
        density.shape,
        density.minimum_width,
        density.periodic,
        density.fixed_solid,
        density.fixed_void,
        tuple(density.symmetries),
    )


@pytest.mark.parametrize(
    "name",
    [
        "metagrating",
        "diffractive_splitter",
        "ceviche_lightweight_waveguide_bend",
        "ceviche_lightweight_beam_splitter",
        "ceviche_lightweight_mode_converter",
    ],
)
def test_designs_are_legal_symmetric_and_keep_fixed_pixels(name):
    params = challenges.BY_NAME[name]().component.init(jax.random.PRNGKey(0))
    density = params["density"] if isinstance(params, dict) else params
    legalise = legaliser_for(density)
    for seed, sigma in ((0, 0.0), (1, 2.0)):
        solid = legalise(smooth_noise(density.shape, sigma, seed))
        found = measure.measure(solid, density.minimum_width, density.periodic)
        assert found.legal, found
        if density.fixed_solid is not None:
            assert solid[density.fixed_solid].all()
            assert not solid[density.fixed_void].any()
        # Rewards of equivalent touches are made equal, so the design is symmetric.
        images = {
            "reflection_e_w": solid[:, ::-1],
            "reflection_n_s": solid[::-1],
            "reflection_nw_se": solid.T,
        }
        for symmetry in density.symmetries:
            np.testing.assert_array_equal(solid, images[symmetry])


def test_a_legal_design_is_reproduced():
    legalise = Legaliser((40, 30), 5, (True, True))
    solid = legalise(smooth_noise((40, 30), 3.0, 0))
    again = legalise(np.where(solid, 1.0, -1.0))
    assert (again != solid).mean() < 0.02


def test_invalid_input_is_rejected():
    legalise = Legaliser((20, 20), 3, (True, True))
    with pytest.raises(ValueError, match="finite"):
        legalise(np.full((20, 20), np.nan))
    with pytest.raises(ValueError, match="border"):
        Legaliser((20, 20), 3, (False, False))
    with pytest.raises(ValueError, match="symmetries"):
        Legaliser((20, 20), 3, (True, True), symmetries=("rotation_90",))


def test_regions_merge_across_periodic_borders():
    solid = np.zeros((12, 12), bool)
    solid[4:8, :3] = solid[4:8, -3:] = True
    assert measure.label_regions(solid, (False, False))[1] == 2
    assert measure.label_regions(solid, (True, True))[1] == 1
    assert measure.label_regions(np.ones((4, 4), bool), (True, True))[1] == 1
    fixed = np.zeros_like(solid)
    fixed[5, 0] = True
    found = measure.measure(solid, 3, (False, False), fixed)
    assert (found.solid_regions, found.solid_islands, found.void_regions) == (2, 1, 1)
