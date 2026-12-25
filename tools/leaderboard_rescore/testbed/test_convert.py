"""Tests of the format conversions; wrong orientation would give a plausible but wrong score."""

import numpy as np
import pytest

import convert


def test_lens_is_flipped_padded_and_cut_back_to_the_same_pixels():
    lens = np.random.default_rng(0).integers(0, 2, (500, 50))
    lens[:, -1] = 1
    gym = np.zeros((800, 50), int)
    gym[:, -1] = 1
    gym[150:650] = lens
    testbed = convert.lens_to_testbed(gym)
    assert testbed.shape == (550, 100)
    assert testbed[:, :26].all() and not testbed[:, 75:].any()  # Substrate first, air last.
    np.testing.assert_array_equal(convert.without_padding(testbed, 50), lens[:, ::-1])


def test_material_beside_the_lens_is_refused():
    gym = np.zeros((800, 50), int)
    gym[:, -1] = 1
    gym[10, 5] = 1
    with pytest.raises(ValueError, match="beyond"):
        convert.lens_to_testbed(gym)


def test_repeating_pixels_keeps_the_shape():
    array = np.random.default_rng(2).integers(0, 2, (5, 3))
    finer = convert.repeat_pixels(array, 4)
    assert finer.shape == (20, 12)
    np.testing.assert_array_equal(finer[2::4, 1::4], array)
