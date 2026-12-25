"""Tests of the always-feasible generator. None of them simulates."""

import cv2
import imageruler
import jax.numpy as jnp
import numpy as np
import pytest
from totypes import symmetry

from invrs_solutions import generator

SHAPE = (24, 24)
PORT = slice(8, 16)
ALL_BRUSHES = [
    ("circle", 3),
    ("circle", 4),
    ("circle", 5),
    ("circle", 8),
    ("notched", 3),
    ("notched", 5),
    ("notched", 6),
    ("notched", 8),
]


@pytest.fixture(autouse=True)
def _single_thread():
    cv2.setNumThreads(1)


def _bend_masks(shape=SHAPE, port=PORT):
    """Return fixed masks like those of the waveguide bend: a border with two openings."""
    border = np.ones(shape, bool)
    border[1:-1, 1:-1] = False
    solid = np.zeros(shape, bool)
    solid[port, 0] = solid[0, port] = True
    return solid, border & ~solid


def _splitter_masks():
    """Return fixed masks with four openings, each one pixel from a corner."""
    border = np.ones((30, 25), bool)
    border[1:-1, 1:-1] = False
    solid = np.zeros_like(border)
    for rows in (0, -1):
        solid[rows, 1:9] = solid[rows, 16:24] = True
    return solid, border & ~solid


def _reward(shape, seed, scale=2.0):
    noise = np.random.default_rng(seed).normal(size=shape)
    smooth = cv2.GaussianBlur(noise, (0, 0), 1.5)
    return np.tanh(scale * smooth / smooth.std())


def _covered(mask, brush):
    """Return pixels of `mask` covered by brush touches inside it, by brute force.

    Touches may overhang the array, where anything is allowed.
    """
    size = brush.shape[0]
    padded = np.pad(mask, size - 1, constant_values=True)
    covered = np.zeros_like(padded)
    for i in range(padded.shape[0] - size + 1):
        for j in range(padded.shape[1] - size + 1):
            window = np.s_[i : i + size, j : j + size]
            if padded[window][brush].all():
                covered[window] |= brush
    return covered[size - 1 : 1 - size, size - 1 : 1 - size]


@pytest.mark.parametrize("name,size", ALL_BRUSHES)
@pytest.mark.parametrize("seed", range(3))
def test_designs_are_made_of_brush_touches_and_keep_the_fixed_pixels(name, size, seed):
    solid, void = _bend_masks()
    brush = generator.make_brush(name, size)
    design = generator.generate(_reward(SHAPE, seed), brush, solid, void)
    assert design[solid].all() and not design[void].any()
    np.testing.assert_array_equal(_covered(design, brush), design)
    np.testing.assert_array_equal(_covered(~design, brush), ~design)


@pytest.mark.parametrize("name,size", ALL_BRUSHES)
def test_imageruler_measures_at_least_the_declared_scale(name, size):
    solid, void = _bend_masks()
    brush = generator.make_brush(name, size)
    declared = generator.declared_scale(name, size)
    assert declared >= (size if name == "circle" else size - 2)
    build = generator.FeasibleGenerator(SHAPE, brush, solid, void)
    for seed in range(4):
        design = build(_reward(SHAPE, seed))
        assert min(imageruler.minimum_length_scale(design)) >= declared


@pytest.mark.parametrize("name,size", [("circle", 4), ("circle", 5), ("notched", 6)])
def test_noise_rewards_without_fixed_pixels(name, size):
    brush = generator.make_brush(name, size)
    for seed in range(4):
        reward = np.random.default_rng(seed).uniform(-1, 1, (17, 22))
        design = generator.generate(reward, brush)
        assert design.any() and not design.all()
        np.testing.assert_array_equal(_covered(design, brush), design)
        np.testing.assert_array_equal(_covered(~design, brush), ~design)


@pytest.mark.parametrize("size", [4, 5])
@pytest.mark.parametrize(
    "symmetries",
    [
        ("reflection_nw_se",),
        ("reflection_ne_sw",),
        ("reflection_e_w", "reflection_n_s"),
        ("rotation_180",),
        ("rotation_90",),
    ],
)
def test_designs_are_exactly_symmetric(symmetries, size):
    brush = generator.make_brush("circle", size)
    reward = _reward(SHAPE, 5)  # Not symmetric itself.
    design = generator.generate(reward, brush, symmetries=symmetries)
    for name in symmetries:
        np.testing.assert_array_equal(
            np.asarray(symmetry.SYMMETRY_FNS[name](jnp.asarray(design, float))), design
        )
    assert design.any() and not design.all()


def test_symmetric_designs_with_fixed_pixels():
    brush = generator.make_brush("circle", 5)
    solid, void = _bend_masks()
    bend = generator.generate(_reward(SHAPE, 1), brush, solid, void, ("reflection_nw_se",))
    np.testing.assert_array_equal(bend, bend.T)
    solid, void = _splitter_masks()
    both = ("reflection_e_w", "reflection_n_s")
    splitter = generator.generate(_reward(solid.shape, 1), brush, solid, void, both)
    np.testing.assert_array_equal(splitter, splitter[::-1])
    np.testing.assert_array_equal(splitter, splitter[:, ::-1])
    assert splitter[solid].all() and not splitter[void].any()


@pytest.mark.parametrize("name,size", ALL_BRUSHES)
def test_a_feasible_design_used_as_reward_is_returned_unchanged(name, size):
    solid, void = _bend_masks()
    build = generator.FeasibleGenerator(SHAPE, generator.make_brush(name, size), solid, void)
    design = build(_reward(SHAPE, 7))
    np.testing.assert_array_equal(build(2.0 * design - 1.0), design)


def test_generation_is_deterministic_and_leaves_inputs_alone():
    solid, void = _bend_masks()
    brush = generator.make_brush("notched", 5)
    reward = _reward(SHAPE, 3)
    copy = reward.copy()
    build = generator.FeasibleGenerator(SHAPE, brush, solid, void)
    first = build(reward)
    build(_reward(SHAPE, 4))
    np.testing.assert_array_equal(build(reward), first)
    np.testing.assert_array_equal(generator.generate(reward, brush, solid, void), first)
    np.testing.assert_array_equal(reward, copy)


def test_uniform_rewards_give_uniform_interiors():
    solid, void = _bend_masks()
    build = generator.FeasibleGenerator(SHAPE, generator.make_brush("circle", 5), solid, void)
    assert build(np.full(SHAPE, 0.1))[4:-4, 4:-4].all()
    assert not build(np.full(SHAPE, -0.1))[6:-6, 6:-6].any()


def test_impossible_designs_are_rejected():
    brush = generator.make_brush("circle", 5)
    solid = np.zeros(SHAPE, bool)
    solid[10, 10] = True
    void = np.zeros(SHAPE, bool)
    void[10, 12] = void[10, 8] = void[8, 10] = void[12, 10] = True
    with pytest.raises(generator.InfeasibleError):
        generator.FeasibleGenerator(SHAPE, brush, solid, void)
    # The outermost row of this brush is 3 pixels wide, so it cannot fill 2 alone.
    narrow = _bend_masks(port=slice(10, 12))
    with pytest.raises(generator.InfeasibleError):
        generator.FeasibleGenerator(SHAPE, brush, *narrow)


def test_invalid_inputs_are_rejected():
    solid, void = _bend_masks()
    brush = generator.make_brush("circle", 3)
    with pytest.raises(ValueError, match="both"):
        generator.FeasibleGenerator(SHAPE, brush, solid, solid)
    with pytest.raises(ValueError, match="symmetr"):
        generator.FeasibleGenerator(SHAPE, brush, solid, void, ("reflection_n_s",))
    with pytest.raises(ValueError, match="square"):
        generator.FeasibleGenerator((10, 12), brush, symmetries=("reflection_nw_se",))
    with pytest.raises(ValueError, match="Unknown symmetry"):
        generator.FeasibleGenerator(SHAPE, brush, symmetries=("nope",))
    with pytest.raises(ValueError, match="shape"):
        generator.FeasibleGenerator(SHAPE, brush, solid[:-1], void)
    build = generator.FeasibleGenerator(SHAPE, brush)
    with pytest.raises(ValueError, match="shape"):
        build(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        build(np.full(SHAPE, np.nan))
    with pytest.raises(ValueError, match="brush"):
        generator.make_brush("star", 5)
    with pytest.raises(ValueError, match="at least"):
        generator.make_brush("notched", 2)
