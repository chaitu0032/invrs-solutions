"""Tests of masks under length-scale, fixed-pixel and symmetry constraints."""

import dataclasses

import imageruler
import numpy as np
import pytest
import scipy.ndimage as ndi
from totypes import symmetry, types

from invrs_solutions import designs, refine_masks


def make_density(
    seed: int = 0, size: int = 16, scale: int = 3, smoothing: float = 0.0
) -> types.Density2DArray:
    """Return a noisy density with a port on two sides, as in the ceviche challenges."""
    port = np.zeros((size, size), dtype=bool)
    port[3 * size // 8 : 5 * size // 8, [0, -1]] = True
    border = np.ones((size, size), dtype=bool)
    border[1:-1, 1:-1] = False
    noise = ndi.gaussian_filter(np.random.default_rng(seed).random((size, size)), smoothing)
    array = 0.5 + (noise - np.median(noise)) / np.ptp(noise) / 2
    return types.Density2DArray(
        array=np.where(port, 1.0, np.where(border, 0.0, array)),
        lower_bound=0.0,
        upper_bound=1.0,
        fixed_solid=port,
        fixed_void=border & ~port,
        minimum_width=scale,
        minimum_spacing=scale,
        symmetries=(symmetry.REFLECTION_N_S,),
    )


def assert_meets_constraints(density: types.Density2DArray, mask: np.ndarray) -> None:
    image = mask.reshape(density.shape)
    assert image[density.fixed_solid].all() and not image[density.fixed_void].any()
    np.testing.assert_array_equal(image, image[::-1])
    width, spacing = designs.length_scale(designs.with_array(density, image))
    assert width >= density.minimum_width and spacing >= density.minimum_spacing


CASES = [make_density(0), make_density(1), make_density(2, size=80, scale=8, smoothing=4)]


@pytest.mark.parametrize("density", CASES)
def test_feasible_masks_meet_constraints(density):
    mask = designs.solid_mask(density).ravel()
    original = mask.copy()
    grid = refine_masks.make_grid(density)
    assert refine_masks.violation_map(grid, mask).any()
    found = refine_masks.feasible_masks(grid, mask, np.random.default_rng(0))
    for feasible in found:
        assert_meets_constraints(density, feasible)
    np.testing.assert_array_equal(mask, original)
    again = refine_masks.feasible_masks(grid, found[0], np.random.default_rng(0))
    assert len(again) == 1 and again[0] is found[0]


@pytest.mark.parametrize("density", CASES)
def test_violations_match_imageruler(density):
    grid = refine_masks.make_grid(density)
    rng = np.random.default_rng(0)
    noisy = designs.solid_mask(density).ravel()
    feasible = refine_masks.feasible_masks(grid, noisy, rng)[0]
    moves = refine_masks.random_moves(grid, feasible, rng, 20)
    for mask in (noisy, *(refine_masks.flipped(feasible, move) for move in moves)):
        image = mask.reshape(density.shape)
        solid = imageruler.length_scale_violations_solid(image, density.minimum_width)
        void = imageruler.length_scale_violations_solid(~image, density.minimum_spacing)
        found = refine_masks.violation_map(grid, mask)
        np.testing.assert_array_equal(found, (solid | void).ravel())


@pytest.mark.parametrize("density", CASES)
def test_updated_violations_match_a_full_check(density):
    grid = refine_masks.make_grid(density)
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(grid, designs.solid_mask(density).ravel(), rng)[0]
    violations = refine_masks.violation_map(grid, mask)
    nothing = np.array([], dtype=int)
    same = refine_masks.updated_violations(grid, violations, mask, nothing)
    np.testing.assert_array_equal(same, violations)
    for _ in range(30):
        moves = refine_masks.random_moves(grid, mask, rng, 4)
        move = np.unique(np.concatenate(moves[: rng.integers(1, 4)]))
        mask = refine_masks.flipped(mask, move)
        violations = refine_masks.updated_violations(grid, violations, mask, move)
        np.testing.assert_array_equal(violations, refine_masks.violation_map(grid, mask))


@pytest.mark.parametrize("density", CASES)
def test_accepted_moves_keep_constraints(density):
    grid = refine_masks.make_grid(density)
    rng = np.random.default_rng(1)
    start = refine_masks.feasible_masks(grid, designs.solid_mask(density).ravel(), rng)[0]
    mask, accepted = start, 0
    for _ in range(10):
        for move in refine_masks.random_moves(grid, mask, rng, 20):
            new = refine_masks.flipped(mask, move)
            if not refine_masks.violation_map(grid, new).any():
                mask, accepted = new, accepted + 1
    assert accepted > 10 and not np.array_equal(mask, start)
    assert_meets_constraints(density, mask)


def test_pixels_to_move_are_whole_orbits_near_boundaries():
    density = CASES[-1]
    grid = refine_masks.make_grid(density)
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(grid, designs.solid_mask(density).ravel(), rng)[0]
    edge = refine_masks.boundary(grid, mask)
    extra = np.zeros_like(mask)
    extra[grid.partners[2000]] = True
    every = refine_masks.pixels_to_move(grid, mask, extra, mask.size, rng)
    np.testing.assert_array_equal(
        every, np.intersect1d(np.union1d(edge, grid.partners[2000]), np.flatnonzero(grid.free))
    )
    some = refine_masks.pixels_to_move(grid, mask, extra, 100, rng)
    assert 90 <= some.size <= 100 and np.isin(some, every).all()
    assert np.isin(grid.partners[some], some).all()


def test_brush_moves_usually_stay_feasible():
    density = CASES[-1]
    grid = refine_masks.make_grid(density)
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(grid, designs.solid_mask(density).ravel(), rng)[0]
    edge = refine_masks.boundary(grid, mask)
    kept = []
    for pixel in rng.choice(edge, 60):
        i, j = divmod(int(pixel), grid.shape[1])
        move = refine_masks.brush_move(grid, mask, (i, j), is_solid=bool(rng.integers(2)))
        if move.size:
            new = refine_masks.flipped(mask, move)
            kept.append(not refine_masks.violation_map(grid, new).any())
    assert np.mean(kept) > 0.5


def test_orbits_match_symmetrized_density():
    density = CASES[0]
    for names in (
        (symmetry.REFLECTION_E_W, symmetry.REFLECTION_N_S),
        (symmetry.REFLECTION_NW_SE,),
        (symmetry.ROTATION_90,),
    ):
        partners = refine_masks.orbits(density.shape, names)
        for pixel in (0, 37, 119):
            one_hot = np.zeros(density.array.size)
            one_hot[pixel] = 1.0
            symmetric = dataclasses.replace(
                density, array=one_hot.reshape(density.shape), symmetries=names
            )
            expected = np.flatnonzero(np.asarray(types.symmetrize_density(symmetric).array))
            np.testing.assert_array_equal(np.unique(partners[pixel]), expected)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="minimum_width"):
        refine_masks.make_grid(dataclasses.replace(CASES[0], minimum_width=None))
    with pytest.raises(ValueError, match="Unsupported symmetries"):
        refine_masks.orbits((4, 4), ("nope",))


NOTHING_IGNORED = imageruler.IgnoreScheme.NONE


@pytest.mark.parametrize("size", [8, 10])
def test_clean_masks_meet_the_size_with_nothing_ignored(size):
    density = CASES[-1]
    grid = refine_masks.make_grid(density, clean_size=size)
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(grid, designs.solid_mask(density).ravel(), rng)[0]
    start, accepted = mask, 0
    for move in refine_masks.random_moves(grid, mask, rng, 300):
        new = refine_masks.flipped(mask, move)
        violations = refine_masks.violation_map(grid, new)
        image = new.reshape(density.shape)
        solid = imageruler.length_scale_violations_solid(image, size, ignore_scheme=NOTHING_IGNORED)
        void = imageruler.length_scale_violations_solid(~image, size, ignore_scheme=NOTHING_IGNORED)
        np.testing.assert_array_equal(violations, (solid | void).ravel())
        if not violations.any():
            mask, accepted = new, accepted + 1
    assert accepted > 5 and not np.array_equal(mask, start)
    assert_meets_constraints(density, mask)
    clean = imageruler.minimum_length_scale(
        mask.reshape(density.shape), periodic=density.periodic, ignore_scheme=NOTHING_IGNORED
    )
    assert min(clean) >= size


def test_a_clean_size_below_the_minimum_is_rejected():
    with pytest.raises(ValueError, match="clean_size"):
        refine_masks.make_grid(CASES[-1], clean_size=7)
