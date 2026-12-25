"""Tests of the latent optimiser on toy problems. None of them simulates."""

import dataclasses
import itertools

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from totypes import types

from invrs_solutions import generator, latent

SHAPE = (24, 24)


def make_density(shape=SHAPE, symmetries=("reflection_nw_se",)):
    """Return a density like that of the waveguide bend: a border with two openings."""
    border = np.ones(shape, bool)
    border[1:-1, 1:-1] = False
    port = slice(shape[0] // 3, 2 * shape[0] // 3)
    solid = np.zeros(shape, bool)
    solid[port, 0] = solid[0, port] = True
    return types.Density2DArray(
        array=jnp.zeros(shape),
        lower_bound=0.0,
        upper_bound=1.0,
        fixed_solid=solid,
        fixed_void=border & ~solid,
        minimum_width=3,
        minimum_spacing=3,
        symmetries=symmetries,
    )


def make_target(shape=SHAPE, seed=11, size=3):
    noise = np.random.default_rng(seed).normal(size=(24, 24))
    smooth = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 2.0), shape[::-1])
    return generate(make_density(shape), smooth, size).astype(float)


def generate(density, reward, size):
    masks = (np.asarray(density.fixed_solid), np.asarray(density.fixed_void))
    brush = generator.make_brush("circle", size)
    return generator.generate(reward, brush, *masks, density.symmetries)


def matching(target, seen=None):
    """Return a stand-in for a simulation: the squared distance to `target`."""

    def loss_fn(density):
        loss = jnp.mean((density.array - target) ** 2)
        return loss, -loss

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    def value_and_grad(density):
        if seen is not None:
            seen.append(np.asarray(density.array))
        return grad_fn(density)

    return value_and_grad


def _optimizer(settings, total=40, seen=None):
    return latent.Optimizer(matching(make_target(), seen), make_density(), settings, total)


SETTINGS = latent.Settings(brush_size=3)


def test_iterates_are_feasible_and_the_best_design_is_returned():
    density, seen = make_density(), []
    optimizer = _optimizer(SETTINGS, seen=seen)
    state = optimizer.advance(optimizer.random_start(), 40)
    assert seen[0][4:-4, 4:-4].all()  # The first design is solid away from the border.
    for array in seen:
        design = array > 0.5
        assert design[density.fixed_solid].all() and not design[density.fixed_void].any()
        np.testing.assert_array_equal(design, design.T)
        # Feasible designs are fixed points of the generator.
        np.testing.assert_array_equal(generate(density, 2 * array - 1, 3), design)
    losses = [step.loss for step in state.history]
    assert len(losses) == 40 and min(losses) < 0.5 * losses[0]
    assert state.best_metric == max(step.eval_metric for step in state.history)
    best = np.asarray(optimizer.design(state).array)
    assert -np.mean((best - make_target()) ** 2) == pytest.approx(state.best_metric)
    repeats = sum(step.flipped == 0 for step in state.history[1:])
    assert len(seen) == 40 - repeats  # An unchanged design is not simulated again.


def test_stopping_and_continuing_gives_the_same_result():
    settings = dataclasses.replace(SETTINGS, patience=5)
    optimizer = _optimizer(settings)
    whole = optimizer.advance(optimizer.random_start(), 40)
    part = optimizer.advance(optimizer.random_start(), 40, lambda state: state.step == 17)
    assert part.step == 17
    joined = _optimizer(settings).advance(part, 40)
    assert [s.loss for s in joined.history] == [s.loss for s in whole.history]
    np.testing.assert_array_equal(joined.best.latent, whole.best.latent)


def test_rewinding_returns_to_the_best_latent_with_a_smaller_step():
    settings = dataclasses.replace(SETTINGS, patience=3, decay=0.5, learning_rates=(0.05,))
    optimizer = _optimizer(settings, total=60)
    states = []
    optimizer.advance(optimizer.random_start(), 60, lambda state: bool(states.append(state)))
    rewinds = [
        (old, new) for old, new in itertools.pairwise(states) if new.rate_factor < old.rate_factor
    ]
    assert rewinds
    assert min(state.rate_factor for state in states) >= settings.min_rate_factor
    for old, new in rewinds:
        assert old.waited == 3 and new.rate_factor == 0.5 * old.rate_factor
        move = 0.05 * new.rate_factor * old.best.direction
        np.testing.assert_allclose(new.point.latent, old.best.latent - move, atol=1e-6)


def test_a_kick_disturbs_the_best_latent_reproducibly():
    settings = dataclasses.replace(SETTINGS, patience=2, min_rate_factor=1.0, kick=0.05)
    runs = []
    for _ in range(2):
        states = []
        optimizer = _optimizer(settings, total=40)
        optimizer.advance(optimizer.random_start(), 40, lambda s, to=states: bool(to.append(s)))
        runs.append(states)
    assert all(state.rate_factor == 1.0 for state in runs[0])
    kicked = [new for old, new in itertools.pairwise(runs[0]) if old.waited == 2]
    assert any(state.history[-1].flipped > 0 for state in kicked)
    assert [s.best_metric for s in runs[0]] == [s.best_metric for s in runs[1]]


def test_moves_that_change_too_much_are_shortened():
    settings = dataclasses.replace(SETTINGS, learning_rates=(0.05,))
    limit = 0.05
    counts = []
    for max_flip in (0.0, limit):
        optimizer = _optimizer(dataclasses.replace(settings, max_flip=max_flip), total=60)
        history = optimizer.advance(optimizer.random_start(), 60).history
        counts.append(sum(step.flipped > limit * 24 * 24 for step in history[1:]))

    assert counts[0] > 0 and counts[1] == 0


def test_the_limit_on_changes_shrinks_with_the_learning_rate():
    limit = 0.05
    settings = dataclasses.replace(
        SETTINGS, learning_rates=(1.0,), max_flip=limit, patience=2, min_rate_factor=0.25
    )
    states = []
    optimizer = _optimizer(settings, total=60)
    optimizer.advance(optimizer.random_start(), 60, lambda s: bool(states.append(s)))

    rewound = [new for old, new in itertools.pairwise(states) if new.rate_factor < old.rate_factor]
    assert {state.rate_factor for state in rewound} == {0.5, 0.25}
    size = 24 * 24
    # Steps that rewind are left out: `flipped` compares them with the design before.
    steady = [
        new.history[-1].flipped / size / new.rate_factor
        for old, new in itertools.pairwise(states[1:])
        if old.waited < settings.patience and old.rate_factor == new.rate_factor
    ]
    assert steady and max(steady) <= limit


def test_stages_follow_the_schedule():
    settings = latent.Settings(betas=(4, 8, 16), learning_rates=(0.01,), stage_weights=(1, 1, 2))
    stages = [settings.stage(step, 40) for step in range(40)]
    assert [s[1] for s in stages] == [4.0] * 10 + [8.0] * 10 + [16.0] * 20
    assert {s[2] for s in stages} == {0.01}
    state = _optimizer(dataclasses.replace(settings, brush_size=3))
    history = state.advance(state.random_start(), 40).history
    assert [s.stage for s in history[9:11]] == ["beta=4", "beta=8"]


def test_a_design_survives_conversion_to_a_latent():
    optimizer = _optimizer(SETTINGS)
    target = make_target()
    density = dataclasses.replace(make_density(), array=jnp.asarray(target))
    again = np.asarray(optimizer.design(optimizer.start_from_design(density)).array)
    assert np.mean(again != target) < 0.03


def test_a_narrow_slit_survives_a_finer_grid():
    """An 80 nm slit at 45 degrees on a 20 nm grid is just too narrow for the 10 nm brush."""
    solid = np.ones((40, 40), bool)
    i, j = np.indices(solid.shape)
    solid[(abs(i + j - 39) <= 2) & (abs(i - j) < 24)] = False
    brush = generator.make_brush("circle", 4)
    solid = generator.generate(2.0 * solid - 1, brush)
    coarse = dataclasses.replace(
        make_density((40, 40)), array=jnp.asarray(solid, float), fixed_solid=None, fixed_void=None
    )
    fine = dataclasses.replace(coarse, array=jnp.zeros((80, 80)))
    optimizer = latent.Optimizer(matching(0.0), fine, latent.Settings(brush_size=8), 1)
    for design in (
        optimizer.resample(coarse),
        optimizer.design(optimizer.start_from_design(coarse)),
    ):
        void = np.asarray(design.array) < 0.5
        assert void.sum() > 0.7 * 4 * (~solid).sum()


def test_a_state_moves_to_a_finer_grid():
    """Uses the brushes of the real challenges: 4 pixels at 20 nm and 8 pixels at 10 nm."""
    optimizers = [
        latent.Optimizer(
            matching(make_target(shape, size=size)),
            make_density(shape),
            latent.Settings(brush_size=size),
            40,
        )
        for shape, size in (((40, 40), 4), ((80, 80), 8))
    ]
    coarse, fine = optimizers
    state = coarse.advance(coarse.random_start(), 30)
    design = coarse.design(state)
    enlarged = np.kron(np.asarray(design.array), np.ones((2, 2)))
    assert np.mean(np.asarray(fine.resample(design).array) != enlarged) < 0.05
    moved = fine.continue_from(state, design)
    assert moved.step == 30 and moved.best is None and len(moved.history) == 30
    assert np.mean(np.asarray(fine.design(moved).array) != enlarged) < 0.08
    assert len(fine.advance(moved, 35).history) == 35


@pytest.mark.parametrize("size", [4, 5])
def test_smoothing_is_centred_and_flat_for_flat_arrays(size):
    smooth = latent.make_smoothing(generator.make_brush("circle", size))
    np.testing.assert_allclose(smooth(jnp.full(SHAPE, 0.1)), 0.1, rtol=1e-5)
    array = jnp.asarray(np.random.default_rng(0).normal(size=SHAPE))
    np.testing.assert_allclose(smooth(array)[::-1, ::-1], smooth(array[::-1, ::-1]), atol=1e-6)


def test_invalid_settings_are_rejected():
    for bad in (
        {"betas": (0.0,)},
        {"betas": ()},
        {"betas": (1.0, 2.0), "learning_rates": (1.0, 2.0, 3.0)},
        {"stage_weights": (1.0, 2.0)},
        {"decay": 0.0},
        {"patience": -1},
        {"latent_scale": 0.0},
    ):
        with pytest.raises(ValueError):
            latent.Settings(**bad)


def test_non_finite_losses_stop_the_run():
    def broken(density):
        return (jnp.nan, jnp.nan), density

    optimizer = latent.Optimizer(broken, make_density(), SETTINGS, 1)
    with pytest.raises(FloatingPointError):
        optimizer.advance(optimizer.random_start(), 1)
