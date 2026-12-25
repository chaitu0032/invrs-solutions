"""Tests of the neural reparameterisation. None of them simulates: a toy loss stands in."""

import dataclasses

import cv2
import imageruler
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from totypes import types

from invrs_solutions import generator, neural

SHAPE = (24, 24)
ALL = jnp.arange(1)


@pytest.fixture(autouse=True)
def _single_thread():
    cv2.setNumThreads(1)


def _density(shape=SHAPE, fixed=True, symmetries=()):
    border = np.ones(shape, bool)
    border[1:-1, 1:-1] = False
    solid = np.zeros(shape, bool)
    solid[8:16, 0] = solid[0, 8:16] = True
    return types.Density2DArray(
        array=jnp.full(shape, 0.5),
        lower_bound=0.0,
        upper_bound=1.0,
        fixed_solid=solid if fixed else None,
        fixed_void=border & ~solid if fixed else None,
        minimum_width=4,
        minimum_spacing=4,
        symmetries=symmetries,
    )


def _toy_objective(target):
    """Return a stand-in for a simulation: the squared distance to `target`."""

    def loss_fn(density):
        loss = jnp.mean((density.array - target) ** 2) + 1e-3
        return loss, 0.05 - loss

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def _settings(**changes):
    return neural.Settings(**{"steps": 40, "brush_size": 4, **changes})


def _smooth_field(seed, shape=SHAPE, sigma=1.5):
    noise = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=shape), (0, 0), sigma)
    return jnp.asarray(noise / np.abs(noise).max(), jnp.float32)


@pytest.mark.parametrize("name", neural.MODELS)
@pytest.mark.parametrize("shape", [(24, 24), (40, 40), (50, 33)])
def test_models_give_one_image_per_active_design(name, shape):
    model = {neural.NETWORK: neural.make_network, neural.DIRECT: neural.make_direct}[name](
        shape, 3, jax.random.PRNGKey(0)
    )
    images = model.apply(model.variables, jnp.arange(3))
    assert images.shape == (3, *shape)
    np.testing.assert_allclose(model.apply(model.variables, jnp.asarray([2]))[0], images[2], 1e-3)
    assert float(jnp.abs(images[0] - images[1]).max()) > 1e-3


def test_models_start_with_fields_of_equal_strength():
    density = _density(fixed=False)
    smooth = neural.make_smooth(density, 4)
    for name in neural.MODELS:
        model = neural.make_model(_settings(model=name), SHAPE, smooth)
        field = smooth(model.apply(model.variables, ALL)[0])
        assert float(field.std()) == pytest.approx(neural.INITIAL_FIELD_STD, rel=0.2)


def test_field_and_density_respect_fixed_pixels_and_symmetries():
    density = _density(symmetries=("reflection_nw_se",))
    field = neural.make_smooth(density, 4)(_smooth_field(0))
    array = np.asarray(neural.make_project(density)(field, 8.0, 0.0))
    assert (array[density.fixed_solid] == 1).all()
    assert (array[density.fixed_void] == 0).all()
    np.testing.assert_allclose(array, array.T, atol=1e-5)
    assert array.min() >= 0 and array.max() <= 1


def test_shifts_erode_and_dilate():
    project = neural.make_project(_density(fixed=False))
    nominal, eroded, dilated = (
        project(_smooth_field(1), 16.0, shift) for shift in neural.ROBUST_SHIFTS
    )
    assert float(eroded.sum()) < float(nominal.sum()) < float(dilated.sum())


@pytest.mark.parametrize("size", [3, 4, 8])
@pytest.mark.parametrize("seed", range(4))
def test_violation_marks_the_pixels_that_strict_imageruler_marks(size, seed):
    field = _smooth_field(seed)
    violation = neural.make_violation(_density(fixed=False), generator.make_brush("circle", size))
    solid = np.asarray(field) > 0
    marked = np.zeros(SHAPE, bool)
    for mask in (solid, ~solid):
        marked |= np.asarray(
            imageruler.imageruler.length_scale_violations_solid_strict(
                mask, size, (False, False), imageruler.IgnoreScheme.NONE
            )
        )
    assert marked.any()
    np.testing.assert_array_equal(np.asarray(violation(field)) > 0, marked)


@pytest.mark.parametrize("seed", range(3))
def test_violation_is_zero_for_feasible_designs_with_fixed_pixels(seed):
    density, brush = _density(), generator.make_brush("circle", 4)
    solid = generator.generate(
        np.asarray(_smooth_field(seed)), brush, density.fixed_solid, density.fixed_void
    )
    violation = neural.make_violation(density, brush)
    assert float(violation(jnp.where(solid, 0.5, -0.5)).sum()) == 0


def test_descending_the_violation_makes_a_design_feasible():
    density, brush = _density(fixed=False), generator.make_brush("circle", 4)
    violation = neural.make_violation(density, brush)
    gradient = jax.jit(jax.grad(lambda f: violation(f).sum()))
    field = _smooth_field(2)
    start = float(violation(field).sum())
    for _ in range(300):
        field = field - 0.01 * gradient(field)
    assert float(violation(field).sum()) < 0.05 * start


@pytest.mark.parametrize("model", neural.MODELS)
@pytest.mark.parametrize("control", neural.CONTROLS)
def test_optimize_improves_and_returns_a_feasible_design(model, control):
    density = _density()
    target = np.zeros(SHAPE)
    target[8:16, :16] = target[:16, 8:16] = 1
    settings = _settings(model=model, control=control, steps=60)
    result = neural.optimize(_toy_objective(target), density, settings)

    assert len(result.history) <= settings.steps
    feasible = [s for s in result.history if s.stage == neural.FEASIBLE_STAGE]
    assert min(imageruler.minimum_length_scale(result.solid)) >= 4
    assert (result.solid[density.fixed_solid]).all()
    assert not (result.solid[density.fixed_void]).any()
    best = max(s.eval_metric for s in feasible)
    expected = 0.05 - (np.mean((result.solid - target) ** 2) + 1e-3)
    assert best == pytest.approx(expected, abs=1e-4)
    assert best > result.history[0].eval_metric


@pytest.mark.parametrize("control", neural.CONTROLS)
def test_optimize_runs_in_64_bit_mode_as_the_command_line_does(control):
    with jax.enable_x64(True):
        settings = _settings(control=control, num_designs=2)
        result = neural.optimize(_toy_objective(np.ones(SHAPE)), _density(), settings)
    assert min(imageruler.minimum_length_scale(result.solid)) >= 4


def test_robust_control_simulates_three_designs_per_update():
    result = neural.optimize(
        _toy_objective(np.zeros(SHAPE)), _density(), _settings(control=neural.ROBUST)
    )
    shifts = [s.shift for s in result.history if s.stage == "continuous"]
    assert tuple(shifts[:3]) == neural.ROBUST_SHIFTS
    assert len(shifts) == 24


@pytest.mark.parametrize("model", neural.MODELS)
def test_several_designs_are_reduced_to_the_best(model):
    result = neural.optimize(
        _toy_objective(np.ones(SHAPE)), _density(), _settings(model=model, num_designs=3)
    )
    numbers = [s.design for s in result.history]
    assert set(numbers[:12]) == {0, 1, 2}
    assert len(set(numbers[12:])) == 1
    assert len(numbers) <= 40


@pytest.mark.parametrize("model", neural.MODELS)
def test_start_from_a_design(model):
    density = _density()
    design = generator.generate(
        np.asarray(_smooth_field(5, sigma=3)),
        generator.make_brush("circle", 4),
        density.fixed_solid,
        density.fixed_void,
    )
    smooth = neural.make_smooth(density, 4)
    settings = _settings(model=model)
    fitted, error = neural.fit_to_density(
        neural.make_model(settings, SHAPE, smooth), density, design.astype(float), settings
    )
    assert error < 0.2
    field = np.asarray(smooth(fitted.apply(fitted.variables, ALL)[0]))
    assert ((field > 0) == design).mean() > 0.95


def test_equal_seeds_give_equal_runs():
    first, second = (
        neural.optimize(_toy_objective(np.ones(SHAPE)), _density(), _settings()) for _ in range(2)
    )
    assert [s.loss for s in first.history] == [s.loss for s in second.history]


@pytest.mark.parametrize(
    "changes",
    [{"model": "x"}, {"control": "x"}, {"steps": 0}, {"feasible_fraction": 0.0}, {"penalty": -1}],
)
def test_settings_are_validated(changes):
    with pytest.raises(ValueError):
        _settings(**changes)


def test_periodic_densities_are_rejected():
    density = dataclasses.replace(_density(fixed=False), periodic=(True, True))
    with pytest.raises(ValueError, match="periodic"):
        neural.optimize(_toy_objective(np.ones(SHAPE)), density, _settings())
