"""Tests of the three parametrisations and the shared pipeline."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from totypes import types

from invrs_solutions.neural_param import parametrisations as para
from invrs_solutions.neural_param import pipeline


def template(shape: tuple[int, int], periodic: bool) -> types.Density2DArray:
    return types.Density2DArray(
        array=jnp.full(shape, 0.5),
        lower_bound=0.0,
        upper_bound=1.0,
        minimum_width=5,
        minimum_spacing=5,
        periodic=(periodic, periodic),
        symmetries=("reflection_e_w",),
    )


def make(method: str, density: types.Density2DArray, seed: int = 0) -> para.Parametrisation:
    smooth = pipeline.make_linear_filter(density)
    key = jax.random.PRNGKey(seed)
    return para.make(method, key, density.shape, density.periodic, 5, smooth)


@pytest.mark.parametrize("method", para.METHODS)
@pytest.mark.parametrize("periodic", [True, False])
def test_all_methods_start_from_fields_of_equal_mean_and_contrast(method, periodic):
    density = template((40, 26), periodic)
    model = make(method, density)
    latent = model.apply(model.variables)
    field = pipeline.make_linear_filter(density)(1e-3 * latent) / 1e-3
    assert latent.shape == density.shape
    assert abs(float(jnp.mean(latent))) < 1e-9
    # Symmetrising may lower the contrast of the density, but equally in both places.
    np.testing.assert_allclose(float(jnp.std(field)), para.INITIAL_FIELD_STD, rtol=1e-2)


@pytest.mark.parametrize("method", para.METHODS)
def test_seed_changes_the_design_and_gradients_reach_all_variables(method):
    density = template((30, 25), True)
    model, other = make(method, density), make(method, density, seed=1)
    assert not np.allclose(model.apply(model.variables), other.apply(other.variables))
    weights = jax.random.normal(jax.random.PRNGKey(3), density.shape)
    grads = jax.grad(lambda v: jnp.sum(weights * model.apply(v)))(model.variables)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert np.isfinite(leaf).all() and np.abs(leaf).max() > 0


def test_features_of_the_coordinate_network_are_periodic_and_band_limited():
    shape = (40, 25)
    cycles = para.frequencies(jax.random.PRNGKey(0), shape, (True, True), 5) * shape
    np.testing.assert_allclose(cycles, np.rint(cycles), atol=1e-9)
    for periodic in (True, False):
        found = para.frequencies(jax.random.PRNGKey(0), shape, (periodic, periodic), 5)
        assert 0 < np.hypot(*found.T).max() <= 1 / 10
        assert len(found) <= para.MLP_FREQUENCIES


def test_decoder_is_equivariant_to_whole_cell_shifts_when_periodic():
    matrix = para.interpolation_matrix(12, 4, True)
    x = np.random.default_rng(0).normal(size=4)
    np.testing.assert_allclose(matrix @ np.roll(x, 1), np.roll(matrix @ x, 3))
    np.testing.assert_allclose(matrix.sum(axis=1), 1)
    np.testing.assert_allclose(para.interpolation_matrix(9, 3, False) @ np.ones(3), 1)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="Unknown method"):
        make("voxel", template((20, 20), True))


def test_projection_respects_symmetry_bounds_and_beta():
    density = template((30, 24), True)
    latent = 5 * jax.random.normal(jax.random.PRNGKey(0), density.shape)
    project = pipeline.make_projection(density)
    soft, hard = project(latent, 1.0), project(latent, 64.0)
    np.testing.assert_allclose(soft, soft[:, ::-1], atol=1e-12)
    assert 0 <= float(hard.min()) and float(hard.max()) <= 1
    assert float(jnp.std(hard)) > float(jnp.std(soft))
    assert pipeline.beta_at(0.0, 4, 64) == 4 and pipeline.beta_at(1.0, 4, 64) == 64
    np.testing.assert_allclose(pipeline.beta_at(0.5, 4, 64), 16)
