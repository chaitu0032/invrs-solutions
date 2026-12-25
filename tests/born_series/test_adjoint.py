"""Tests of the adjoint gradient against finite differences."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from invrs_solutions.born_series import adjoint, solver


@pytest.mark.parametrize("vector", [False, True])
def test_gradient_matches_finite_difference(vector: bool) -> None:
    rng = onp.random.default_rng(4)
    problem = adjoint.Problem(solver.Grid((10, 9), 0.1), 6.0, vector=vector, tolerance=1e-11)
    shape = (2, 10, 9) if vector else (10, 9)
    density = jnp.asarray(rng.uniform(0, 1, (10, 9)))
    source = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    probe = jnp.asarray(rng.normal(size=shape))

    def objective(density: jax.Array) -> jax.Array:
        eps = 1 + 4 * density + 0.2j
        return jnp.abs(jnp.sum(probe * adjoint.solve_field(problem, eps, source))) ** 2

    direction, step = jnp.asarray(rng.normal(size=(10, 9))), 1e-5
    slope = jnp.sum(jax.grad(objective)(density) * direction)
    change = objective(density + step * direction) - objective(density - step * direction)
    assert float(slope) == pytest.approx(float(change) / (2 * step), rel=1e-5)


def test_unconverged_field_is_nan() -> None:
    problem = adjoint.Problem(solver.Grid((8, 8), 0.1), 6.0, tolerance=1e-12, max_iterations=1,
                              method=solver.BORN)
    eps = jnp.linspace(1, 4, 64).reshape(8, 8) + 0.1j
    assert jnp.isnan(adjoint.solve_field(problem, eps, jnp.ones((8, 8)))).all()
