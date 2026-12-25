"""Tests for the symmetry-reduced solver (run with pytest on this file)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from invrs_gym.challenges.metalens import challenge as metalens_challenge

from invrs_solutions.metalens import evaluate, fast_solver, geometry

SIM = fast_solver.FastSimParams(num_terms=60, num_layers=8)


@pytest.fixture(name="design")
def fixture_design() -> onp.ndarray:
    """Return a symmetric binary design with random 200 nm wide pillars."""
    blocks = onp.random.default_rng(0).uniform(size=(80, 5))
    return geometry.binarize(onp.kron(blocks, onp.ones((10, 10))))


def test_matches_official_solver(design: onp.ndarray) -> None:
    """The reduced and official solvers agree at equal numerical settings."""
    fast = fast_solver.enhancement_ex(jnp.asarray(design), SIM)
    official = evaluate.official_metrics(design, SIM.num_terms, SIM.num_layers)
    onp.testing.assert_allclose(fast, official["enhancement_ex"], rtol=0.03)


def test_gradient_matches_finite_difference(design: onp.ndarray) -> None:
    """The gradient agrees with a central difference."""
    density = jnp.asarray(design) * 0.8 + 0.1
    direction = onp.random.default_rng(1).normal(size=design.shape)

    def total(x: jnp.ndarray) -> jnp.ndarray:
        return fast_solver.enhancement_ex(x, SIM).sum()

    step = 1e-5
    plus, minus = total(density + step * direction), total(density - step * direction)
    actual = jnp.sum(jax.grad(total)(density) * direction)
    onp.testing.assert_allclose(actual, (plus - minus) / (2 * step), rtol=1e-4)


def test_no_lens_has_unit_scale_enhancement() -> None:
    """An empty design region, with substrate only, does not focus light."""
    empty = geometry.binarize(onp.zeros((800, 50)))
    assert float(fast_solver.enhancement_ex(jnp.asarray(empty), SIM).max()) < 3


def test_rejects_pml() -> None:
    """A spec with PML is outside the validity of the reduced solver."""
    spec = dataclasses.replace(metalens_challenge.METALENS_SPEC, width_pml=0.5)
    with pytest.raises(ValueError, match="without PML"):
        fast_solver.enhancement_ex(jnp.zeros((800, 50)), SIM, spec)


def test_symmetric_solver_matches_general_solver(design: onp.ndarray) -> None:
    """The loss approximation of the symmetric solver is accurate."""
    density = jnp.asarray(design) * 0.8 + 0.1
    symmetric = dataclasses.replace(SIM, solver="symmetric")
    actual = fast_solver.enhancement_ex(density, symmetric)
    onp.testing.assert_allclose(
        actual, fast_solver.enhancement_ex(density, SIM), rtol=0.02
    )


def test_vectorized_solver_gives_the_same_result(design: onp.ndarray) -> None:
    """Solving layers and wavelengths at once changes nothing but speed."""
    sim = dataclasses.replace(SIM, solver="symmetric")
    vectorized = dataclasses.replace(sim, vectorized=True)
    onp.testing.assert_allclose(
        fast_solver.enhancement_ex(jnp.asarray(design), vectorized),
        fast_solver.enhancement_ex(jnp.asarray(design), sim),
        rtol=1e-6,
    )
