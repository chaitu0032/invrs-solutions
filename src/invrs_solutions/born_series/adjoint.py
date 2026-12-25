"""Fields that JAX can differentiate, at the cost of one more solve per gradient.

Both wave operators are symmetric, so the adjoint problem is the same system driven by the
sensitivity of the objective to the field. No intermediate iterations are stored.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp

from invrs_solutions.born_series import solver


@dataclasses.dataclass(frozen=True)
class Problem:
    """The fixed part of a differentiable solve. `eps` must be a scalar permittivity."""

    grid: solver.Grid
    k0: float
    vector: bool = False
    derivative: str = solver.SPECTRAL
    method: str = solver.GMRES
    tolerance: float = 1e-6
    max_iterations: int = 5000


def _solve(problem: Problem, eps: jax.Array, source: jax.Array) -> jax.Array:
    system = solver.make_system(
        problem.grid, problem.k0, eps, vector=problem.vector, derivative=problem.derivative
    )
    solution = solver.solve(
        system, source, method=problem.method, tolerance=problem.tolerance,
        max_iterations=problem.max_iterations,
    )
    # An unconverged field would give a wrong gradient without any sign of it.
    return jnp.where(solution.residual <= 10 * problem.tolerance, solution.field, jnp.nan)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _field(problem: Problem, eps: jax.Array, source: jax.Array) -> jax.Array:
    return _solve(problem, eps, source)


def _forward(problem: Problem, eps: jax.Array, source: jax.Array) -> tuple:
    field = _solve(problem, eps, source)
    return field, (eps, field)


def _backward(problem: Problem, saved: tuple, cotangent: jax.Array) -> tuple:
    eps, field = saved
    adjoint = _solve(problem, eps, cotangent)
    product = field * adjoint
    if problem.vector:
        product = product.sum(0)
    return problem.k0**2 * product, adjoint


_field.defvjp(_forward, _backward)


def solve_field(problem: Problem, eps: jax.Array, source: jax.Array) -> jax.Array:
    """Return the field of `source`, or NaN if the solver does not converge.

    The result can be differentiated with respect to `eps` and `source`.
    """
    dtype = jnp.result_type(eps, source, jnp.complex64)
    return _field(problem, eps.astype(dtype), source.astype(dtype))
