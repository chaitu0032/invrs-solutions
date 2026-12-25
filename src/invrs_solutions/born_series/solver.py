"""The modified Born series, and Krylov methods on the same preconditioned system.

Fields vary as `exp(-i w t)` and lengths are in micrometres. Two wave equations are solved on a
periodic, uniform grid of one, two or three dimensions:

- scalar: `-laplacian(E) - k0^2 eps E = S`, exact for a field normal to a two-dimensional plane,
- vector: `curl(curl(E)) - k0^2 eps E = S`, for the components of the field along the grid axes.
  In two dimensions these are the ones in the plane.

Following Osnabrugge, Leedumrongwatthanakun and Vellekoop (J. Comput. Phys. 322, 2016) and, for
the vector form, Kruger, Brenner and Kienle (Opt. Express 25, 2017), the operator is split into
a homogeneous, lossy background `c = centre + i shift`, inverted with FFTs (`G`), and a
potential `V = k0^2 eps - c`. The fields satisfy `M E = b` with

    M = (i / shift) (V - V G V)   and   b = (i / shift) V G S.

Iterating `E <- E + (b - M E)` is the modified Born series, which converges when `shift` is at
least `max |k0^2 eps - centre|`: then `|1 - M| < 1`, so the real part of `M` is positive.

Two Krylov methods solve the same system faster, also with one application of `M`, which is one
FFT pair, per iteration. Restarted GMRES converges for any restart length because the real part
of `M` is positive, and stores one field per step of a cycle. The conjugate-orthogonal
conjugate-residual method (COCR) uses that `M` is complex symmetric and stores five fields, but
it has no such guarantee: its products are not conjugated, nearly vanish for travelling waves,
and its residual can then jump.
"""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

SPECTRAL = "spectral"
FINITE_DIFFERENCE = "finite_difference"
BORN = "born"
COCR = "cocr"
GMRES = "gmres"
RESTART = 10
# Keeps the series convergent when rounding makes the potential touch its bound.
SHIFT_MARGIN = 1.0 + 1e-6


@dataclasses.dataclass(frozen=True)
class Grid:
    """A periodic grid with `shape` points and equal `spacing` along all axes."""

    shape: tuple[int, ...]
    spacing: float

    def wavevectors(self) -> tuple[onp.ndarray, ...]:
        """Return the wavevector components, broadcastable to `shape`."""
        return self._open([2 * onp.pi * onp.fft.fftfreq(n, self.spacing) for n in self.shape])

    def coordinates(self) -> tuple[onp.ndarray, ...]:
        """Return coordinates of the points, `(i + 1/2) spacing`, broadcastable to `shape`."""
        return self._open([(onp.arange(n) + 0.5) * self.spacing for n in self.shape])

    def _open(self, axes: list[onp.ndarray]) -> tuple[onp.ndarray, ...]:
        return tuple(
            axis.reshape([-1 if i == j else 1 for j in range(len(axes))])
            for i, axis in enumerate(axes)
        )


class System(NamedTuple):
    """The preconditioned system. `wavevectors` is `None` for the scalar form."""

    green: jax.Array  # 1 / (p^2 - c) in Fourier space.
    potential: jax.Array  # Grid-shaped, or `(d, d, *grid)` for a permittivity tensor.
    background: jax.Array  # c = centre + i shift.
    wavevectors: tuple[jax.Array, ...] | None  # Without the Nyquist frequency.
    longitudinal: jax.Array | None  # Denominator of the dyadic term.


class Solution(NamedTuple):
    """A field, the applications of `M` used, and the relative residual of `M E = b`."""

    field: jax.Array
    iterations: jax.Array
    residual: jax.Array  # Computed anew from `field`, not taken from the recurrence.
    history: jax.Array  # Residual after each iteration, or GMRES cycle; NaN elsewhere.


def background(k0: float, eps: jax.Array, slack: float = 1.0) -> jax.Array:
    """Return `c` with `slack` times the smallest shift that guarantees convergence.

    `M` is nearly singular where the loss of an absorber comes close to the shift, and the
    plain series then stalls. A slack of 1.5 avoids that; COCR does not need it.
    """
    k2 = k0**2 * eps
    centre = (jnp.max(k2.real) + jnp.min(k2.real)) / 2
    return centre + 1j * jnp.max(jnp.abs(k2 - centre)) * SHIFT_MARGIN * slack


def make_system(
    grid: Grid,
    k0: float,
    eps: jax.Array,
    *,
    vector: bool = False,
    derivative: str = SPECTRAL,
    centre_from: jax.Array | None = None,
    slack: float = 1.0,
) -> System:
    """Return the preconditioned system for permittivity `eps`.

    Args:
        grid: The periodic grid.
        k0: Free-space wavenumber.
        eps: Permittivity with shape `grid.shape`, or `(d, d, *grid.shape)` for a symmetric
            tensor in the vector form in `d` dimensions. Absorption is a positive imaginary part.
        vector: Whether to solve the vector equation.
        derivative: `"spectral"`, or `"finite_difference"` for the five-point Laplacian used by
            finite-difference solvers, which applies to the scalar form only.
        centre_from: Scalar permittivities whose range sets the background. Needed for a
            tensor, whose eigenvalues must lie in this range. Defaults to `eps`.
        slack: Factor on the shift of the background; see `background`.
    """
    if vector and derivative != SPECTRAL:
        raise ValueError("The vector form supports only spectral derivatives.")
    dimensions = len(grid.shape)
    is_tensor = eps.ndim == dimensions + 2
    if is_tensor and (not vector or centre_from is None):
        raise ValueError("A permittivity tensor needs the vector form and `centre_from`.")
    c = background(k0, eps if centre_from is None else centre_from, slack)
    p = grid.wavevectors()
    if derivative == FINITE_DIFFERENCE:
        p = tuple(2 / grid.spacing * onp.sin(q * grid.spacing / 2) for q in p)
    elif derivative != SPECTRAL:
        raise ValueError(f"Unknown derivative {derivative!r}.")
    dtype = jnp.result_type(eps, jnp.complex64)
    real = jnp.finfo(dtype).dtype
    square = sum(k**2 for k in p)
    # The Nyquist frequency has no partner of opposite sign, so a product of its two components
    # would make `M` asymmetric. It is dropped from the dyadic term, whose denominator then
    # changes so that `green` stays the exact inverse.
    q = tuple(onp.where(onp.abs(k) < onp.pi / grid.spacing * (1 - 1e-9), k, 0) for k in p)
    identity: jax.Array | float = 1.0
    if is_tensor:
        identity = jnp.eye(dimensions).reshape(dimensions, dimensions, *[1] * dimensions)
    return System(
        green=(1 / (jnp.asarray(square) - c)).astype(dtype),
        potential=(k0**2 * eps - c * identity).astype(dtype),
        background=c.astype(dtype),
        wavevectors=tuple(jnp.asarray(k, real) for k in q) if vector else None,
        longitudinal=(c - (square - sum(k**2 for k in q))).astype(dtype) if vector else None,
    )


def apply_green(system: System, source: jax.Array) -> jax.Array:
    """Return the field of `source` in the homogeneous background."""
    axes = tuple(range(-system.green.ndim, 0))
    spectrum = jnp.fft.fftn(source, axes=axes)
    if system.wavevectors is not None and system.longitudinal is not None:
        pairs = list(zip(system.wavevectors, spectrum, strict=True))
        along = sum(p * component for p, component in pairs) / system.longitudinal
        spectrum = jnp.stack([component - p * along for p, component in pairs])
    return jnp.fft.ifftn(system.green * spectrum, axes=axes)


def apply_potential(system: System, field: jax.Array) -> jax.Array:
    """Return `V` times `field`."""
    if system.potential.ndim == system.green.ndim + 2:
        return jnp.stack([
            sum((a * b for a, b in zip(row, field, strict=True)), jnp.zeros_like(field[0]))
            for row in system.potential
        ])
    return system.potential * field


def apply_system(system: System, field: jax.Array) -> jax.Array:
    """Return `M` times `field`, at the cost of one FFT pair."""
    potential_field = apply_potential(system, field)
    difference = potential_field - apply_potential(system, apply_green(system, potential_field))
    return 1j / system.background.imag * difference


def _norm(x: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum(x.real**2 + x.imag**2))


@functools.partial(jax.jit, static_argnames=("method", "max_iterations", "restart"))
def solve(
    system: System,
    source: jax.Array,
    *,
    method: str = GMRES,
    tolerance: float = 1e-8,
    max_iterations: int = 5000,
    restart: int = RESTART,
) -> Solution:
    """Solve for the field of `source`, with shape `grid.shape` or `(d, *grid.shape)`.

    Stops when the residual of the preconditioned system falls below `tolerance` relative to
    its right-hand side, or after `max_iterations`. Callers must check `residual`. GMRES runs
    whole cycles of `restart` iterations.
    """
    source = source.astype(system.potential.dtype)
    rhs = 1j / system.background.imag * apply_potential(system, apply_green(system, source))
    scale = _norm(rhs)
    history = jnp.full(max_iterations, jnp.nan, scale.dtype)
    count_per_step = restart if method == GMRES else 1
    state: tuple[jax.Array, ...] = (jnp.zeros_like(rhs), rhs)
    if method == BORN:
        step = _born_step
    elif method == GMRES:
        step = functools.partial(_gmres_cycle, restart=restart)
    elif method == COCR:
        step = _cocr_step
        applied = apply_system(system, rhs)
        state = (*state, rhs, applied, jnp.sum(rhs * applied))
    else:
        raise ValueError(f"Unknown method {method!r}.")

    def keep_going(carry: tuple) -> jax.Array:
        _, count, residual, _ = carry
        # NaN compares false, so a breakdown stops the loop and stays visible.
        return (count < max_iterations) & (residual > tolerance)

    def body(carry: tuple) -> tuple:
        state, count, _, history = carry
        state = step(system, state)
        residual, count = _norm(state[1]) / scale, count + count_per_step
        return state, count, residual, history.at[count - 1].set(residual, mode="drop")

    start = (state, jnp.asarray(0), jnp.ones_like(scale), history)
    state, count, _, history = jax.lax.while_loop(keep_going, body, start)
    residual = _norm(rhs - apply_system(system, state[0])) / scale
    return Solution(state[0], count, residual, history)


def _born_step(system: System, state: tuple) -> tuple:
    field, residual = state
    return field + residual, residual - apply_system(system, residual)


def _cocr_step(system: System, state: tuple) -> tuple:
    """Advance COCR. The state is `(field, residual, direction, M direction, r . M r)`."""
    field, residual, direction, applied, product = state
    step = product / jnp.sum(applied * applied)
    residual = residual - step * applied
    applied_residual = apply_system(system, residual)
    new_product = jnp.sum(residual * applied_residual)
    ratio = new_product / product
    return (
        field + step * direction,
        residual,
        residual + ratio * direction,
        applied_residual + ratio * applied,
        new_product,
    )


def _gmres_cycle(system: System, state: tuple, restart: int) -> tuple:
    """Advance GMRES by one cycle of `restart` steps. The state is `(field, residual)`."""
    field, residual = state
    size = _norm(residual)
    basis = jnp.zeros((restart + 1, *residual.shape), residual.dtype).at[0].set(residual / size)
    axes = tuple(range(1, basis.ndim))

    def step(k: jax.Array, carry: tuple) -> tuple:
        basis, hessenberg = carry
        vector = apply_system(system, basis[k])
        column = jnp.zeros(restart + 1, vector.dtype)
        for _ in range(2):  # A second pass restores orthogonality lost to rounding.
            projection = jnp.sum(basis.conj() * vector, axis=axes)
            vector = vector - jnp.tensordot(projection, basis, 1)
            column = column + projection
        length = _norm(vector)
        basis = basis.at[k + 1].set(vector / jnp.where(length > 0, length, 1))
        return basis, hessenberg.at[:, k].set(column.at[k + 1].set(length))

    start = (basis, jnp.zeros((restart + 1, restart), residual.dtype))
    basis, hessenberg = jax.lax.fori_loop(0, restart, step, start)
    target = jnp.zeros(restart + 1, residual.dtype).at[0].set(size)
    weights = jnp.linalg.lstsq(hessenberg, target)[0]
    remainder = target - hessenberg @ weights
    return (
        field + jnp.tensordot(weights, basis[:-1], 1),
        jnp.tensordot(remainder, basis, 1),
    )
