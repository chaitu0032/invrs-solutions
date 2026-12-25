"""Response of a binary design to pixel flips, exactly or to first order.

The Ez-polarised FDFD matrix depends on the design only through its diagonal, so the
response after flipping pixels follows from the Woodbury identity,

    (A + P S P^T)^-1 = A^-1 - A^-1 P S (I + G S)^-1 P^T A^-1,    G = P^T A^-1 P,

where P selects the flipped pixels. Given the Green's matrix G between some design pixels,
this is exact for any number of flips among them. Without it, setting G = 0 gives the
first-order adjoint prediction for all pixels.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import autograd
import autograd.numpy as npa
import ceviche
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from ceviche.constants import EPSILON_0
from ceviche_challenges import scattering, units
from invrs_gym.challenges.ceviche import challenge as gym_ceviche
from invrs_gym.loss import transmission_loss

from invrs_solutions import fdfd_solver, refine_masks

MAX_UPDATES = 32  # Low-rank updates kept before they are combined into one.
MAX_SOLVE_BLOCK = 256  # Right-hand sides solved together, if they fit in the bytes below.
MAX_SOLVE_BYTES = 64_000_000
SYMMETRY_TOLERANCE = 1e-6
BATCH = 64
PREDICTION_CHUNK = 16


@dataclasses.dataclass(frozen=True)
class LinearSystem:
    """The problem `(void_matrix + diag(weight * mask)) @ field = source` at one wavelength.

    Attributes:
        pixels: Index of each design pixel in the field vector.
        outputs: Matrix of shape `(num_amplitudes, field_size)`; `outputs @ field` gives
            the mode amplitudes.
    """

    void_matrix: sp.csc_matrix
    weight: complex
    pixels: np.ndarray
    source: np.ndarray
    outputs: sp.csr_matrix


@dataclasses.dataclass(frozen=True)
class Problem:
    """A binary design problem.

    Attributes:
        margins: Maps amplitudes, of shape `(batch, num_systems, num_amplitudes)`, to
            margins of shape `(batch, num_margins)`. Their minimum is the eval metric.
        solver: Holds the one factorisation in memory. It must be shared by all solves, as
            each solver frees its last factorisation only when it computes the next.
    """

    grid: refine_masks.Grid
    systems: tuple[LinearSystem, ...]
    margins: Callable[[np.ndarray], np.ndarray]
    solver: fdfd_solver.FactorizationCache


@dataclasses.dataclass(frozen=True)
class Wave:
    """Solution of one linear system, restricted to the design pixels.

    The Green's matrix covers the pixels whose entry in `slots` is not negative. Between
    pixels p and q, it is entry `[slots[p], slots[q]]` of `green` minus the sum of
    `left @ right` for the pairs in `updates`. Only these pixels
    may be flipped, and only their `field` and `adjoint` are correct after a flip. If
    `green` is `None`, all pixels may be flipped, to first order. Columns of the Green's
    matrix and adjoint are scaled by the system's `weight`. All predictions share the large
    array `green`, which holds for the design `green_mask`, and most of the updates.
    """

    amplitudes: np.ndarray
    field: np.ndarray
    adjoint: np.ndarray
    slots: np.ndarray
    green: np.ndarray | None
    green_mask: np.ndarray
    updates: tuple[tuple[np.ndarray, np.ndarray], ...]


@dataclasses.dataclass(frozen=True)
class State:
    """A design with its response, which is simulated or predicted.

    Attributes:
        violations: Flat array, true for pixels violating the length scales.
    """

    mask: np.ndarray
    waves: tuple[Wave, ...]
    margins: np.ndarray
    violations: np.ndarray

    @property
    def metric(self) -> float:
        return float(self.margins.min())

    @property
    def amplitudes(self) -> np.ndarray:
        return np.stack([wave.amplitudes for wave in self.waves])

    @property
    def is_feasible(self) -> bool:
        return not self.violations.any()


def simulate(problem: Problem, mask: np.ndarray, green_pixels: np.ndarray | None = None) -> State:
    """Solve for the fields and adjoint fields of a design, factorising each system once.

    The Green's matrix is computed for `green_pixels`, which must hold whole symmetry
    orbits. It takes one more solve for each, or for each orbit in a symmetric problem.
    """
    waves = tuple(_solve(problem, system, mask, green_pixels) for system in problem.systems)
    violations = refine_masks.violation_map(problem.grid, mask)
    return _state(problem, mask, waves, violations)


def _state(
    problem: Problem, mask: np.ndarray, waves: tuple[Wave, ...], violations: np.ndarray
) -> State:
    amplitudes = np.stack([wave.amplitudes for wave in waves])
    return State(mask, waves, problem.margins(amplitudes[np.newaxis])[0], violations)


def _solve(
    problem: Problem, system: LinearSystem, mask: np.ndarray, green_pixels: np.ndarray | None
) -> Wave:
    diagonal = np.zeros(system.source.size, dtype=complex)
    diagonal[system.pixels] = system.weight * mask
    matrix = system.void_matrix + sp.diags(diagonal, format="csc")
    field = problem.solver.solve(matrix, system.source)
    adjoint = problem.solver.solve(matrix.T, system.outputs.toarray().T).T
    slots, green = np.full(mask.size, -1), None
    if green_pixels is not None:
        slots[green_pixels] = np.arange(green_pixels.size)
        green = _green(problem, system, matrix, green_pixels, slots)
    return Wave(
        amplitudes=system.outputs @ field,
        field=field[system.pixels],
        adjoint=adjoint[:, system.pixels] * system.weight,
        slots=slots,
        green=green,
        green_mask=mask,
        updates=(),
    )


def _green(
    problem: Problem,
    system: LinearSystem,
    matrix: sp.csc_matrix,
    pixels: np.ndarray,
    slots: np.ndarray,
) -> np.ndarray:
    """Return the Green's matrix among `pixels`, using symmetry if the system has it."""
    images = problem.grid.partners[pixels]  # Column g is the image under symmetry g.
    if (slots[images] < 0).any():
        raise ValueError("`green_pixels` must hold whole symmetry orbits.")
    is_first = pixels == images.min(axis=1)
    first = np.flatnonzero(is_first)
    if not is_first.all():
        other = np.flatnonzero(~is_first)[:1]
        symmetry = int(np.flatnonzero(is_first[slots[images[other[0]]]])[0])
        original = slots[images[other, symmetry]]
        pair = _green_columns(problem, system, matrix, pixels, np.concatenate([other, original]))
        mapped = pair[slots[images[:, symmetry]], 1]
        if not np.allclose(pair[:, 0], mapped, atol=SYMMETRY_TOLERANCE * np.abs(mapped).max()):
            return _green_columns(problem, system, matrix, pixels, np.arange(pixels.size))
    columns = _green_columns(problem, system, matrix, pixels, first)
    if is_first.all():
        return columns
    green = np.empty((pixels.size, pixels.size), dtype=np.complex64)
    for image in images.T:
        green[np.ix_(slots[image], slots[image[first]])] = columns
    return green


def _green_columns(
    problem: Problem,
    system: LinearSystem,
    matrix: sp.csc_matrix,
    pixels: np.ndarray,
    which: np.ndarray,
) -> np.ndarray:
    size = system.source.size
    fitting = max(1, min(MAX_SOLVE_BLOCK, MAX_SOLVE_BYTES // (16 * size)))
    block = problem.solver.block_size or fitting
    columns = np.empty((pixels.size, which.size), dtype=np.complex64)
    for start in range(0, which.size, block):
        sources = system.pixels[pixels[which[start : start + block]]]
        rhs = np.zeros((size, sources.size), dtype=complex)
        rhs[sources, np.arange(sources.size)] = system.weight
        solution = problem.solver.solve(matrix, rhs)
        columns[:, start : start + block] = solution[system.pixels[pixels]]
    return columns


def _scattering_matrices(wave: Wave, pixels: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return `I + G S` for each row of `pixels`, where `S = diag(signs)`."""
    slots = wave.slots[pixels]
    if (slots[signs != 0] < 0).any():
        raise ValueError("A move flips pixels that the Green's matrix does not cover.")
    blocks = wave.green[slots[:, :, np.newaxis], slots[:, np.newaxis, :]]
    if wave.updates:
        left = np.concatenate([left[slots] for left, _ in wave.updates], axis=2)
        right = np.concatenate([right[:, slots] for _, right in wave.updates], axis=0)
        blocks = blocks - left @ np.moveaxis(right, 0, 1)  # Shapes (m, q, rank), (m, rank, q).
    return np.eye(pixels.shape[1]) + blocks * signs[:, np.newaxis, :]


def predict(state: State, moves: list[np.ndarray]) -> np.ndarray:
    """Return amplitudes after each move, with shape `(num_moves, num_waves, num_amplitudes)`."""
    order = np.argsort([move.size for move in moves])  # Similar sizes need little padding.
    amplitudes = np.empty((len(moves), *state.amplitudes.shape), dtype=complex)
    for start in range(0, len(moves), PREDICTION_CHUNK):
        rows = order[start : start + PREDICTION_CHUNK]
        pixels, signs = _padded(state.mask, [moves[row] for row in rows])
        changes = [_amplitude_changes(wave, pixels, signs) for wave in state.waves]
        amplitudes[rows] = state.amplitudes + np.stack(changes, axis=1)
    return amplitudes


def _padded(mask: np.ndarray, moves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixels of each move, and their changes, which are zero for padding."""
    pixels = np.zeros((len(moves), max(move.size for move in moves)), dtype=int)
    signs = np.zeros(pixels.shape)
    for row, move in enumerate(moves):
        pixels[row, : move.size] = move
        signs[row, : move.size] = np.where(mask[move], -1.0, 1.0)
    return pixels, signs


def _amplitude_changes(wave: Wave, pixels: np.ndarray, signs: np.ndarray) -> np.ndarray:
    field = wave.field[pixels]
    if wave.green is not None:
        matrices = _scattering_matrices(wave, pixels, signs)
        field = np.linalg.solve(matrices, field[:, :, np.newaxis])[:, :, 0]
    return -np.einsum("kmq,mq->mk", wave.adjoint[:, pixels], signs * field)


def apply_move(problem: Problem, state: State, move: np.ndarray) -> State:
    """Return the predicted state after flipping the pixels in `move`, if any."""
    if not move.size:
        return state
    signs = np.where(state.mask[move], -1.0, 1.0)
    mask = refine_masks.flipped(state.mask, move)
    waves = tuple(_update(wave, mask, move, signs) for wave in state.waves)
    violations = refine_masks.updated_violations(problem.grid, state.violations, mask, move)
    return _state(problem, mask, waves, violations)


def _update(wave: Wave, mask: np.ndarray, move: np.ndarray, signs: np.ndarray) -> Wave:
    """Return `wave` after flipping `move`, which gives `mask`."""
    change = _amplitude_changes(wave, move[np.newaxis], signs[np.newaxis])[0]
    amplitudes = wave.amplitudes + change
    if wave.green is None:
        return dataclasses.replace(wave, amplitudes=amplitudes)
    inner = signs[:, np.newaxis] * np.linalg.inv(
        _scattering_matrices(wave, move[np.newaxis], signs[np.newaxis])[0]
    )
    slots = wave.slots[move]
    columns, rows = wave.green[:, slots], wave.green[slots]
    for left, right in wave.updates:
        columns = columns - left @ right[:, slots]
        rows = rows - left[slots] @ right
    columns = columns @ inner.astype(np.complex64)
    updates = (*wave.updates, (columns, rows))
    if len(updates) > MAX_UPDATES:
        updates = (_combined_update(wave, mask),)
    field, adjoint = wave.field.copy(), wave.adjoint.copy()
    covered = wave.slots >= 0
    order = wave.slots[covered]
    field[covered] -= (columns @ wave.field[move])[order]
    adjoint[:, covered] -= (wave.adjoint[:, move] @ inner @ rows)[:, order]
    return dataclasses.replace(
        wave, amplitudes=amplitudes, field=field, adjoint=adjoint, updates=updates
    )


def _combined_update(wave: Wave, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the update from `green_mask` to `mask`, whose rank is the number of changes."""
    pixels = np.flatnonzero(mask != wave.green_mask)
    slots, signs = wave.slots[pixels], np.where(mask[pixels], 1.0, -1.0)
    system = np.eye(pixels.size) + wave.green[np.ix_(slots, slots)] * signs
    inner = signs[:, np.newaxis] * np.linalg.inv(system)
    return wave.green[:, slots] @ inner.astype(np.complex64), wave.green[slots]


# ------------------------------------------------------------------------------
# Ceviche challenges.
# ------------------------------------------------------------------------------


def make_problem(
    challenge: Any,
    density: Any,
    solver: fdfd_solver.FactorizationCache,
    clean_size: int | None = None,
) -> Problem:
    """Return the binary design problem for a ceviche challenge."""
    model = challenge.component.ceviche_model
    if tuple(model.design_variable_shape) != tuple(density.shape):
        raise ValueError(f"Expected shape {model.design_variable_shape}, got {density.shape}.")
    systems = tuple(_linear_system(model, float(nm)) for nm in model.output_wavelengths)
    grid = refine_masks.make_grid(density, clean_size)
    return Problem(grid, systems, _margins(challenge, len(systems)), solver)


def _linear_system(model: Any, wavelength_nm: float) -> LinearSystem:
    """Return the FDFD system assembled by `ceviche_challenges`, exciting the first port.

    The amplitudes are those leaving each port, then that entering the first port.
    """
    omega = 2 * np.pi * units.c.to_value("nm/s") / wavelength_nm
    background = model.epsilon_r_bg()
    void = model.epsilon_r(np.zeros(model.design_variable_shape)).ravel()
    solid = model.epsilon_r(np.ones(model.design_variable_shape)).ravel()
    pixels = np.flatnonzero(solid != void)
    if pixels.size != np.prod(model.design_variable_shape):
        raise ValueError("The design variable does not map one-to-one onto simulation pixels.")
    sim = ceviche.fdfd_ez(omega, model.dl, background, [model.pml_width] * 2)
    entries, indices = sim._make_A(void)
    size = void.size

    def amplitudes(field: Any) -> Any:
        hx, hy = (h.reshape(model.shape) for h in sim._Ez_to_Hx_Hy(field))
        ez = field.reshape(model.shape)
        waves = [
            scattering.calculate_amplitudes(omega, model.dl, port, ez, hy, hx, background)
            for port in model.ports
        ]
        return npa.array([leaving for _, leaving in waves] + [waves[0][0]])

    source = model.ports[0].source_fdfd(omega, model.dl, background)
    return LinearSystem(
        void_matrix=sp.coo_matrix((entries, indices), shape=(size, size)).tocsc(),
        weight=-EPSILON_0 * omega**2 * (solid - void)[pixels[0]],
        pixels=pixels,
        source=1j * omega * source.ravel(),
        outputs=sp.csr_matrix(_matrix_of(amplitudes, size)),
    )


def _matrix_of(linear_fn: Callable[[Any], Any], size: int) -> np.ndarray:
    """Return the matrix of a linear function of a complex vector."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=size) + 1j * rng.normal(size=size)
    vjp, value = autograd.make_vjp(linear_fn)(x)
    matrix = np.stack([vjp(row) for row in np.eye(value.size, dtype=complex)])
    if not np.allclose(matrix @ x, value, rtol=1e-8, atol=1e-8 * np.abs(value).max()):
        raise RuntimeError("The mode amplitudes are not a linear function of the field.")
    return matrix


def _margins(challenge: Any, num_wavelengths: int) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function giving the terms whose minimum is `challenge.eval_metric`."""
    num_ports = len(challenge.component.ceviche_model.ports)
    lower, upper = (
        np.repeat(bound, num_wavelengths // bound.shape[0], axis=0)
        for bound in (
            np.asarray(challenge.transmission_lower_bound).reshape(-1, num_ports),
            np.asarray(challenge.transmission_upper_bound).reshape(-1, num_ports),
        )
    )

    @jax.jit
    def margins(transmission: jnp.ndarray) -> jnp.ndarray:
        distance = transmission_loss.elementwise_signed_psuedodistance_to_window(
            transmission, lower, upper
        )
        return -distance / (upper - lower)

    def batched(amplitudes: np.ndarray) -> np.ndarray:
        power = np.abs(amplitudes[..., :-1] / amplitudes[..., -1:]) ** 2
        count = len(power)
        # Few distinct sizes avoid recompiling.
        target = 1 if count == 1 else BATCH * 2 ** max(0, int(np.ceil(np.log2(count / BATCH))))
        padded = np.concatenate([power, np.repeat(power[:1], target - count, axis=0)])
        return np.asarray(margins(padded))[:count].reshape(count, -1)

    return batched


def loss(challenge: Any, state: State) -> float:
    """Return the challenge's own loss for the response of `state`."""
    amplitudes = state.amplitudes
    s_parameters = (amplitudes[:, :-1] / amplitudes[:, -1:])[:, np.newaxis, :]
    response = gym_ceviche.CevicheResponse(
        s_parameters=jnp.asarray(s_parameters),
        wavelengths_nm=jnp.asarray(challenge.component.ceviche_model.output_wavelengths),
        excite_port_idxs=jnp.asarray((0,)),
    )
    return float(challenge.loss(response))
