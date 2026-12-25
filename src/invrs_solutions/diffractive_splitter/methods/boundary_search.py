"""Discrete boundary search on the exact eval metric, for feasible binary designs.

Each iteration selects brush-sized boundary shifts with a linear model of all 49 order
efficiencies, legalises the pattern, simulates it, scans the thickness, and keeps the
design if the true metric improved. The eigendecomposition depends on the pattern only,
so that one is needed per iteration, also when the Jacobian is computed.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any

import fmmax
import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.diffract import splitter_challenge
from scipy import ndimage, optimize

from invrs_solutions.diffractive_splitter import core
from invrs_solutions.diffractive_splitter.methods import legalise

Array = onp.ndarray[Any, Any]

NUM_ORDERS = splitter_challenge.SPLITTING[0] * splitter_challenge.SPLITTING[1]
BRUSH_SIZES = (10, 14, 20)
# A touch in the interior of a region makes a new minimum-size hole or pillar.
NEW_FEATURE_PIXELS = int(legalise.brush(legalise.MIN_LENGTH_PX).sum())
COARSE_OFFSETS_UM = onp.linspace(-0.016, 0.016, 9)
FINE_OFFSETS_UM = onp.linspace(-0.003, 0.003, 9)
MAX_RANKED_MOVES = 20_000
# Largest tolerated difference from the metric computed by the gym.
MODEL_TOLERANCE = 5e-3


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of the search.

    Attributes:
        budget: Initial trust region: the number of pixels changed per iteration.
        min_budget: Smallest budget.
        max_budget: Largest budget.
        move_pixels: Smallest and largest number of pixels changed by a single shift.
        max_moves: Number of disjoint shifts offered to the linear program.
        proposals: Number of legalised patterns compared with the linear model.
        min_gain: Smallest metric increase that counts, to exclude rounding noise.
        patience: Rejections in a row before larger moves and small losses are allowed.
        kick_loss: Largest metric loss, relative to the best, accepted by such a kick.
        chunk: Number of orders differentiated at a time; memory is proportional to it.
    """

    budget: int = 60
    min_budget: int = 8
    max_budget: int = 600
    move_pixels: tuple[int, int] = (2, 14)
    max_moves: int = 900
    proposals: int = 6
    min_gain: float = 2e-5
    patience: int = 5
    kick_loss: float = 0.01
    chunk: int = 4


@dataclasses.dataclass(frozen=True)
class State:
    """A simulated design.

    Attributes:
        pattern: Boolean pattern.
        thickness: Best thickness found for this pattern.
        curve: Order efficiencies for each entry in `thicknesses`, shape `(n, 49)`.
        thicknesses: Sorted thicknesses around `thickness`.
        jacobian: Derivative of the efficiencies at `thickness` with respect to each
            pixel, for a linear change of its permittivity. Shape `(49, nx, ny)`.
    """

    pattern: Array
    thickness: float
    thicknesses: Array
    curve: Array
    jacobian: Array | None = None

    @property
    def efficiency(self) -> Array:
        """The order efficiencies at the best thickness."""
        return self.curve[int(onp.argmin(abs(self.thicknesses - self.thickness)))]

    @property
    def metric(self) -> float:
        """The eval metric at the best thickness."""
        return float(eval_metric(self.efficiency))

    def predict(self, change: Array) -> Array:
        """Return the linearised metric for efficiency changes with shape `(n, 49)`."""
        return eval_metric(self.curve[:, onp.newaxis] + change).max(axis=0)


def eval_metric(efficiency: Array) -> Array:
    """Return the gym's eval metric, for orders along the last axis."""
    low, high = efficiency.min(axis=-1), efficiency.max(axis=-1)
    return efficiency.sum(axis=-1) * 2 * low / (high + low)


def metric_slopes(total: float, low: float, high: float) -> tuple[float, float, float]:
    """Return the derivatives of the metric for the total, minimum and maximum."""
    scale = 2 * total / (high + low) ** 2
    return 2 * low / (high + low), scale * high, -scale * low


class Simulator:
    """Computes order efficiencies like the gym, reusing the eigendecomposition.

    fmmax excludes changes of the tangent vector field from derivatives, so that the
    Jacobian is approximate; rejected trials correct it, see `learn_from`.

    The cap and spacer are omitted, since they are of the same material as the adjacent
    semi-infinite regions and hence have no effect.
    """

    def __init__(
        self, challenge: splitter_challenge.DiffractiveSplitterChallenge, chunk: int
    ) -> None:
        """Initialises the jitted functions."""
        component = challenge.component
        self.spec, self.expansion = component.spec, component.expansion
        self.sim_params, self.chunk = component.sim_params, chunk
        if (
            self.spec.permittivity_cap != self.spec.permittivity_ambient
            or self.spec.permittivity_spacer != self.spec.permittivity_substrate
        ):
            raise ValueError("The cap or spacer is not optically inactive")
        self.indices = jnp.asarray(
            splitter_challenge.indices_for_splitting(
                self.expansion, challenge.splitting
            )
        )
        self.solve = jax.jit(lambda density: jax.vjp(self._modes, density))
        self.scan = jax.jit(
            lambda modes, thicknesses: jax.lax.map(
                lambda thickness: self._efficiencies(modes, thickness), thicknesses
            )
        )
        self.pull_back = jax.jit(self._pull_back)

    def _eigensolve(self, permittivity: jnp.ndarray) -> fmmax.LayerSolveResult:
        """Return the modes of a layer at normal incidence."""
        params = self.sim_params
        return fmmax.eigensolve_isotropic_media(
            wavelength=jnp.asarray(params.wavelength),
            in_plane_wavevector=fmmax.plane_wave_in_plane_wavevector(
                wavelength=jnp.asarray(params.wavelength),
                polar_angle=jnp.asarray(params.polar_angle),
                azimuthal_angle=jnp.asarray(params.azimuthal_angle),
                permittivity=jnp.asarray(self.spec.permittivity_substrate),
            ),
            primitive_lattice_vectors=fmmax.LatticeVectors(
                u=self.spec.period_x * fmmax.X, v=self.spec.period_y * fmmax.Y
            ),
            permittivity=permittivity,
            expansion=self.expansion,
            formulation=params.formulation,
        )

    def _modes(self, density: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
        """Return the grating modes: eigenvalues, eigenvectors, omega-script-k."""
        solid = jnp.asarray(self.spec.permittivity_grating)
        void = jnp.asarray(self.spec.permittivity_encapsulation)
        # Linear in the permittivity, so that the derivative suits complete flips. The
        # gym interpolates the index, which is equivalent for binary densities.
        result = self._eigensolve(void + density * (solid - void))
        return result.eigenvalues, result.eigenvectors, result.omega_script_k_matrix

    def _efficiencies(
        self, modes: tuple[jnp.ndarray, ...], thickness: jnp.ndarray
    ) -> jnp.ndarray:
        """Return the 49 target efficiencies, following `common.grating_efficiency`."""
        ambient, substrate = (
            self._eigensolve(jnp.full((1, 1), permittivity))
            for permittivity in (
                self.spec.permittivity_ambient,
                self.spec.permittivity_substrate,
            )
        )
        # The scattering matrix depends on these three attributes of a layer only.
        grating = dataclasses.replace(
            ambient,
            eigenvalues=modes[0],
            eigenvectors=modes[1],
            omega_script_k_matrix=modes[2],
        )
        zero = jnp.zeros_like(thickness)
        s_matrix = fmmax.stack_s_matrix(
            [ambient, grating, substrate], [zero, thickness, zero]
        )
        num = self.expansion.num_terms
        incident = jnp.zeros((2 * num, 1), dtype=complex).at[0, 0].set(1.0)
        _, incident_flux = fmmax.amplitude_poynting_flux(
            s_matrix.s12 @ incident, incident, substrate
        )
        transmitted = s_matrix.s22 @ incident
        _, flux = fmmax.amplitude_poynting_flux(
            jnp.zeros_like(transmitted), transmitted, ambient
        )
        flux = (flux[:num, 0] + flux[num:, 0]) / jnp.sum(incident_flux)
        return flux[self.indices]

    def _pull_back(
        self, modes_vjp: Any, modes: tuple[jnp.ndarray, ...], thickness: jnp.ndarray
    ) -> jnp.ndarray:
        """Return the Jacobian of all orders for the density, a few at a time."""
        efficiency, vjp = jax.vjp(lambda m: self._efficiencies(m, thickness), modes)
        return jax.lax.map(
            lambda cotangent: modes_vjp(vjp(cotangent)[0])[0],
            jnp.eye(NUM_ORDERS, dtype=efficiency.dtype),
            batch_size=self.chunk,
        )

    def simulate(
        self,
        pattern: Array,
        thickness: float,
        bounds: tuple[float, float],
        jacobian_above: float,
    ) -> State:
        """Simulate a pattern and optimise its thickness.

        Args:
            pattern: The boolean pattern.
            thickness: Centre of the thickness scan, which is always included.
            bounds: Smallest and largest allowed thickness.
            jacobian_above: Computes the Jacobian if the metric exceeds this value.
        """
        dtype = jnp.zeros(()).dtype
        modes, modes_vjp = self.solve(jnp.asarray(pattern, dtype))
        thicknesses, curve = onp.zeros(0), onp.zeros((0, NUM_ORDERS))
        for offsets in (COARSE_OFFSETS_UM, FINE_OFFSETS_UM):
            new = onp.clip(thickness + offsets, *bounds)
            efficiency = onp.asarray(self.scan(modes, jnp.asarray(new, dtype)))
            if not onp.isfinite(efficiency).all():
                raise FloatingPointError("The simulation returned non-finite values")
            thicknesses = onp.concatenate([thicknesses, new])
            curve = onp.concatenate([curve, efficiency.astype(float)])
            thickness = float(thicknesses[int(onp.argmax(eval_metric(curve)))])
        order = onp.argsort(thicknesses)
        state = State(pattern, thickness, thicknesses[order], curve[order])
        if state.metric <= jacobian_above:
            return state
        jacobian = self.pull_back(modes_vjp, modes, jnp.asarray(thickness, dtype))
        return dataclasses.replace(state, jacobian=onp.asarray(jacobian, dtype=float))


@dataclasses.dataclass(frozen=True)
class Moves:
    """Boundary shifts: the painted phase, brush, pixels changed, and linear effect."""

    phase: Array
    size: Array
    corner: Array
    pixels: Array
    effect: Array  # Shape `(n, 49)`.

    def take(self, index: Array) -> "Moves":
        """Return a subset of the moves."""
        return Moves(*(getattr(self, f.name)[index] for f in dataclasses.fields(self)))

    def apply(self, pattern: Array, chosen: Array) -> Array:
        """Return the pattern after painting the chosen brush touches."""
        result = pattern.copy()
        for i in chosen:
            index = legalise.brush_indices(
                self.corner[i], int(self.size[i]), result.shape
            )
            result[index] = self.phase[i]
        return result


def list_moves(state: State, pixels: tuple[int, int]) -> Moves:
    """Return all brush touches that change a number of pixels in the given range."""
    parts = []
    for phase in (True, False):
        sign = 1 if phase else -1
        change = sign * state.jacobian * (state.pattern != phase)
        for size in BRUSH_SIZES:
            corners, counts = legalise.brush_moves(state.pattern, phase, size, pixels)
            effect = legalise.brush_sum(change, size)[:, corners[:, 0], corners[:, 1]]
            fill = onp.full(len(corners), phase), onp.full(len(corners), size)
            parts.append((*fill, corners, counts, effect.T))
    return Moves(*(onp.concatenate(arrays) for arrays in zip(*parts, strict=True)))


def select_disjoint(state: State, moves: Moves, order: Array, limit: int) -> Array:
    """Return moves, by priority, that do not change a pixel more than once.

    Their linear effects then add up exactly.
    """
    used = onp.zeros(state.pattern.shape, dtype=bool)
    selected: list[int] = []
    for i in order:
        rows, columns = legalise.brush_indices(
            moves.corner[i], int(moves.size[i]), used.shape
        )
        changed = state.pattern[rows, columns] != moves.phase[i]
        rows, columns = rows[changed], columns[changed]
        if not used[rows, columns].any():
            used[rows, columns] = True
            selected.append(int(i))
            if len(selected) == limit:
                break
    return onp.asarray(selected, dtype=int)


def order_prices(efficiency: Array, sharpness: float = 50.0) -> Array:
    """Return the gradient of a smoothed metric with respect to each order."""
    log = sharpness * onp.log(onp.maximum(efficiency, 1e-9))
    high, low = onp.exp(log - log.max()), onp.exp(log.min() - log)
    slopes = metric_slopes(efficiency.sum(), efficiency.min(), efficiency.max())
    return slopes[0] + slopes[1] * low / low.sum() + slopes[2] * high / high.sum()


def solve_program(state: State, moves: Moves, budget: int) -> tuple[Array, Array]:
    """Maximise the linearised metric over fractional moves.

    The variables are the moves and the smallest and largest efficiency. The thickness
    is left to the later steps, which use the scanned curve.

    Returns:
        The fraction of each move, and the value of each order's efficiency.
    """
    scale = NUM_ORDERS  # Makes the efficiencies of order one.
    base, effect = scale * state.efficiency, scale * moves.effect.T
    slopes = metric_slopes(base.sum(), base.min(), base.max())
    ones, zeros = onp.ones((NUM_ORDERS, 1)), onp.zeros((NUM_ORDERS, 1))
    pixels = onp.concatenate([moves.pixels, [0, 0]])[onp.newaxis]
    objective = slopes[0] * effect.sum(axis=0) - 1e-6 * moves.pixels
    result = optimize.linprog(
        c=-onp.concatenate([objective, slopes[1:]]),
        A_ub=onp.block([[-effect, ones, zeros], [effect, zeros, -ones], [pixels]]),
        b_ub=onp.concatenate([base, -base, [budget]]),
        bounds=[(0, 1)] * len(moves.pixels) + [(0, None)] * 2,
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(f"The linear program failed: {result.message}")
    duals = result.ineqlin.marginals
    prices = slopes[0] - duals[:NUM_ORDERS] + duals[NUM_ORDERS : 2 * NUM_ORDERS]
    return result.x[:-2], prices


def round_moves(
    state: State, moves: Moves, start: Array, budget: int, max_steps: int = 80
) -> Array:
    """Return a mask of whole moves, improved by toggling and swapping single moves.

    This uses the nonlinear metric of the linearised efficiencies.
    """
    chosen = start & (onp.cumsum(moves.pixels * start) <= budget)
    for _ in range(max_steps):
        sign = onp.where(chosen, -1, 1)
        toggles = sign[:, onp.newaxis] * moves.effect
        base = moves.effect[chosen].sum(axis=0)
        pixels = moves.pixels[chosen].sum() + sign * moves.pixels
        threshold = float(state.predict(base[onp.newaxis])[0]) + 1e-7
        values = onp.where(pixels <= budget, state.predict(base + toggles), 0)
        flips = [int(onp.argmax(values))]
        if values.max() <= threshold:
            removed = onp.flatnonzero(chosen)
            if len(removed) == 0:
                break
            change = base + toggles[removed][:, onp.newaxis] + toggles
            values = eval_metric(state.efficiency + change)
            pixels = pixels[removed][:, onp.newaxis] + moves.pixels
            values = onp.where((pixels <= budget) & ~chosen, values, 0)
            if values.max() <= threshold:
                break
            i, j = onp.unravel_index(int(onp.argmax(values)), values.shape)
            flips = [int(removed[i]), int(j)]
        chosen[flips] = ~chosen[flips]
    return chosen


def propose(
    state: State,
    settings: Settings,
    budget: int,
    bold: bool,
    tabu: frozenset[bytes],
    rng: onp.random.Generator,
) -> tuple[Array, float] | None:
    """Return the feasible new pattern with the best predicted metric, if any."""
    low, high = settings.move_pixels
    moves = list_moves(state, (low, NEW_FEATURE_PIXELS if bold else min(high, budget)))
    blocked = onp.zeros(len(moves.pixels), dtype=bool)
    prices = order_prices(state.efficiency)
    sensitivity = abs(onp.tensordot(prices, state.jacobian, axes=1))
    best: tuple[Array, float] | None = None
    for _ in range(settings.proposals):
        value = moves.effect @ prices / moves.pixels
        jitter = onp.exp(0.3 * rng.standard_normal(len(value)))
        order = onp.argsort(-onp.where(blocked, -onp.inf, value * jitter))
        order = order[: min(len(order) - int(blocked.sum()), MAX_RANKED_MOVES)]
        subset = select_disjoint(state, moves, order, settings.max_moves)
        if len(subset) == 0:
            return best
        offered = moves.take(subset)
        fraction, prices = solve_program(state, offered, budget)
        # Moves that are infeasible on their own would be undone by the legaliser.
        keep = onp.ones(len(subset), dtype=bool)
        for i in onp.flatnonzero(fraction > 1e-3):
            single = offered.apply(state.pattern, onp.asarray([i]))
            keep[i] = legalise.count_violations(single) == 0
        blocked[subset[~keep]] = True
        # Rounding considers the program's choice and other valuable moves.
        ranking = onp.argsort(-(fraction * 1e6 + offered.effect @ prices))
        pool = ranking[keep[ranking]][:200]
        offered, fraction = offered.take(pool), fraction[pool]
        chosen = round_moves(
            state, offered, fraction > rng.uniform(0.3, 0.9, len(pool)), budget
        )
        pattern = offered.apply(state.pattern, onp.flatnonzero(chosen))
        result = legalise.legalise(
            pattern,
            weight=sensitivity,
            seed=int(rng.integers(2**31)),
            max_seconds=2.0,
            blurs=(0.0,),
        )
        if result.pattern is None or design_key(result.pattern) in tabu:
            continue
        predicted = predict_pattern(state, result.pattern)
        if best is None or predicted > best[1]:
            best = result.pattern, predicted
    return best


def predict_pattern(state: State, pattern: Array) -> float:
    """Return the metric of `pattern` predicted by the linear model."""
    change = pattern.astype(float) - state.pattern
    effect = onp.tensordot(state.jacobian, change, axes=2)
    return float(state.predict(effect[onp.newaxis])[0])


def design_key(pattern: Array) -> bytes:
    """Return a compact identifier of a pattern."""
    return onp.packbits(pattern).tobytes()


def learn_from(state: State, trial: State) -> State:
    """Return `state` with its Jacobian corrected to reproduce a rejected trial.

    This is Broyden's update, spread over nearby pixels since the fields are smooth.
    """
    change = trial.pattern.astype(float) - state.pattern
    at_thickness = [
        onp.interp(state.thickness, trial.thicknesses, order) for order in trial.curve.T
    ]
    error = onp.asarray(at_thickness) - state.efficiency
    error = error - onp.tensordot(state.jacobian, change, axes=2)
    spread = ndimage.gaussian_filter(change, 1.5, mode="wrap")
    update = onp.multiply.outer(error, spread) / (spread * change).sum()
    return dataclasses.replace(state, jacobian=state.jacobian + update)


def summarise(state: State) -> dict[str, float]:
    """Return the json-compatible metrics of a design."""
    low, high = state.efficiency.min(), state.efficiency.max()
    return {
        "metric": state.metric,
        "total_efficiency": float(state.efficiency.sum()),
        "uniformity_error": float((high - low) / (high + low)),
        "thickness_um": state.thickness,
    }


def adapt_budget(settings: Settings, budget: int, gain: float, expected: float) -> int:
    """Return the next trust region, given the actual and the predicted gain."""
    ratio = gain / max(expected, 1e-9)
    factor = 0.5 if gain <= 0 else 0.7 if ratio < 0.25 else 1.5 if ratio > 0.6 else 1.0
    return int(onp.clip(budget * factor, settings.min_budget, settings.max_budget))


class Search:
    """Trust-region search with a tabu list, and kicks when it is stuck."""

    def __init__(
        self,
        simulator: Simulator,
        state: State,
        settings: Settings,
        bounds: tuple[float, float],
        seed: int,
    ) -> None:
        """Starts the search from a feasible `state` that includes its Jacobian."""
        self.simulator, self.settings = simulator, settings
        self.bounds, self.seed = bounds, seed
        self.best = self.current = state
        self.budget, self.failures, self.kicked_at = settings.budget, 0, 0
        self.tabu = frozenset({design_key(state.pattern)})

    def restart_from_best(self) -> None:
        """Returns to the best design, with the initial trust region."""
        self.current = self.best
        self.budget, self.failures = self.settings.budget, 0

    def step(self, iteration: int) -> dict[str, Any]:
        """Run one iteration, and return its log entry."""
        settings, current = self.settings, self.current
        bold = self.failures >= settings.patience
        budget = max(self.budget, 2 * NEW_FEATURE_PIXELS) if bold else self.budget
        rng = onp.random.default_rng([self.seed, iteration])
        entry: dict[str, Any] = {"iteration": iteration, "budget": budget, "bold": bold}
        proposal = propose(current, settings, budget, bold, self.tabu, rng)
        if proposal is None:
            # Small budgets may leave nothing new to try.
            self.failures += 1
            self.budget = min(2 * self.budget, settings.max_budget)
            entry = {**entry, "outcome": "no proposal", "changed_pixels": 0}
        else:
            pattern, predicted = proposal
            floor = current.metric + settings.min_gain
            if bold:
                floor = min(floor, self.best.metric - settings.kick_loss)
            trial = self.simulator.simulate(
                pattern, current.thickness, self.bounds, jacobian_above=floor
            )
            self.tabu = self.tabu | {design_key(pattern)}
            outcome = self._update(trial, predicted, bold, iteration)
            entry = {
                **entry,
                "outcome": outcome,
                "changed_pixels": int((pattern != current.pattern).sum()),
                "predicted_metric": predicted,
                "trial": summarise(trial),
            }
        exhausted = self.failures >= 2 * settings.patience
        lost = iteration - self.kicked_at >= 4 * settings.patience
        if exhausted or (lost and self.current is not self.best):
            self.restart_from_best()
        return {**entry, **summarise(self.best)}

    def _update(
        self, trial: State, predicted: float, bold: bool, iteration: int
    ) -> str:
        """Accept or reject the simulated `trial`, and return the outcome."""
        current = self.current
        if not bold:
            gain, expected = trial.metric - current.metric, predicted - current.metric
            self.budget = adapt_budget(self.settings, self.budget, gain, expected)
        if trial.jacobian is None:
            self.failures += 1
            self.current = learn_from(current, trial)
            if current is self.best:
                self.best = self.current
            return "rejected"
        self.current, self.failures = trial, 0
        if bold:
            self.budget, self.kicked_at = self.settings.budget, iteration
        if trial.metric > self.best.metric + self.settings.min_gain:
            self.best = trial
            return "improved"
        return "accepted"


def to_params(template: core.Params, state: State) -> core.Params:
    """Return `template` with the pattern and thickness of `state`."""
    density = template[core.DENSITY]
    thickness = template[core.THICKNESS_GRATING]
    values = onp.where(state.pattern, density.upper_bound, density.lower_bound)
    return {
        **template,
        core.DENSITY: dataclasses.replace(
            density, array=jnp.asarray(values, density.array.dtype)
        ),
        core.THICKNESS_GRATING: dataclasses.replace(
            thickness, array=jnp.full_like(thickness.array, state.thickness)
        ),
    }


def save(
    out: pathlib.Path, template: core.Params, state: State, log: dict[str, Any]
) -> None:
    """Write the best design and the log, replacing each file atomically."""
    if not legalise.is_feasible(state.pattern):
        raise RuntimeError("Refusing to save an infeasible design")
    core.save_params(out / "best_feasible.tmp", to_params(template, state))
    (out / "best_feasible.tmp").replace(out / "best_feasible.json")
    (out / "log.tmp").write_text(json.dumps(log, indent=1))
    (out / "log.tmp").replace(out / "log.json")


def prepare(
    simulator: Simulator, params: core.Params, bounds: tuple[float, float]
) -> tuple[State, dict[str, Any]]:
    """Simulate the initial design, after legalising it if it is infeasible."""
    density = params[core.DENSITY]
    span = density.upper_bound - density.lower_bound
    values = onp.asarray(density.array, dtype=float) - density.lower_bound
    values = onp.clip(values / span, 0, 1)
    pattern = values >= 0.5
    thickness = float(params[core.THICKNESS_GRATING].array)
    state = simulator.simulate(pattern, thickness, bounds, jacobian_above=-1.0)
    entry = {"iteration": 0, "outcome": "initial", "changed_pixels": 0}
    if legalise.is_feasible(pattern):
        return state, {**entry, **summarise(state)}
    prices = order_prices(state.efficiency)
    sensitivity = abs(onp.tensordot(prices, state.jacobian, axes=1))
    attempts = [
        legalise.legalise(values, weight, seed=seed, max_seconds=10.0)
        for seed in range(4)
        for weight in (None, sensitivity)
    ]
    patterns = [a.pattern for a in attempts if a.pattern is not None]
    if not patterns:
        raise SystemExit("FAILED: the initial design could not be legalised")
    best = max(patterns, key=lambda candidate: predict_pattern(state, candidate))
    legal = simulator.simulate(best, state.thickness, bounds, jacobian_above=-1.0)
    entry = {
        **entry,
        "outcome": "legalised",
        "changed_pixels": int((best != pattern).sum()),
        "metric_before_legalising": state.metric,
    }
    return legal, {**entry, **summarise(legal)}


def print_entry(entry: dict[str, Any]) -> None:
    """Print one line for a log entry."""
    trial = entry.get("trial", entry)
    print(
        f"{entry['iteration']:4d} {entry['outcome']:11s} best={entry['metric']:.5f} "
        f"trial={trial['metric']:.5f} predicted={entry.get('predicted_metric', 0):.5f} "
        f"T={trial['total_efficiency']:.4f} U={trial['uniformity_error']:.4f} "
        f"h={trial['thickness_um']:.4f} changed={entry['changed_pixels']} "
        f"budget={entry.get('budget', 0)} scale={entry['length_scale']} "
        f"{entry['seconds']:.1f}s",
        flush=True,
    )


def run(
    init: pathlib.Path,
    out: pathlib.Path,
    num_terms: int,
    iterations: int,
    max_seconds: float = float("inf"),
    seed: int = 0,
    settings: Settings = Settings(),
) -> dict[str, Any]:
    """Run or resume a search until `iterations` in total, and return its log."""
    start = time.monotonic()
    x64 = bool(jax.config.read("jax_enable_x64"))
    log: dict[str, Any] = {
        "init": str(init),
        "num_terms": num_terms,
        "x64": x64,
        "seed": seed,
        "settings": dataclasses.asdict(settings),
        "history": [],
    }
    if (out / "log.json").exists() and (out / "best_feasible.json").exists():
        previous = json.loads((out / "log.json").read_text())
        if (previous["num_terms"], previous["x64"]) != (num_terms, x64):
            raise ValueError(f"{out} has a run with another accuracy; use a new folder")
        log = {**log, "init": previous["init"], "history": previous["history"]}
        init = out / "best_feasible.json"
        print(f"Resuming after {len(log['history']) - 1} iterations", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    params = core.load_params(init)
    grating = params[core.THICKNESS_GRATING]
    bounds = (float(grating.lower_bound), float(grating.upper_bound))
    challenge = core.make_challenge(num_terms)
    simulator = Simulator(challenge, settings.chunk)
    state, first = prepare(simulator, params, bounds)

    gym_metric_fn = jax.jit(
        lambda p: challenge.eval_metric(challenge.component.response(p)[0])
    )
    gym_metric = float(gym_metric_fn(to_params(params, state)))
    print(
        f"Metric {state.metric:.6f}, according to the gym {gym_metric:.6f}", flush=True
    )
    if not abs(gym_metric - state.metric) < MODEL_TOLERANCE:
        raise RuntimeError("The simulator does not reproduce the gym's eval metric")

    def record(entry: dict[str, Any], best: State, began: float) -> None:
        scale = legalise.length_scale(best.pattern)
        entry = {**entry, "length_scale": scale, "seconds": time.monotonic() - began}
        log["history"] = [*log["history"], entry]
        save(out, params, best, log)
        print_entry(entry)

    if not log["history"]:
        record(first, state, start)
    search = Search(simulator, state, settings, bounds, seed)
    for iteration in range(len(log["history"]), iterations + 1):
        began = time.monotonic()
        if began - start > max_seconds:
            print("Time limit reached", flush=True)
            break
        entry = search.step(iteration)
        record(entry, search.best, began)
    log["gym_metric"] = float(gym_metric_fn(to_params(params, search.best)))
    save(out, params, search.best, log)
    print(f"Best: {search.best.metric:.6f}, gym: {log['gym_metric']:.6f}", flush=True)
    return log


def main() -> None:
    """Parses the arguments, and runs the search."""
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--num-terms", type=int, default=core.DEFAULT_NUM_TERMS)
    parser.add_argument("--iterations", type=int, default=100, help="In total.")
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--x64", action="store_true")
    parser.add_argument("--budget", type=int, default=defaults.budget)
    parser.add_argument("--proposals", type=int, default=defaults.proposals)
    parser.add_argument("--chunk", type=int, default=defaults.chunk)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.x64)
    settings = dataclasses.replace(
        defaults, budget=args.budget, proposals=args.proposals, chunk=args.chunk
    )
    run(
        init=args.init,
        out=args.out,
        num_terms=args.num_terms,
        iterations=args.iterations,
        max_seconds=args.max_seconds,
        seed=args.seed,
        settings=settings,
    )


if __name__ == "__main__":
    main()
