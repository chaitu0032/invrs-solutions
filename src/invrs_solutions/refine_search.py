"""Search over binary masks that meet the length scales, for the best worst-case margin.

The objective is the eval metric, the minimum margin over ports and wavelengths. Moves are
ranked by a smooth minimum that approaches it, and simulated designs by the metric itself.
"""

import dataclasses
import time
from collections.abc import Callable, Iterator

import numpy as np

from invrs_solutions import refine_masks, refine_waves
from invrs_solutions.refine_waves import Problem, State

# Below this number of free pixels, the Green's matrix covers all of them. For two
# wavelengths it then needs 0.8 GB at most.
MAX_FREE_PIXELS = 7000
MIN_GAIN = 1e-6  # Smaller gains may be rounding error in the predictions.
PREDICTION_TOLERANCE = 1e-3
MAX_GREEN_CHANGES = 512  # Pixels changed before the Green's matrix is computed again.
# Bounds on simulated over predicted gain, at which the trust region shrinks and grows.
SHRINK_BELOW, GROW_ABOVE = 0.25, 0.7
MAX_FRUITLESS_ROUNDS = 3


@dataclasses.dataclass(frozen=True)
class Options:
    """Settings of the discrete search.

    Attributes:
        steps: Number of random move batches tried per round, for exact predictions.
        temperature: Initial Metropolis temperature, in units of the eval metric.
        cooling: Ratio of the final and initial temperatures.
        softness: Width of the smooth minimum over the margins, at the start. It is
            cooled together with the temperature.
        penalty: Initial and final merit lost per length-scale violation, used only when
            starting from an infeasible design. It is for features of 3 pixels, and is
            divided by the relative area of larger ones, which break into more violations.
        green_pixels: Maximum number of boundary pixels which may move in one round, for
            large designs. Memory grows with its square.
        first_order: Use first-order predictions in a trust region for large designs. A
            round then takes one simulation and little more, but gains less.
        max_changed: Initial limit on changed pixels per first-order round.
        pool: Number of random moves from which each first-order round selects.
        trust_softness: Width of the smooth minimum for first-order predictions.
        max_seconds: No simulation starts after this time.
        clean_size: If given, the minimum size of all features in pixels, with no roughness
            ignored. By default, the challenge's own rule applies.
    """

    steps: int = 1500
    temperature: float = 0.03
    cooling: float = 0.01
    softness: float = 0.05
    penalty: tuple[float, float] = (0.01, 1.0)
    green_pixels: int = 4000
    first_order: bool = False
    max_changed: int = 128
    pool: int = 3000
    trust_softness: float = 0.003
    max_seconds: float = float("inf")
    clean_size: int | None = None


DEFAULT_OPTIONS = Options()


@dataclasses.dataclass(frozen=True)
class Round:
    """One simulation, compared with the prediction that led to it.

    The predicted metric is NaN for simulations that test no prediction. `changed` counts
    the pixels flipped since the best design so far, and `limit` is the trust region.
    """

    stage: str
    predicted_metric: float
    simulated_metric: float
    previous_metric: float
    changed: int
    limit: int
    violations: int
    is_best: bool
    seconds: float


Report = Callable[[Round, State], None]


class Simulator:
    """Runs simulations within a budget, reports them, and keeps the best feasible one."""

    def __init__(self, problem: Problem, budget: int, max_seconds: float, report: Report) -> None:
        self.problem = problem
        self.best: State | None = None
        self._remaining = budget
        self._report = report
        self._start = self._last = time.perf_counter()
        self._max_seconds = max_seconds

    @property
    def can_run(self) -> bool:
        return self._remaining > 0 and time.perf_counter() - self._start < self._max_seconds

    def skip(self) -> None:
        """Use up one simulation, so that rounds finding nothing are limited too."""
        self._remaining -= 1

    def __call__(
        self,
        mask: np.ndarray,
        stage: str,
        predicted: State | None = None,
        limit: int = 0,
        green_pixels: np.ndarray | None = None,
    ) -> State:
        if self._remaining < 1:
            raise RuntimeError("The simulation budget is exhausted.")
        self._remaining -= 1
        state = refine_waves.simulate(self.problem, mask, green_pixels)
        previous = self.best
        is_best = state.is_feasible and (previous is None or state.metric > previous.metric)
        self.best = state if is_best else previous
        now = time.perf_counter()
        self._report(
            Round(
                stage=stage,
                predicted_metric=float("nan") if predicted is None else predicted.metric,
                simulated_metric=state.metric,
                previous_metric=float("nan") if previous is None else previous.metric,
                changed=0 if previous is None else int((mask != previous.mask).sum()),
                limit=limit,
                violations=int(state.violations.sum()),
                is_best=is_best,
                seconds=now - self._last,
            ),
            state,
        )
        self._last = now
        return state


def optimize(
    problem: Problem,
    mask: np.ndarray,
    max_simulations: int,
    seed: int = 0,
    options: Options = DEFAULT_OPTIONS,
    report: Report = lambda result, state: None,
) -> State:
    """Return the best simulated design found from `mask` that meets the length scales.

    `report` is called after each simulation.
    """
    if max_simulations < 2:
        raise ValueError(f"`max_simulations` must be at least 2, got {max_simulations}.")
    rng = np.random.default_rng(seed)
    starts = refine_masks.feasible_masks(problem.grid, mask, rng)
    if not starts:
        raise RuntimeError("Found no design meeting the length scales near the input.")
    simulator = Simulator(problem, max_simulations, options.max_seconds, report)
    if options.first_order and not _is_small(problem):
        _optimize_first_order(simulator, mask, starts, rng, options)
    else:
        _optimize_exact(simulator, mask, starts, rng, options)
    if simulator.best is None:
        raise RuntimeError("No feasible design was simulated.")
    return simulator.best


def _is_small(problem: Problem) -> bool:
    return int(problem.grid.free.sum()) <= MAX_FREE_PIXELS


# ------------------------------------------------------------------------------
# First-order predictions in a trust region.
# ------------------------------------------------------------------------------


def _optimize_first_order(
    simulator: Simulator,
    mask: np.ndarray,
    starts: list[np.ndarray],
    rng: np.random.Generator,
    options: Options,
) -> None:
    """Improve the design by many small moves per simulation.

    The number of pixels changed is limited, and the limit follows the ratio of simulated
    to predicted gain. Progress is judged by the smooth minimum, so that gains on one of
    several equally bad margins count. The simulator keeps the best design by metric.
    """
    problem, softness = simulator.problem, options.trust_softness
    if not any(np.array_equal(mask, start) for start in starts):
        simulator(mask, "input")
    states = []
    for start in starts:
        states = [*states, simulator(start, "feasible start")] if simulator.can_run else states
    if not states:
        raise RuntimeError("The budget is too small to simulate a feasible start.")
    current = max(states, key=lambda state: state.metric)
    smallest = problem.grid.partners.shape[1]
    limit, fruitless = options.max_changed, 0
    while simulator.can_run and limit >= smallest and fruitless < MAX_FRUITLESS_ROUNDS:
        found = select_moves(problem, current, rng, limit, options.pool, softness)
        changed = int((found.mask != current.mask).sum())
        if not changed:
            fruitless += 1
            continue
        new = simulator(found.mask, "first order", found, limit)
        predicted = _merit(found, softness) - _merit(current, softness)
        ratio = (_merit(new, softness) - _merit(current, softness)) / predicted
        if ratio < SHRINK_BELOW:
            limit = min(limit, changed) // 2
        elif ratio > GROW_ABOVE and changed > limit // 2:
            limit = 2 * limit
        current, fruitless = (new if ratio > 0 else current), 0


def select_moves(
    problem: Problem,
    state: State,
    rng: np.random.Generator,
    limit: int,
    pool: int,
    softness: float,
) -> State:
    """Return the predicted state after greedily chosen moves flipping `limit` pixels at most.

    Moves are chosen by gain per pixel, from new random pools until one gives nothing.
    """
    used = 0
    while used < limit:
        moves = refine_masks.random_moves(problem.grid, state.mask, rng, pool)
        moves = [move for move in moves if move.size <= limit - used]
        new, count = _select_from(problem, state, moves, limit - used, softness)
        if not count:
            break
        state, used = new, used + count
    return state


def _select_from(
    problem: Problem, state: State, moves: list[np.ndarray], limit: int, softness: float
) -> tuple[State, int]:
    """Return the state after greedy choices from `moves`, and the number of flips."""
    if not moves:
        return state, 0
    changes = refine_waves.predict(state, moves) - state.amplitudes
    sizes = np.array([move.size for move in moves])
    usable = np.ones(len(moves), dtype=bool)
    touched = np.zeros(state.mask.size, dtype=bool)
    used = 0
    while True:
        usable &= sizes <= limit - used
        scores = soft_minimum(problem.margins(state.amplitudes + changes), softness)
        gains = np.where(usable, scores - _merit(state, softness), -np.inf)
        index = int(np.argmax(np.where(gains > 0, gains / sizes, gains)))
        if not gains[index] > MIN_GAIN:
            return state, used
        usable[index] = False
        move = moves[index]
        if touched[move].any():  # The move was made for pixels that have since flipped.
            continue
        new = refine_waves.apply_move(problem, state, move)
        if new.is_feasible:
            state, used = new, used + move.size
            touched[move] = True


# ------------------------------------------------------------------------------
# Exact predictions.
# ------------------------------------------------------------------------------


def _optimize_exact(
    simulator: Simulator,
    mask: np.ndarray,
    starts: list[np.ndarray],
    rng: np.random.Generator,
    options: Options,
) -> None:
    """Anneal with exact predictions, using one simulation to verify each round.

    In small designs all pixels may change. In large ones only those at the boundaries of
    features may, and each simulation computes the Green's matrix for the new boundaries.
    """
    problem = simulator.problem
    current = _start_exact(simulator, mask, starts, rng, options)
    while simulator.can_run:
        if current.waves[0].green is None:
            current = _with_new_pixels(simulator, current, rng, options)
            continue
        found = anneal(problem, current, rng, options).best
        if _is_small(problem):
            found = polish(problem, found, rng, options.softness * options.cooling)
        if _is_better(found, current):
            verified = _verify(simulator, found, "exact", rng, options)
            current = verified if _is_better(verified, current) else current
        elif _is_small(problem):
            simulator.skip()  # Try again, as the search is random.
        else:
            current = _with_new_pixels(simulator, current, rng, options)


def _with_new_pixels(
    simulator: Simulator, state: State, rng: np.random.Generator, options: Options
) -> State:
    pixels = _pixels_to_move(simulator.problem, state.mask, [], rng, options)
    return simulator(state.mask, "new pixels", green_pixels=pixels)


def _pixels_to_move(
    problem: Problem,
    mask: np.ndarray,
    starts: list[np.ndarray],
    rng: np.random.Generator,
    options: Options,
) -> np.ndarray:
    """Return the pixels for the Green's matrix, with those that differ in `starts`."""
    if _is_small(problem):
        return np.flatnonzero(problem.grid.free)
    extra = np.any([mask != start for start in starts], axis=0) if starts else mask & False
    return refine_masks.pixels_to_move(problem.grid, mask, extra, options.green_pixels, rng)


def _start_exact(
    simulator: Simulator,
    mask: np.ndarray,
    starts: list[np.ndarray],
    rng: np.random.Generator,
    options: Options,
) -> State:
    """Return a feasible design near `mask`, chosen by the eval metric.

    The candidates are `starts` and, if `mask` is infeasible, a search from it in which
    violations cost ever more.
    """
    problem = simulator.problem
    pixels = _pixels_to_move(problem, mask, starts, rng, options)
    base = simulator(mask, "input", green_pixels=pixels)
    if base.is_feasible:
        return base
    guided = anneal(problem, base, rng, options)
    candidates = [*starts, *refine_masks.feasible_masks(problem.grid, guided.last.mask, rng)]
    changes = [np.flatnonzero(candidate != mask) for candidate in candidates]
    states = [
        refine_waves.apply_move(problem, base, change)
        for change in changes
        if np.isin(change, pixels).all()
    ]
    states = states if guided.best is None else [*states, guided.best]
    if not states:  # The changes needed are outside the part covered by the Green's matrix.
        for start in starts:
            states = [*states, simulator(start, "feasible start")] if simulator.can_run else states
        return max(states, key=lambda state: state.metric)
    best = max(states, key=lambda state: state.metric)
    return _verify(simulator, best, "feasible start", rng, options)


def _verify(
    simulator: Simulator,
    predicted: State,
    stage: str,
    rng: np.random.Generator,
    options: Options,
) -> State:
    """Simulate a predicted state, and renew its Green's matrix if that is worthwhile.

    For a large design this moves the pixels it covers to the new boundaries. For a small
    one it is needed after many changes, which slow the updates, or if it has drifted.
    """
    problem = simulator.problem
    pixels = _pixels_to_move(problem, predicted.mask, [], rng, options)
    changes = np.count_nonzero(predicted.mask != predicted.waves[0].green_mask)
    if not _is_small(problem) or changes > MAX_GREEN_CHANGES:
        return simulator(predicted.mask, stage, predicted, green_pixels=pixels)
    simulated = simulator(predicted.mask, stage, predicted)
    is_close = np.allclose(
        simulated.margins,
        predicted.margins,
        rtol=PREDICTION_TOLERANCE,
        atol=PREDICTION_TOLERANCE,
    )
    if not is_close and simulator.can_run:
        return simulator(predicted.mask, "new Green's matrix", green_pixels=pixels)
    waves = tuple(
        dataclasses.replace(old, amplitudes=new.amplitudes, field=new.field, adjoint=new.adjoint)
        for new, old in zip(simulated.waves, predicted.waves, strict=True)
    )
    return dataclasses.replace(simulated, waves=waves)


@dataclasses.dataclass(frozen=True)
class Annealed:
    """Outcome of a search: its best feasible state, if any, and its last state."""

    best: State | None
    last: State


def anneal(problem: Problem, state: State, rng: np.random.Generator, options: Options) -> Annealed:
    """Search at random among the pixels covered by the Green's matrix of `state`."""
    grid = problem.grid
    grid = dataclasses.replace(grid, free=grid.free & (state.waves[0].slots >= 0))
    keep_feasible = state.is_feasible
    best = state if keep_feasible else None
    low, high = np.array(options.penalty) * (3 / min(grid.minimum_width, grid.minimum_spacing)) ** 2
    for step in range(options.steps):
        progress = step / max(options.steps - 1, 1)
        cooling = options.cooling**progress
        count = int(rng.integers(1, refine_waves.BATCH + 1))
        new = _try_moves(
            problem,
            state,
            refine_masks.random_moves(grid, state.mask, rng, count, state.violations),
            softness=options.softness * cooling,
            penalty=np.inf if keep_feasible else low * (high / low) ** progress,
            slack=rng.exponential(options.temperature * cooling),
        )
        state = state if new is None else new
        best = state if _is_better(state, best) else best
    return Annealed(best, state)


def polish(problem: Problem, state: State, rng: np.random.Generator, softness: float) -> State:
    """Apply improving moves until none remains at the feature boundaries."""
    best, improved = state, True
    while improved:
        improved = False
        edge = refine_masks.boundary(problem.grid, state.mask)
        moves = refine_masks.all_moves(problem.grid, state.mask, edge)
        for batch in _batches(moves, rng):  # Moves are flips, so remain usable once made.
            new = _try_moves(problem, state, batch, softness, np.inf, -MIN_GAIN)
            if new is not None:
                state, improved = new, True
                best = state if _is_better(state, best) else best
    return best


def _batches(moves: list[np.ndarray], rng: np.random.Generator) -> Iterator[list[np.ndarray]]:
    order = rng.permutation(len(moves))
    for start in range(0, len(moves), refine_waves.BATCH):
        yield [moves[k] for k in order[start : start + refine_waves.BATCH]]


def _try_moves(
    problem: Problem,
    state: State,
    moves: list[np.ndarray],
    softness: float,
    penalty: float,
    slack: float,
) -> State | None:
    """Return the state after the best move losing at most `slack`, or `None`."""
    if not moves:
        return None
    scores = soft_minimum(problem.margins(refine_waves.predict(state, moves)), softness)
    best_merit = _merit(state, softness) - _cost(penalty, state.violations) - slack
    best = None
    for index in np.argsort(-scores):
        if not scores[index] > best_merit:
            break
        mask = refine_masks.flipped(state.mask, moves[index])
        violations = refine_masks.updated_violations(
            problem.grid, state.violations, mask, moves[index]
        )
        merit = scores[index] - _cost(penalty, violations)
        if merit > best_merit:
            best_merit, best = merit, moves[index]
    return None if best is None else refine_waves.apply_move(problem, state, best)


def soft_minimum(margins: np.ndarray, softness: float) -> np.ndarray:
    """Return a smooth lower bound of the minimum over the last axis.

    It is below the minimum by at most `softness` times the logarithm of the axis length.
    """
    low = margins.min(axis=-1, keepdims=True)
    return low[..., 0] - softness * np.log(np.exp((low - margins) / softness).sum(axis=-1))


def _merit(state: State, softness: float) -> float:
    return float(soft_minimum(state.margins, softness))


def _cost(penalty: float, violations: np.ndarray) -> float:
    count = int(violations.sum())
    return penalty * count if count else 0.0


def _is_better(new: State | None, old: State | None) -> bool:
    if new is None or not new.is_feasible:
        return False
    return old is None or new.metric > old.metric
