"""Global search over symmetric shapes with CMA-ES, then successive halving.

Shapes are a central island, two rings that can break into arcs or corner pieces,
round holes, and a few smooth Fourier modes. All have the challenge's four-way
symmetry. Each trial costs one forward simulation, with no gradient. The search saves
its state after every generation and continues from it.
"""

import dataclasses
import json
import math
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from totypes import types

from invrs_solutions.photon_extractor import guard, optimize, problem

STAGE_NAME = "cma"
FAILED_LOSS = 1e6
BOUND_PENALTY = 5.0
MAX_MODE = 3

# Name, low and high. Lengths are in micrometres; `a4` and `a8` are relative
# modulations by cos(4 theta) and cos(8 theta). A ring whose width falls below zero
# at some angles breaks into separate pieces.
SHAPE_BOUNDS: tuple[tuple[str, float, float], ...] = (
    ("island_radius", 0.10, 0.45),
    ("island_a4", -0.35, 0.35),
    ("island_a8", -0.20, 0.20),
    ("ring1_radius", 0.30, 0.75),
    ("ring1_a4", -0.25, 0.25),
    ("ring1_width", -0.05, 0.25),
    ("ring1_width_a4", -0.20, 0.20),
    ("ring2_radius", 0.55, 1.05),
    ("ring2_a4", -0.25, 0.25),
    ("ring2_width", -0.05, 0.25),
    ("ring2_width_a4", -0.20, 0.20),
    ("axis_hole_distance", 0.08, 0.70),
    ("axis_hole_radius", -0.06, 0.10),
    ("diagonal_hole_distance", 0.08, 0.95),
    ("diagonal_hole_radius", -0.06, 0.10),
)
MODES: tuple[tuple[int, int], ...] = tuple(
    (m, n) for m in range(MAX_MODE + 1) for n in range(m, MAX_MODE + 1) if m + n
)
MODE_AMPLITUDE_UM = 0.04
DIMENSION = len(SHAPE_BOUNDS) + len(MODES)


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One evaluated shape; `vector` is scaled to the unit box."""

    vector: tuple[float, ...]
    loss: float
    eval_metric: float


@dataclasses.dataclass(frozen=True)
class SearchResult:
    """The run in the shared format, with its best distinct designs, best first."""

    run: optimize.RunResult
    candidates: tuple[Candidate, ...]
    designs: tuple[types.Density2DArray, ...]


# ---------------------------------------------------------------------------
# Shapes.
# ---------------------------------------------------------------------------


def _level_set(vector: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return a level set in micrometres, positive in solid, for a unit-box vector."""
    unit = np.clip(vector, 0.0, 1.0)
    p = {
        name: low + (high - low) * value
        for (name, low, high), value in zip(SHAPE_BOUNDS, unit, strict=False)
    }
    # Folding the plane into one octant makes the symmetry exact, and lets one hole
    # stand for all its images.
    along, across = np.maximum(abs(x), abs(y)), np.minimum(abs(x), abs(y))
    radius, angle = np.hypot(along, across), np.arctan2(across, along)
    c4, c8 = np.cos(4 * angle), np.cos(8 * angle)

    island = (
        p["island_radius"] * (1 + p["island_a4"] * c4 + p["island_a8"] * c8) - radius
    )

    def ring(name: str) -> np.ndarray:
        centre = p[f"{name}_radius"] * (1 + p[f"{name}_a4"] * c4)
        width = p[f"{name}_width"] + p[f"{name}_width_a4"] * c4
        return width / 2 - np.abs(radius - centre)

    axis_hole = p["axis_hole_radius"] - np.hypot(
        along - p["axis_hole_distance"], across
    )
    offset = p["diagonal_hole_distance"] / math.sqrt(2)
    diagonal_hole = p["diagonal_hole_radius"] - np.hypot(
        along - offset, across - offset
    )

    solid = np.maximum.reduce([island, ring("ring1"), ring("ring2")])
    solid = np.minimum.reduce([solid, -axis_hole, -diagonal_hole])

    half = np.max(np.abs(x))
    amplitudes = (2 * unit[len(SHAPE_BOUNDS) :] - 1) * MODE_AMPLITUDE_UM
    for amplitude, (m, n) in zip(amplitudes, MODES, strict=True):
        kx, ky = np.pi * x / half, np.pi * y / half
        mode = np.cos(m * kx) * np.cos(n * ky) + np.cos(n * kx) * np.cos(m * ky)
        solid = solid + amplitude * mode / 2
    return solid


def _clean(solid: np.ndarray, feature_px: int) -> np.ndarray:
    """Remove gaps, then pieces, that are narrower than the minimum feature."""
    size = feature_px | 1  # An odd brush has a centre pixel, which keeps symmetry.
    centres = np.arange(size) - size // 2
    disc = centres[:, None] ** 2 + centres[None, :] ** 2 < (size / 2) ** 2
    padded = np.pad(solid, size)
    closed = np.asarray(ndimage.binary_closing(padded, disc))
    inner = slice(size, -size)
    kept = np.zeros_like(padded)
    kept[inner, inner] = closed[inner, inner]
    return np.asarray(ndimage.binary_opening(kept, disc))[inner, inner]


def decode(
    vector: Sequence[float] | np.ndarray, challenge: Any
) -> types.Density2DArray:
    """Return the binary design for a unit-box vector on the challenge's grid."""
    if len(vector) != DIMENSION:
        raise ValueError(f"Expected {DIMENSION} values, got {len(vector)}.")
    seed = challenge.component.seed_density
    grid_um = challenge.component.spec.grid_spacing
    free = np.flatnonzero((~np.asarray(seed.fixed_void)).any(axis=1))
    centres = (free + 0.5 - seed.array.shape[0] / 2) * grid_um
    x, y = np.meshgrid(centres, centres, indexing="ij")
    solid = _level_set(np.asarray(vector, float), x, y) > 0
    feature = max(seed.minimum_width, seed.minimum_spacing)
    array = np.zeros(seed.array.shape, np.float32)
    array[np.ix_(free, free)] = _clean(solid, feature)
    return dataclasses.replace(seed, array=jnp.asarray(array))


# ---------------------------------------------------------------------------
# CMA-ES (Hansen, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772).
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CmaState:
    """Search distribution after `generation` updates since restart `restart`."""

    mean: np.ndarray
    sigma: float
    covariance: np.ndarray
    path_sigma: np.ndarray
    path_covariance: np.ndarray
    generation: int
    restart: int


@dataclasses.dataclass(frozen=True)
class CmaConstants:
    """Strategy constants derived from the dimension and population size."""

    weights: np.ndarray
    mu_eff: float
    c_sigma: float
    d_sigma: float
    c_c: float
    c_1: float
    c_mu: float
    chi: float


def cma_constants(n: int, population: int) -> CmaConstants:
    """Return the tutorial's default constants, using positive weights only."""
    parents = population // 2
    raw = np.log((population + 1) / 2) - np.log(np.arange(1, parents + 1))
    weights = raw / raw.sum()
    mu_eff = float(1 / np.sum(weights**2))
    c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
    c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
    c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
    return CmaConstants(
        weights=weights,
        mu_eff=mu_eff,
        c_sigma=c_sigma,
        d_sigma=1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma,
        c_c=(4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n),
        c_1=c_1,
        c_mu=c_mu,
        chi=math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2)),
    )


def cma_start(seed: int, restart: int, sigma: float) -> CmaState:
    """Return a fresh distribution with a random mean away from the bounds."""
    rng = np.random.default_rng([seed, restart])
    return CmaState(
        mean=rng.uniform(0.25, 0.75, DIMENSION),
        sigma=sigma,
        covariance=np.eye(DIMENSION),
        path_sigma=np.zeros(DIMENSION),
        path_covariance=np.zeros(DIMENSION),
        generation=0,
        restart=restart,
    )


def cma_ask(state: CmaState, seed: int, population: int) -> np.ndarray:
    """Sample one generation; the same state and seed always give the same samples."""
    rng = np.random.default_rng([seed, state.restart, state.generation, 1])
    values, vectors = np.linalg.eigh(state.covariance)
    scales = np.sqrt(np.clip(values, 1e-20, None))
    normal = rng.standard_normal((population, DIMENSION))
    return state.mean + state.sigma * (normal * scales) @ vectors.T


def cma_tell(
    state: CmaState, samples: np.ndarray, losses: np.ndarray, k: CmaConstants
) -> CmaState:
    """Return the distribution updated by the generation's ranked samples."""
    chosen = samples[np.argsort(losses, kind="stable")[: len(k.weights)]]
    steps = (chosen - state.mean) / state.sigma
    shift = k.weights @ steps
    values, vectors = np.linalg.eigh(state.covariance)
    inverse_root = (vectors / np.sqrt(np.clip(values, 1e-20, None))) @ vectors.T
    path_sigma = (1 - k.c_sigma) * state.path_sigma + math.sqrt(
        k.c_sigma * (2 - k.c_sigma) * k.mu_eff
    ) * (inverse_root @ shift)
    length = float(np.linalg.norm(path_sigma))
    settled = math.sqrt(1 - (1 - k.c_sigma) ** (2 * (state.generation + 1)))
    moving = length / settled < (1.4 + 2 / (DIMENSION + 1)) * k.chi
    path_covariance = (1 - k.c_c) * state.path_covariance + moving * math.sqrt(
        k.c_c * (2 - k.c_c) * k.mu_eff
    ) * shift
    lost = 0.0 if moving else k.c_1 * k.c_c * (2 - k.c_c)
    covariance = (
        (1 - k.c_1 - k.c_mu + lost) * state.covariance
        + k.c_1 * np.outer(path_covariance, path_covariance)
        + k.c_mu * (steps.T * k.weights) @ steps
    )
    growth = math.exp((k.c_sigma / k.d_sigma) * (length / k.chi - 1))
    return CmaState(
        mean=state.mean + state.sigma * shift,
        sigma=min(state.sigma * growth, 1.0),
        covariance=(covariance + covariance.T) / 2,
        path_sigma=path_sigma,
        path_covariance=path_covariance,
        generation=state.generation + 1,
        restart=state.restart,
    )


# ---------------------------------------------------------------------------
# Search.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SearchOptions:
    """Settings of the search.

    `state_path` makes the search resumable. `evaluate` maps a density to
    `(loss, eval_metric)` and replaces the default simulation, for example with a
    faster one.
    """

    population: int = 16
    sigma: float = 0.2
    minimum_sigma: float = 0.01
    stall_generations: int = 25
    top: int = 8
    minimum_difference: float = 0.15
    state_path: pathlib.Path | None = None
    evaluate: Callable[[types.Density2DArray], tuple[Any, Any]] | None = None


@dataclasses.dataclass(frozen=True)
class Progress:
    """Everything needed to continue a search."""

    cma: CmaState
    archive: tuple[Candidate, ...] = ()
    history: tuple[dict[str, Any], ...] = ()
    seconds: float = 0.0


def evaluator(challenge: Any) -> Callable[[types.Density2DArray], tuple[Any, Any]]:
    """Return a jitted forward-only `(loss, eval_metric)` function."""

    @jax.jit
    def evaluate(params: types.Density2DArray) -> tuple[jax.Array, jax.Array]:
        response, _ = challenge.component.response(params)
        return challenge.loss(response), challenge.eval_metric(response)

    return evaluate


def _fingerprint(challenge: Any, seed: int, options: SearchOptions) -> dict[str, Any]:
    """Return the settings that a saved state must share to be continued."""
    return {
        "seed": seed,
        "dimension": DIMENSION,
        "population": options.population,
        "num_terms": int(challenge.component.expansion.num_terms),
        "grid_um": float(challenge.component.spec.grid_spacing),
    }


def _save(path: pathlib.Path, progress: Progress, fingerprint: dict[str, Any]) -> None:
    """Write the state through a temporary file, so a crash cannot corrupt it."""
    cma = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in dataclasses.asdict(progress.cma).items()
    }
    record = {
        "fingerprint": fingerprint,
        "cma": cma,
        "archive": [dataclasses.asdict(c) for c in progress.archive],
        "history": list(progress.history),
        "seconds": progress.seconds,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


def _load(path: pathlib.Path, fingerprint: dict[str, Any]) -> Progress:
    """Read a saved state, refusing one made with other settings."""
    record = json.loads(path.read_text())
    if record["fingerprint"] != fingerprint:
        raise ValueError(
            f"{path} was saved with {record['fingerprint']}, not {fingerprint}."
        )
    cma: dict[str, Any] = {
        key: np.asarray(value) if isinstance(value, list) else value
        for key, value in record["cma"].items()
    }
    archive = tuple(
        Candidate(tuple(c["vector"]), c["loss"], c["eval_metric"])
        for c in record["archive"]
    )
    return Progress(
        CmaState(**cma), archive, tuple(record["history"]), record["seconds"]
    )


def _difference(first: np.ndarray, second: np.ndarray) -> float:
    """Return the share of the combined solid area on which two designs differ."""
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first ^ second) / union if union else 0.0


def distinct(
    archive: Sequence[Candidate], challenge: Any, options: SearchOptions
) -> tuple[tuple[Candidate, ...], tuple[types.Density2DArray, ...]]:
    """Return the best candidates that differ enough from every better one."""
    kept: tuple[tuple[Candidate, types.Density2DArray, np.ndarray], ...] = ()
    for candidate in sorted(archive, key=lambda c: c.loss):
        if len(kept) >= options.top or candidate.loss >= FAILED_LOSS:
            break
        design = decode(candidate.vector, challenge)
        solid = np.asarray(design.array) > 0.5
        if all(_difference(solid, k[2]) > options.minimum_difference for k in kept):
            kept = (*kept, (candidate, design, solid))
    return tuple(k[0] for k in kept), tuple(k[1] for k in kept)


def _stalled(archive: Sequence[Candidate], state: CmaState, o: SearchOptions) -> bool:
    """Return whether this restart has converged or stopped improving."""
    if state.sigma * math.sqrt(np.max(np.diag(state.covariance))) < o.minimum_sigma:
        return True
    if state.generation < 2 * o.stall_generations:
        return False
    recent = o.stall_generations * o.population
    own = archive[-state.generation * o.population :]
    return min(c.loss for c in own[-recent:]) >= min(c.loss for c in own[:-recent])


def search(
    challenge: Any,
    seed: int,
    evaluations: int,
    time_budget_s: float = math.inf,
    log: Callable[[str], None] = print,
    **options: Any,
) -> SearchResult:
    """Search shapes with CMA-ES for up to `evaluations` forward simulations.

    Keyword options are the fields of `SearchOptions`. `evaluations` counts those of a
    resumed state; the time budget covers this call only. A restart begins from a new
    random mean when the search converges or stalls. One failed simulation is ranked
    last; a generation in which all fail stops the search.
    """
    settings = SearchOptions(**options)
    if evaluations < settings.population:
        raise ValueError(
            f"{evaluations} evaluations cannot fill a generation of "
            f"{settings.population}."
        )
    evaluate = settings.evaluate or evaluator(challenge)
    constants = cma_constants(DIMENSION, settings.population)
    fingerprint = _fingerprint(challenge, seed, settings)
    path = settings.state_path
    if path is not None and path.exists():
        progress = _load(path, fingerprint)
    else:
        progress = Progress(cma_start(seed, 0, settings.sigma))

    began, before = time.time(), progress.seconds
    reason = "completed"
    while len(progress.archive) + settings.population <= evaluations:
        samples = cma_ask(progress.cma, seed, settings.population)
        archive, history = progress.archive, progress.history
        ranked: tuple[float, ...] = ()
        for sample in samples:
            loss, metric = (float(v) for v in evaluate(decode(sample, challenge)))
            failed = not (math.isfinite(loss) and math.isfinite(metric))
            loss, metric = (FAILED_LOSS, 0.0) if failed else (loss, metric)
            inside = np.clip(sample, 0.0, 1.0)
            outside = float(np.sum((sample - inside) ** 2))
            ranked = (*ranked, loss + BOUND_PENALTY * outside)
            row = {
                "stage": f"{STAGE_NAME}_r{progress.cma.restart}",
                "step": len(archive),
                "loss": loss,
                "eval_metric": metric,
                "elapsed_s": round(before + time.time() - began, 1),
            }
            archive = (*archive, Candidate(tuple(inside.tolist()), loss, metric))
            history = (*history, row)
            log(json.dumps(row))
        cma = cma_tell(progress.cma, samples, np.asarray(ranked), constants)
        if _stalled(archive, cma, settings):
            cma = cma_start(seed, cma.restart + 1, settings.sigma)
        progress = Progress(cma, archive, history, before + time.time() - began)
        if path is not None:
            _save(path, progress, fingerprint)
        if min(ranked) >= FAILED_LOSS:
            reason = "nan"
            break
        if time.time() - began > time_budget_s:
            reason = "time"
            break
        if guard.memory_exceeded():
            reason = "memory"
            break

    candidates, designs = distinct(progress.archive, challenge, settings)
    best = designs[0] if designs else decode(np.full(DIMENSION, 0.5), challenge)
    run = optimize.RunResult(best, progress.history, progress.seconds, reason)
    return SearchResult(run, candidates, designs)


# ---------------------------------------------------------------------------
# Successive halving of gradient refinements.
# ---------------------------------------------------------------------------

Refiner = Callable[[types.Density2DArray, int, float], optimize.RunResult]


@dataclasses.dataclass(frozen=True)
class Refined:
    """A start's progress through the rungs, scored on its binarised design."""

    name: str
    params: types.Density2DArray
    eval_metric: float
    steps: int
    history: tuple[dict[str, Any], ...] = ()


def successive_halving(
    starts: dict[str, types.Density2DArray],
    refine: Refiner,
    evaluate: Callable[[types.Density2DArray], tuple[Any, Any]],
    rung_steps: Sequence[int] = (15, 30, 60),
    keep: float = 1 / 3,
    time_budget_s: float = math.inf,
    log: Callable[[str], None] = print,
) -> tuple[Refined, ...]:
    """Refine every start briefly, keep the best share, and repeat with more steps.

    `refine(params, steps, seconds)` returns a `RunResult`. Returns every start with
    its latest state, best binary design first.
    """
    if not 0 < keep < 1:
        raise ValueError(f"`keep` must be between 0 and 1, got {keep}.")
    began = time.time()
    current = tuple(Refined(n, p, -math.inf, 0) for n, p in starts.items())
    dropped: tuple[Refined, ...] = ()
    for rung, steps in enumerate(rung_steps):
        done: tuple[Refined, ...] = ()
        for position, entry in enumerate(current):
            left = time_budget_s - (time.time() - began)
            if left <= 0 or guard.memory_exceeded():
                rest = (*done, *current[position:], *dropped)
                return tuple(sorted(rest, key=lambda r: -r.eval_metric))
            result = refine(entry.params, steps, left)
            metric = float(evaluate(problem.binarize(result.params))[1])
            metric = metric if math.isfinite(metric) else -math.inf
            advanced = Refined(
                entry.name,
                result.params,
                metric,
                entry.steps + len(result.history),
                (*entry.history, *result.history),
            )
            done = (*done, advanced)
            log(json.dumps({"rung": rung, "start": entry.name, "binary": metric}))
        ranked = tuple(sorted(done, key=lambda r: -r.eval_metric))
        last = rung == len(rung_steps) - 1
        count = len(ranked) if last else max(1, math.ceil(len(ranked) * keep))
        current, dropped = ranked[:count], (*ranked[count:], *dropped)
    return tuple(sorted((*current, *dropped), key=lambda r: -r.eval_metric))
