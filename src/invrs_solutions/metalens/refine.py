"""Refine a binary metalens by ranked, mirror-symmetric pixel moves.

Moves (boundary flips, boundary runs, small blocks) are ranked by the enhancement change
that the solver's gradient predicts. A batch is kept only if the true minimum enhancement
rises. With `--min-px`, moves violating the length scale are discarded, and an infeasible
starting design is first repaired. Geometry functions need neither jax nor a simulation.

Example: python -m invrs_solutions.metalens.refine --input a.npz --output b.npz --min-px 5
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any, Callable

import numpy as onp
from imageruler import imageruler
from scipy import ndimage

APERIODIC, SCHEME = (False, False), imageruler.DEFAULT_IGNORE_SCHEME
# imageruler forgives pixels feasible at any of 10 brush sizes; fewer is stricter, faster.
GAP_ALLOWANCE = 4
MOVES_PER_KIND = 150
# Footprints `(rows, columns)`. Runs flip only boundary pixels; blocks flip everything.
RUNS = ((1, 1), (1, 3), (3, 1), (1, 5), (5, 1), (1, 8), (8, 1), (3, 3), (5, 5))
BLOCKS = ((2, 2), (3, 3), (5, 5), (6, 6))
Evaluator = Callable[[onp.ndarray], onp.ndarray]


@dataclasses.dataclass(frozen=True)
class Move:
    """Sets free pixels of a footprint, and of its mirror image, to `value`."""

    row: int
    col: int
    shape: tuple[int, int]
    value: bool
    boundary_only: bool = False


@dataclasses.dataclass(frozen=True)
class RefineConfig:
    """Settings of a refinement; `min_px=0` disables the length-scale constraint."""

    min_px: int = 0
    batch: int = 8
    softmin_scale: float = 0.5
    max_seconds: float = 200.0
    num_terms: int = 280
    num_layers: int = 25
    solver: str = "symmetric"


def _opening(phase: onp.ndarray, size: int) -> onp.ndarray:
    brush = imageruler.kernel_for_length_scale(size)
    return imageruler.binary_opening(phase, brush, APERIODIC, imageruler.PaddingMode.SOLID)


def violations(solid: onp.ndarray, min_px: int) -> onp.ndarray:
    """Return pixels of either phase narrower than `min_px`, by imageruler's rules."""
    found = onp.zeros_like(solid)
    for phase in (solid, ~solid):
        bad = phase & ~imageruler.ignored_pixels(phase, APERIODIC, SCHEME)
        for size in range(min_px, min_px + GAP_ALLOWANCE):
            if bad.any():
                bad = bad & ~_opening(phase, size)
        found = found | bad
    return found


def local_violations(solid: onp.ndarray, rows: slice, min_px: int) -> int:
    """Count violations that an edit of `rows` can influence."""
    reach = min_px + GAP_ALLOWANCE
    start = max(0, rows.start - 2 * reach)
    inner = slice(max(0, rows.start - reach) - start, rows.stop + reach - start)
    return int(violations(solid[start : rows.stop + 2 * reach], min_px)[inner].sum())


def boundary(solid: onp.ndarray) -> onp.ndarray:
    """Return pixels having a 4-neighbour of the opposite phase."""
    p = onp.pad(solid, 1, mode="edge")
    neighbours = (p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])
    return onp.any([n != solid for n in neighbours], axis=0)


def apply_move(solid: onp.ndarray, move: Move, free: onp.ndarray) -> onp.ndarray:
    """Return a copy of `solid` with the move and its mirror image applied."""
    (height, width), footprint = move.shape, onp.zeros_like(solid)
    footprint[move.row : move.row + height, move.col : move.col + width] = True
    mask = (footprint | footprint[::-1]) & free
    if move.boundary_only:
        mask = mask & boundary(solid)
    return onp.where(mask, move.value, solid)


def _window_sums(x: onp.ndarray, shape: tuple[int, int]) -> onp.ndarray:
    """Return sums of `x` over all windows of `shape`, indexed by first pixel."""
    (h, w), s = shape, onp.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def _score_kind(gain: onp.ndarray, mask: onp.ndarray, template: Move) -> list[Any]:
    """Return the best placements of one kind of move with their scores."""
    count = _window_sums(mask.astype(float), template.shape)
    score = _window_sums(gain * mask, template.shape) / onp.maximum(count, 1)
    top = onp.argsort(score, axis=None)[::-1][:MOVES_PER_KIND]
    return [
        (float(score[r, c]), dataclasses.replace(template, row=int(r), col=int(c)))
        for r, c in zip(*onp.unravel_index(top, score.shape))
        if score[r, c] > 1e-12
    ]


def rank_moves(solid: onp.ndarray, gradient: onp.ndarray, free: onp.ndarray) -> list[Move]:
    """Return moves with positive predicted gain, by gain per pixel, as large moves overshoot."""
    half, edge, scored = solid.shape[0] // 2, boundary(solid), []
    kinds = [(s, True) for s in RUNS] + [(s, False) for s in BLOCKS]
    for value in (True, False):
        gain = (gradient if value else -gradient)[:half]
        for shape, edge_only in kinds:
            mask = free & (solid != value) & (edge | (not edge_only))
            template = Move(0, 0, shape, value, edge_only)
            scored = scored + _score_kind(gain, mask[:half], template)
    return [move for _, move in sorted(scored, key=lambda item: -item[0])]


def build_batch(
    solid: onp.ndarray, enhancement: onp.ndarray, jacobian: onp.ndarray, free: onp.ndarray,
    num_moves: int, config: RefineConfig, rounds: int = 4,
) -> tuple[onp.ndarray, onp.ndarray, int]:
    """Greedily combine moves; return the design, predicted enhancements and move count."""
    current, predicted, taken, scale = solid, enhancement, 0, config.softmin_scale
    for index in range(rounds):
        before, target = taken, -(-num_moves * (index + 1) // rounds)
        weights = onp.exp((predicted.min() - predicted) / scale)
        gradient = onp.tensordot(weights / weights.sum(), jacobian, axes=1)
        available = free & (current == solid)
        for move in rank_moves(current, gradient + gradient[::-1], available):
            if taken >= target:
                break
            trial = apply_move(current, move, available)
            change = trial.astype(float) - current
            outlook = predicted + onp.tensordot(jacobian, change, axes=2)
            rows = slice(move.row, move.row + move.shape[0])
            old, new = (onp.logaddexp.reduce(-e / scale) for e in (predicted, outlook))
            if new >= old or (config.min_px and local_violations(trial, rows, config.min_px)):
                continue
            current, predicted, taken = trial, outlook, taken + 1
            available = available & (current == solid)
        if taken == before:
            break
    return current, predicted, taken


def open_close(solid: onp.ndarray, min_px: int, open_first: bool) -> onp.ndarray:
    """Apply a morphological opening and closing with imageruler's brush."""
    result = solid
    for phase in (open_first, not open_first):
        result = _opening(result, min_px) if phase else ~_opening(~result, min_px)
    return result


def _repair_moves(bad: onp.ndarray, min_px: int) -> tuple[slice, list[Move]]:
    """Return the rows of the first violating region and all edits touching it."""
    half, depth = bad.shape[0] // 2, bad.shape[1]
    labels, _ = ndimage.label(bad[:half], structure=onp.ones((3, 3)))
    rows, cols = ndimage.find_objects(labels)[0]
    moves = [
        Move(row, col, (size, size), value)
        for size in sorted({1, 2, 3, min_px})
        for row in range(max(0, rows.start - size + 1), min(rows.stop, half - size + 1))
        for col in range(max(0, cols.start - size + 1), min(cols.stop, depth - size + 1))
        for value in (True, False)
    ]
    return slice(max(0, rows.start - min_px), rows.stop + min_px), moves


def repair(
    solid: onp.ndarray, min_px: int, free: onp.ndarray, gradient: onp.ndarray, max_edits: int = 400
) -> onp.ndarray | None:
    """Remove violations by local edits, or return None if that fails.

    Prefers fewest remaining violations, then predicted gain; never revisits a design."""
    current, visited = solid, {solid.tobytes()}
    for _ in range(max_edits):
        bad = violations(current, min_px)
        if not bad.any():
            return current
        rows, moves = _repair_moves(bad, min_px)
        trials = {t.tobytes(): t for t in (apply_move(current, m, free) for m in moves)}
        options = [t for key, t in trials.items() if key not in visited]
        if not options:
            return None
        keys = [
            (local_violations(t, rows, min_px), -float(onp.sum((t * 1.0 - current) * gradient)))
            for t in options
        ]
        current = options[keys.index(min(keys))]
        visited = visited | {current.tobytes()}
    return None


def make_evaluators(config: RefineConfig) -> tuple[Evaluator, Evaluator]:
    """Return functions giving the enhancements and their Jacobian for a design."""
    import jax
    from invrs_solutions.metalens import fast_solver as fs

    def single(density: Any, wavelength: Any) -> Any:
        sim = fs.FastSimParams(
            config.num_terms,
            config.num_layers,
            (wavelength,),
            solver=config.solver,
            vectorized=fs.on_gpu(),
        )
        return fs.enhancement_ex(density, sim)[0]

    def stacked(fn: Callable[..., Any]) -> Evaluator:
        return lambda s: onp.array([fn(s.astype(float), w) for w in fs.DEFAULT_WAVELENGTHS])

    return stacked(jax.jit(single)), stacked(jax.jit(jax.grad(single)))


def repaired_start(
    solid: onp.ndarray, free: onp.ndarray, min_px: int, value: Evaluator, jac: Evaluator
) -> onp.ndarray:
    """Return the best of several feasible repairs of `solid`, judged by simulation."""
    if not min_px or not violations(solid, min_px).any():
        return solid
    gradient = jac(solid)[int(onp.argmin(value(solid)))]
    opened = [onp.where(free, open_close(solid, min_px, o), solid) for o in (True, False)]
    repaired = [repair(seed, min_px, free, gradient) for seed in (solid, *opened)]
    scored = [(float(value(r).min()), i) for i, r in enumerate(repaired) if r is not None]
    print(f"repairs (minimum enhancement, seed): {scored}", flush=True)
    if not scored:
        raise RuntimeError("No feasible repair found.")
    return repaired[max(scored)[1]]


def refine(
    start: onp.ndarray, free: onp.ndarray, config: RefineConfig, save: Callable[..., None]
) -> onp.ndarray:
    """Run accept-if-better search until the time limit or no move is left."""
    from invrs_solutions.metalens import geometry

    began, (value, jac) = time.time(), make_evaluators(config)
    solid = repaired_start(start, free, config.min_px, value, jac)
    enhancement, jacobian = value(solid), jac(solid)
    log = [{"enhancement": enhancement.tolist(), "moves": 0, "accepted": True}]
    batch, allowed = config.batch, free
    save(solid, log)
    while time.time() - began < config.max_seconds:
        trial, predicted, moves = build_batch(solid, enhancement, jacobian, allowed, batch, config)
        if moves == 0:
            break  # No move is predicted to help.
        actual = value(trial)
        report = geometry.geometry_report(trial.astype(float))
        feasible = min(report["min_width_px"], report["min_spacing_px"]) >= config.min_px
        accepted = feasible and bool(actual.min() > enhancement.min())
        entry = {"enhancement": actual.tolist(), "moves": moves, "accepted": accepted}
        print(f"t={time.time() - began:.0f}s predicted={predicted.min():.3f} {entry}", flush=True)
        log = log + [entry]
        if accepted:
            solid, enhancement, jacobian = trial, actual, jac(trial)
            batch, allowed = moves * 3 // 2 + 1, free
        else:
            allowed = allowed & (trial == solid) if moves == 1 else allowed
            batch = max(1, moves // 2)
        save(solid, log)
    return solid


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--input", "--output"):
        parser.add_argument(name, type=pathlib.Path, required=True)
    for field in dataclasses.fields(RefineConfig):
        flag = "--" + field.name.replace("_", "-")
        parser.add_argument(flag, type=type(field.default), default=field.default)
    args = vars(parser.parse_args())
    source, output, config = args.pop("input"), args.pop("output"), RefineConfig(**args)
    from invrs_gym.challenges.metalens import challenge, component
    from invrs_solutions.metalens import geometry

    seed = component.seed_density(challenge.METALENS_SPEC)
    free = ~(onp.asarray(seed.fixed_solid) | onp.asarray(seed.fixed_void))
    with onp.load(source) as data:
        start = geometry.binarize(data["density"]) > 0.5
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(solid: onp.ndarray, log: list[dict[str, Any]]) -> None:
        onp.savez_compressed(output, density=solid.astype(float))
        record = {"input": str(source), **dataclasses.asdict(config), "log": log}
        output.with_suffix(".json").write_text(json.dumps(record))

    print(geometry.geometry_report(refine(start, free, config, save).astype(float)), flush=True)


if __name__ == "__main__":
    main()
