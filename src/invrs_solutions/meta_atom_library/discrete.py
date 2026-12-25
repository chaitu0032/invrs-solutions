"""Compliance, repair and discrete refinement of binary meta-atoms.

Needs only numpy, OpenCV and imageruler: the physics is reached through `Physics`, so
everything here can be tested without a simulation. Atoms are boolean arrays that are
mirror symmetric about their first axis, and every function preserves that symmetry.
"""

import dataclasses
import itertools
import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import cv2
import imageruler
import numpy as np
from imageruler.imageruler import (
    IgnoreScheme,
    PaddingMode,
    binary_opening,
    maximum_true_arg,
)

Array = np.ndarray[Any, Any]
Entry = dict[str, Any]
MINIMUM_LENGTH = 12
# Imageruler tests scales near 2, 4, 8 and 16, each with an allowance of 10. Stopping at
# 25 leaves results below 16 px unchanged and avoids the slow search with large brushes.
MAX_MEASURED, SCALE_ALLOWANCE = 25, 10
NOT_PERIODIC = (False, False)
# By default imageruler, and so the challenge, tolerates notches of 1-2 px at edges. Edits
# would exploit that, so no violation is tolerated here, which is stricter.
TOLERATED = IgnoreScheme.NONE
PLUS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
MAX_ASYMMETRIC_FRACTION = 0.02
# Repair: rounds of growth to try, brush diameters, and limits on repeated passes.
GROWTH_PASSES, BRUSHES = (1, 2, 4), (12, 13, 14)
BRUSH_PASSES, TRIM_PASSES = 3, 30
# Edits: patch radii in px, and quantiles of the gain above which all pixels flip.
PATCH_RADII = (0, 1, 2, 4, 7)
STEP_QUANTILES = (0.5, 0.8, 0.95)
# Compliance checks spent per family of edits, relative to the edits wanted from it.
CHECKS_PER_EDIT = 6


@dataclasses.dataclass(frozen=True)
class Design:
    """A binary library: boolean atoms and the thickness in um."""

    atoms: Array
    thickness: float


@dataclasses.dataclass(frozen=True)
class Scored:
    """A design with its metric and measured length scale."""

    design: Design
    metric: float
    width: int
    spacing: int
    source: str

    @property
    def compliant(self) -> bool:
        """Return whether every atom reaches the minimum width and spacing."""
        return min(self.width, self.spacing) >= MINIMUM_LENGTH

    def summary(self) -> dict[str, Any]:
        """Return json-compatible headline numbers."""
        names = ("metric", "width", "spacing", "compliant", "source")
        values = {name: getattr(self, name) for name in names}
        return {**values, "thickness": self.design.thickness}


@dataclasses.dataclass(frozen=True)
class Progress:
    """Best designs so far, with and without the compliance requirement."""

    best_any: Scored | None = None
    best_compliant: Scored | None = None
    history: tuple[Entry, ...] = ()

    def log(self, entry: Entry) -> "Progress":
        """Return progress with one more history entry, which is also printed."""
        print(json.dumps(entry), flush=True)
        return dataclasses.replace(self, history=(*self.history, entry))

    def observe(self, scored: Scored, **details: Any) -> "Progress":
        """Return progress that includes a newly scored design."""

        def better(best: Scored | None) -> Scored | None:
            return scored if best is None or scored.metric > best.metric else best

        compliant = self.best_compliant
        return dataclasses.replace(
            self.log({**scored.summary(), **details}),
            best_any=better(self.best_any),
            best_compliant=better(compliant) if scored.compliant else compliant,
        )


@dataclasses.dataclass(frozen=True)
class RefineSettings:
    """Settings of the repair and of the discrete refinement."""

    rounds: int = 40
    edits_per_atom: int = 12
    patience: int = 3
    beam_width: int = 64
    thickness_step: float = 0.002
    min_gain: float = 2e-5


class Physics(Protocol):
    """The simulations needed by repair and refinement."""

    def responses(self, atoms: Array, thickness: float) -> Array:
        """Return one response per atom, with the atom on the first axis."""

    def metrics(self, responses: Array) -> Array:
        """Return the true metric of each library, given (library, atom, ...)."""

    def flip_gains(self, design: Design) -> tuple[Array, float]:
        """Return the predicted gain of flipping each pixel, and of more thickness."""


def violations(phase: Array, length: int = MINIMUM_LENGTH) -> Array:
    """Return the pixels of a phase (solid, or inverted void) that are too thin."""
    return imageruler.length_scale_violations_solid(
        phase, length, NOT_PERIODIC, TOLERATED
    )


def measure_phase(phase: Array) -> int:
    """Return the minimum length scale of a phase, capped at 25 px, tolerating nothing."""
    return maximum_true_arg(
        lambda length: not violations(phase, length).any(),
        min_arg=1,
        max_arg=MAX_MEASURED,
        non_monotonic_allowance=SCALE_ALLOWANCE,
    )


def measure(atoms: Array) -> tuple[int, int]:
    """Return the minimum width and spacing in px over all atoms, capped at 25 px."""
    return min(map(measure_phase, atoms)), min(measure_phase(~atom) for atom in atoms)


def has_violations(atom: Array) -> bool:
    """Return whether solid or void fails at 12 px; much faster than `measure`."""
    return bool(violations(atom).any() or violations(~atom).any())


def is_compliant(atom: Array) -> bool:
    """Return whether one atom passes the checker without any tolerance."""
    return not has_violations(atom) and min(measure(atom[None])) >= MINIMUM_LENGTH


def canonical_atom(atom: Array) -> Array:
    """Return the atom rotated so that its mirror maps the first axis onto itself.

    A 90 degree rotation leaves the metric unchanged, as it optimizes over rotations.
    """
    rows = np.count_nonzero(atom ^ atom[::-1])
    columns = np.count_nonzero(atom ^ atom[:, ::-1])
    if min(rows, columns) > MAX_ASYMMETRIC_FRACTION * atom.size:
        raise ValueError(f"Atom has no mirror axis: {rows} and {columns} px differ.")
    rotated = np.rot90(atom) if columns < rows else atom
    return np.ascontiguousarray(rotated & rotated[::-1])


def dilate(mask: Array) -> Array:
    """Return the mask grown by one pixel along each axis."""
    return cv2.dilate(mask.astype(np.uint8), PLUS).astype(bool)


def brush_repair(atom: Array, frame: Array, brush: int, solid_first: bool) -> Array:
    """Return the atom after alternately opening solid and void with a round brush."""
    kernel = imageruler.kernel_for_length_scale(brush)
    order = (solid_first, not solid_first) * BRUSH_PASSES
    current = atom
    for solid in order:
        phase = current if solid else ~current
        opened = binary_opening(phase, kernel, NOT_PERIODIC, PaddingMode.SOLID)
        current = (opened if solid else ~opened) & ~frame
    return current


def grow_repair(
    atom: Array, frame: Array, thicken: bool, widen: bool, passes: int
) -> Array:
    """Return the atom with thin solid thickened, and narrow gaps widened, locally.

    Violations exclude the outermost pixel of a feature, hence the two dilations.
    """
    current = atom
    for _ in range(passes):
        if thicken:
            current = current | (dilate(dilate(violations(current))) & ~frame)
        if widen:
            current = current & ~dilate(dilate(violations(~current)))
    return current


def trim_repair(atom: Array, frame: Array) -> Array:
    """Return the atom with violating solid removed and violating gaps filled."""
    current = atom
    for _ in range(TRIM_PASSES):
        if not has_violations(current):
            break
        current = current & ~violations(current)
        current = current | (violations(~current) & ~frame)
    return current


def repair_candidates(atom: Array, frame: Array, limit: int) -> list[Array]:
    """Return compliant variants of an atom, least changed first; itself if it passes."""
    if is_compliant(atom):
        return [atom]
    kinds = ((True, False), (False, True), (True, True))
    growth = itertools.product(kinds, GROWTH_PASSES)
    grown = [atom, *(grow_repair(atom, frame, *kind, n) for kind, n in growth)]
    starts = {g.tobytes(): g for g in grown}.values()
    brushes = list(itertools.product(BRUSHES, (True, False)))
    proposals = [
        *(trim_repair(g, frame) for g in starts),
        *(brush_repair(g, frame, *brush) for g in starts for brush in brushes),
    ]
    unique = {p.tobytes(): p for p in proposals if np.array_equal(p, p[::-1])}
    ranked = sorted(unique.values(), key=lambda p: np.count_nonzero(p ^ atom))
    return list(itertools.islice(filter(is_compliant, ranked), limit))


def patch_edits(
    atom: Array, gains: Array, layer: Array, radius: int, skip: frozenset[bytes]
) -> Iterator[Array]:
    """Yield atoms with `layer` flipped near one boundary pixel, best predicted first."""
    offsets = np.arange(-radius, radius + 1)
    disk = (offsets[:, None] ** 2 + offsets**2 <= radius**2).astype(np.float64)
    weighted = np.where(layer, gains, 0.0).astype(np.float64)
    totals = cv2.filter2D(weighted, -1, disk, borderType=cv2.BORDER_CONSTANT)
    centres = np.argwhere(layer[: layer.shape[0] // 2])
    order = np.argsort(-totals[tuple(centres.T)])
    i, j = np.indices(atom.shape)
    used: tuple[Array, ...] = ()
    for centre in centres[order]:
        if totals[tuple(centre)] <= 0:
            return
        if any(np.sum((centre - u) ** 2) <= radius**2 for u in used):
            continue
        patch = layer & ((i - centre[0]) ** 2 + (j - centre[1]) ** 2 <= radius**2)
        edited = atom ^ (patch | patch[::-1])
        if edited.tobytes() not in skip:
            used = (*used, centre)
            yield edited


def step_edits(atom: Array, gains: Array, edge: Array, frame: Array) -> Iterator[Array]:
    """Yield atoms with all the most favourable edge pixels flipped, then repaired."""
    favourable = edge & (gains > 0)
    if not favourable.any():
        return
    for quantile in STEP_QUANTILES:
        flips = favourable & (gains >= np.quantile(gains[favourable], quantile))
        yield from repair_candidates(atom ^ flips, frame, limit=1)


def edit_candidates(
    atom: Array, gains: Array, frame: Array, count: int, skip: frozenset[bytes]
) -> list[Array]:
    """Return up to `count` compliant edits of an atom, drawn from all edit sizes."""
    gains = (gains + gains[::-1]) / 2
    solid_edge = atom & dilate(~atom)
    void_edge = ~atom & dilate(atom) & ~frame
    families = [
        step_edits(atom, gains, solid_edge | void_edge, frame),
        *(
            patch_edits(atom, gains, layer, radius, skip)
            for radius in PATCH_RADII
            for layer in (solid_edge, void_edge)
        ),
    ]
    quota = math.ceil(count / len(families))
    found: dict[bytes, Array] = {}
    ranked = []
    for family in families:
        checked = itertools.islice(family, CHECKS_PER_EDIT * quota)
        fresh = (e for e in checked if e.tobytes() not in skip and not has_violations(e))
        ranked.append(list(itertools.islice(fresh, 2 * quota)))
    for edit in itertools.chain(*itertools.zip_longest(*ranked)):
        if edit is not None and not np.array_equal(edit, atom) and len(found) < count:
            found = {**found, edit.tobytes(): edit}
    return list(found.values())


def best_combination(
    physics: Physics, options: Sequence[Array], thickness: float, beam_width: int
) -> tuple[Design, float]:
    """Return the best library found that takes one of the `options` for each atom.

    Each option is simulated once. Atoms are independent, so a library's metric follows
    from stored responses, and a beam search over combinations needs no simulation. The
    result is never worse than the library made of the first option of every atom.
    """
    responses = physics.responses(np.concatenate(options), thickness)
    starts = np.cumsum([0, *(len(o) for o in options[:-1])])
    beam, scores = starts[np.newaxis], np.zeros(1)
    for i, option in enumerate(options):
        rows = np.repeat(beam, len(option), axis=0)
        choice = np.tile(starts[i] + np.arange(len(option)), len(beam))
        rows = np.concatenate([rows[:, :i], choice[:, None], rows[:, i + 1 :]], axis=1)
        metrics = physics.metrics(responses[rows])
        order = np.argsort(-metrics, kind="stable")[:beam_width]
        beam, scores = rows[order], metrics[order]
    return Design(np.concatenate(options)[beam[0]], thickness), float(scores[0])


def simulate_metric(physics: Physics, design: Design) -> float:
    """Return the true metric of a design."""
    responses = physics.responses(design.atoms, design.thickness)
    return float(physics.metrics(responses[np.newaxis])[0])


def score(physics: Physics, design: Design, source: str) -> Scored:
    """Simulate and measure a design."""
    metric = simulate_metric(physics, design)
    return Scored(design, metric, *measure(design.atoms), source)


def repair(
    physics: Physics, design: Design, frame: Array, settings: RefineSettings, source: str
) -> Scored | None:
    """Return the best compliant variant of a design, or `None` if there is none."""
    limit = settings.edits_per_atom
    options = [repair_candidates(atom, frame, limit) for atom in design.atoms]
    if not all(options):
        return None
    repaired, metric = best_combination(
        physics, list(map(np.stack, options)), design.thickness, settings.beam_width
    )
    return Scored(repaired, metric, *measure(repaired.atoms), f"{source}+repair")


def check(
    physics: Physics,
    progress: Progress,
    design: Design,
    frame: Array,
    settings: RefineSettings,
    source: str,
) -> Progress:
    """Score a design, then its repair if that could beat the best compliant one."""
    scored = score(physics, design, source)
    progress = progress.observe(scored)
    best = progress.best_compliant
    if scored.compliant or (best is not None and scored.metric <= best.metric):
        return progress
    repaired = repair(physics, design, frame, settings, source)
    return progress if repaired is None else progress.observe(repaired)


def edit_round(
    physics: Physics,
    best: Scored,
    gains: Array,
    frame: Array,
    settings: RefineSettings,
    skip: frozenset[bytes],
) -> tuple[Scored, frozenset[bytes]]:
    """Return the best combination of one edit per atom, and all edits tried so far."""
    atoms = best.design.atoms
    edits = [
        edit_candidates(atom, gain, frame, settings.edits_per_atom, skip)
        for atom, gain in zip(atoms, gains, strict=True)
    ]
    tried = skip | {e.tobytes() for group in edits for e in group}
    if tried == skip:
        return best, skip
    stacks = [np.stack([a, *group]) for a, group in zip(atoms, edits, strict=True)]
    design, metric = best_combination(
        physics, stacks, best.design.thickness, settings.beam_width
    )
    return Scored(design, metric, *measure(design.atoms), "refine-edit"), tried


def thickness_round(
    physics: Physics, best: Scored, step: float, bounds: tuple[float, float]
) -> Scored:
    """Return the design after a thickness step, which leaves its length scale as is."""
    thickness = float(np.clip(best.design.thickness + step, *bounds))
    design = Design(best.design.atoms, thickness)
    metric = simulate_metric(physics, design)
    source = "refine-thickness"
    return dataclasses.replace(best, design=design, metric=metric, source=source)


def refine(
    physics: Physics,
    progress: Progress,
    frame: Array,
    bounds: tuple[float, float],
    settings: RefineSettings,
    deadline: float,
    persist: Callable[[Progress], None],
) -> Progress:
    """Improve the best compliant design by edits and thickness steps.

    A change is accepted only if the design stays compliant and the true metric rises.
    """
    best, step, stale = progress.best_compliant, settings.thickness_step, 0
    skip: frozenset[bytes] = frozenset()
    for i in range(settings.rounds):
        if best is None or stale >= settings.patience or time.monotonic() > deadline:
            break
        gains, slope = physics.flip_gains(best.design)
        trial, skip = edit_round(physics, best, gains, frame, settings, skip)
        edited = trial.compliant and trial.metric > best.metric + settings.min_gain
        best = trial if edited else best
        step = max(step, settings.thickness_step, key=abs) if edited else step
        trial = thickness_round(physics, best, math.copysign(1.0, slope) * step, bounds)
        moved = trial.metric > best.metric + settings.min_gain
        best = trial if moved else best
        # After a failure, try a smaller step the other way.
        step = step * 1.5 if moved else -step / 2
        stale = 0 if edited or moved else stale + 1
        skip = skip if stale else frozenset()
        progress = progress.observe(best, round=i, edited=edited, moved=moved)
        persist(progress)
    return progress
