"""Turns a pixel mask into a planar drawing for the mesher, exactly or smoothed.

All coordinates are in pixels of the official grid.
"""

import dataclasses
from typing import Callable

import contourpy
import cv2
import numpy as np
from scipy import ndimage

from problem import Port, Problem

STAIRCASE, SMOOTH = "staircase", "smooth"
GEOMETRIES = (STAIRCASE, SMOOTH)
SMOOTHING_PX = 1.0  # Gaussian width: removes stairs, and moves an 80 nm circle about 1 nm.
SIMPLIFY_PX = 0.02  # Largest error from drawing the smooth outline with straight pieces.
SIDE_PX = 0.1  # Distance from an edge at which the material on each side is read.

# The mesher needs different domains on the two sides of every line, so the strip behind the
# source plane has its own numbers.
OUTSIDE, CLAD, CORE, BACK_CLAD, BACK_CORE, PML_CLAD, PML_CORE = range(7)
DOMAIN_NAMES = {
    CLAD: "clad",
    CORE: "core",
    BACK_CLAD: "back_clad",
    BACK_CORE: "back_core",
    PML_CLAD: "pml_clad",
    PML_CORE: "pml_core",
}
CORES = (CORE, BACK_CORE, PML_CORE)

IsSolid = Callable[[np.ndarray], np.ndarray]
Domains = Callable[[np.ndarray], np.ndarray]


@dataclasses.dataclass(frozen=True)
class Drawing:
    """Straight edges between `points`, with the domain number on each side of each edge."""

    points: np.ndarray
    edges: np.ndarray
    left: np.ndarray
    right: np.ndarray
    names: tuple[str, ...]
    box: tuple[tuple[float, float], tuple[float, float]]
    outer: tuple[tuple[float, float], tuple[float, float]]


def draw(problem: Problem, geometry: str, pml_px: int) -> Drawing:
    """Return the drawing of `problem`, with waveguides running through our own `pml_px`."""
    extra = pml_px - problem.pml
    if extra < 0:
        raise ValueError(f"The absorbing layer must be at least {problem.pml} pixels.")
    mask = np.pad(problem.solid, extra, mode="edge")
    if geometry == STAIRCASE:
        interface, solid = staircase(mask)
    elif geometry == SMOOTH:
        interface, solid = smooth(mask)
    else:
        raise ValueError(f"Unknown geometry {geometry!r}, expected one of {GEOMETRIES}.")
    outer = tuple((-extra, n + extra) for n in problem.solid.shape)
    box = tuple((problem.pml, n - problem.pml) for n in problem.solid.shape)
    port = problem.ports[0]
    (low, high), (first, last) = box[1 - port.axis], port.aperture
    if not low < first < last < high:
        raise ValueError(f"The port aperture {port.aperture} leaves the box {(low, high)}.")
    unlit = [plane(port.axis, port.source, *ends) for ends in ((low, first), (last, high))]
    lines = {
        "interface": interface - extra,
        "pml": _box_edges(box, port),
        "outer": rectangle(outer),
        "source": plane(port.axis, port.source, *port.aperture)[None],
        "unlit": np.array(unlit),
    }

    def domains(xy: np.ndarray) -> np.ndarray:
        in_box, in_outer = (
            np.all([(xy[:, a] > s[a][0]) & (xy[:, a] < s[a][1]) for a in (0, 1)], axis=0)
            for s in (box, outer)
        )
        behind = (xy[:, port.axis] - port.source) * port.sign < 0
        core = solid(xy + extra)
        clad_number = np.where(in_box, np.where(behind, BACK_CLAD, CLAD), PML_CLAD)
        core_number = np.where(in_box, np.where(behind, BACK_CORE, CORE), PML_CORE)
        return np.where(in_outer, np.where(core, core_number, clad_number), OUTSIDE)

    return _assemble(lines, domains, box, outer)


def staircase(mask: np.ndarray) -> tuple[np.ndarray, IsSolid]:
    """Return the exact pixel outline as segments of shape `(n, 2, 2)`."""
    segments = [
        *(((i, a), (i, b)) for i, a, b in _straight_runs(mask)),
        *(((a, j), (b, j)) for j, a, b in _straight_runs(mask.T)),
    ]

    def is_solid(xy: np.ndarray) -> np.ndarray:
        i, j = np.floor(xy).astype(int).T
        return mask[np.clip(i, 0, mask.shape[0] - 1), np.clip(j, 0, mask.shape[1] - 1)]

    return np.array(segments, dtype=float).reshape(-1, 2, 2), is_solid


def smooth(mask: np.ndarray, sigma: float = SMOOTHING_PX) -> tuple[np.ndarray, IsSolid]:
    """Return the half-way contour of the slightly blurred mask as segments."""
    field = ndimage.gaussian_filter(mask.astype(float), sigma, mode="nearest")
    centres = [np.arange(n) + 0.5 for n in mask.shape]
    lines = contourpy.contour_generator(centres[0], centres[1], field.T).lines(0.5)
    segments = [_polyline(np.asarray(line), mask.shape) for line in lines]

    def is_solid(xy: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(field, xy.T - 0.5, order=1, mode="nearest") > 0.5

    return np.concatenate(segments), is_solid


def solid_area(drawing: Drawing) -> float:
    """Return the area of the core inside the box, by the shoelace rule over its edges."""
    p, q = drawing.points[drawing.edges[:, 0]], drawing.points[drawing.edges[:, 1]]
    twice = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    left, right = (np.isin(side, (CORE, BACK_CORE)) for side in (drawing.left, drawing.right))
    return float(np.sum(twice * (left * 1.0 - right)) / 2)


def rectangle(sides: tuple[tuple[float, float], ...]) -> np.ndarray:
    (x0, x1), (y0, y1) = sides
    corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=float)
    return np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)


def plane(axis: int, position: float, low: float, high: float) -> np.ndarray:
    """Return a segment at `position` along `axis`, from `low` to `high` across it."""
    ends = np.empty((2, 2))
    ends[:, axis] = position
    ends[:, 1 - axis] = low, high
    return ends


def _box_edges(box: tuple, port: Port) -> np.ndarray:
    """Return the edges of the box, divided where the source plane meets them."""
    pieces = []
    for edge in rectangle(box):
        middle = edge[0].copy()
        middle[port.axis] = port.source
        crossed = edge[0, port.axis] != edge[1, port.axis]
        pieces += _split(edge, [middle] if crossed else [])
    return np.array(pieces)


def _straight_runs(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """Return `(i, start, end)` for each straight edge between rows `i - 1` and `i`."""
    runs = []
    steps = np.diff(mask.astype(int), axis=0)
    for i in np.flatnonzero(steps.any(axis=1)):
        padded = np.concatenate([[0], steps[i], [0]])
        breaks = np.flatnonzero(np.diff(padded))
        runs += [
            (int(i) + 1, int(a), int(b))
            for a, b in zip(breaks, breaks[1:], strict=False)
            if steps[i][a]
        ]
    return runs


def _polyline(line: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    closed = bool(np.allclose(line[0], line[-1]))
    if closed:
        line = line[:-1]
    else:  # Contours stop at the outermost pixel centres; run them out to the edge.
        line = np.concatenate([_to_edge(line[:1], shape), line, _to_edge(line[-1:], shape)])
    simple = cv2.approxPolyDP(line.astype(np.float32)[:, None], SIMPLIFY_PX, closed)[:, 0]
    ends = np.roll(simple, -1, axis=0)
    segments = np.stack([simple, ends], axis=1).astype(float)
    return segments if closed else segments[:-1]


def _to_edge(end: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    limits = np.array(shape, dtype=float)
    at_start, at_end = np.isclose(end, 0.5), np.isclose(end, limits - 0.5)
    moved = np.where(at_start, 0.0, np.where(at_end, limits, end))
    if np.array_equal(moved, end):
        raise ValueError(f"An outline ends inside the domain, at {end}.")
    return moved


def _assemble(lines: dict[str, np.ndarray], domains: Domains, box: tuple, outer: tuple) -> Drawing:
    interface = lines.pop("interface")
    pieces, names = [], []
    cuts: list[list[np.ndarray]] = [[] for _ in interface]
    for name, group in lines.items():
        for cutter in group:
            crossings = []
            for index, point, interior in _crossings(interface, cutter):
                crossings.append(point)
                if interior:
                    cuts[index].append(point)
            pieces += _split(cutter, crossings)
            names += [name] * (len(pieces) - len(names))
    for segment, points in zip(interface, cuts, strict=True):
        pieces += _split(segment, points)
        names += ["interface"] * (len(pieces) - len(names))
    ends = np.array(pieces)
    points, inverse = np.unique(np.round(ends.reshape(-1, 2), 4), axis=0, return_inverse=True)
    edges = inverse.reshape(-1, 2)
    keep = edges[:, 0] != edges[:, 1]
    edges, names = edges[keep], [n for n, k in zip(names, keep, strict=True) if k]
    start, end = points[edges[:, 0]], points[edges[:, 1]]
    along = (end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)
    normal = np.stack([-along[:, 1], along[:, 0]], axis=1) * SIDE_PX
    middle = (start + end) / 2
    left, right = domains(middle + normal), domains(middle - normal)
    bad = {n for n, a, b in zip(names, left, right, strict=True) if a == b}
    if bad:
        raise ValueError(f"Some edges do not separate two domains: {bad}.")
    return Drawing(points, edges, left, right, tuple(names), box, outer)


def _crossings(segments: np.ndarray, cutter: np.ndarray) -> list[tuple[int, np.ndarray, bool]]:
    """Return `(segment index, point, whether inside the segment)` for an axis-aligned cutter."""
    axis = 0 if cutter[0, 0] == cutter[1, 0] else 1
    p, q = segments[:, 0], segments[:, 1]
    before, after = p[:, axis] - cutter[0, axis], q[:, axis] - cutter[0, axis]
    low, high = np.sort(cutter[:, 1 - axis])
    found = []
    for i in np.flatnonzero((before * after <= 0) & (before != after)):
        t = before[i] / (before[i] - after[i])
        point = p[i] + t * (q[i] - p[i])
        point[axis] = cutter[0, axis]
        if low <= point[1 - axis] <= high:
            found.append((int(i), point, bool(0 < t < 1)))
    return found


def _split(segment: np.ndarray, points: list[np.ndarray]) -> list[np.ndarray]:
    direction = segment[1] - segment[0]
    ordered = sorted(points, key=lambda point: float((point - segment[0]) @ direction))
    chain = [segment[0], *ordered, segment[1]]
    return [np.stack(pair) for pair in zip(chain, chain[1:], strict=False)]
