"""Binary masks under symmetry, fixed-pixel and length-scale constraints.

A mask is a flat boolean array, true where solid. A move is an array of pixels to flip.
"""

import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import Any

import imageruler
import numpy as np
import scipy.ndimage as ndi
from imageruler import imageruler as morphology

FEASIBILITY_GAP = morphology.DEFAULT_FEASIBILITY_GAP_ALLOWANCE
MAX_DIRECT_REPAIR_PIXELS = 7000  # Repair without morphology first is slow above this.
MAX_REPAIR_STEPS = 3000
MODES = ("solid", "void", "toggle")
_IMAGES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "reflection_ne_sw": lambda a: a[::-1, ::-1].T,
    "reflection_nw_se": lambda a: a.T,
    "reflection_n_s": lambda a: a[::-1],
    "reflection_e_w": lambda a: a[:, ::-1],
    "rotation_180": lambda a: a[::-1, ::-1],
    "rotation_90": np.rot90,
}


@dataclasses.dataclass(frozen=True)
class Grid:
    """Constraints on a mask. Pixels are numbered in C order.

    Attributes:
        free: Flat array, true for pixels which may change.
        partners: Array of shape `(num_pixels, k)` with the symmetry orbit of each pixel.
            Each column is the map of one symmetry operation, one being the identity.
        lines: Pixel offsets of short lines, each of shape `(size, 2)`.
        brushes: Pixel offsets of the solid and the void brush of minimum diameter.
        ignore_scheme: Which violations do not count, such as rough edges of large features.
    """

    shape: tuple[int, int]
    free: np.ndarray
    partners: np.ndarray
    minimum_width: int
    minimum_spacing: int
    periodic: tuple[bool, bool]
    lines: tuple[np.ndarray, ...]
    brushes: tuple[np.ndarray, np.ndarray]
    ignore_scheme: imageruler.IgnoreScheme = morphology.DEFAULT_IGNORE_SCHEME


def make_grid(density: Any, clean_size: int | None = None) -> Grid:
    """Return the constraints declared by `density`.

    With `clean_size`, all features must have at least this size in pixels, and nothing is
    ignored. The default check ignores roughness of one pixel at the edges of large features.
    """
    if len(density.shape) != 2:
        raise ValueError(f"Expected a rank-2 density, got shape {density.shape}.")
    if density.minimum_width is None or density.minimum_spacing is None:
        raise ValueError("The density must declare `minimum_width` and `minimum_spacing`.")
    width, spacing = int(density.minimum_width), int(density.minimum_spacing)
    if clean_size is not None:
        if clean_size < max(width, spacing):
            raise ValueError(f"`clean_size` {clean_size} is below the minimum of the challenge.")
        width = spacing = clean_size
    fixed = np.zeros(density.shape, dtype=bool)
    for pixels in (density.fixed_solid, density.fixed_void):
        fixed = fixed if pixels is None else fixed | np.asarray(pixels)
    return Grid(
        shape=tuple(density.shape),
        free=~fixed.ravel(),
        partners=orbits(tuple(density.shape), tuple(density.symmetries)),
        minimum_width=width,
        minimum_spacing=spacing,
        periodic=tuple(density.periodic),
        # Lines would leave rough edges.
        lines=_lines(max(width, spacing) + 1) if clean_size is None else (),
        brushes=(_brush(width), _brush(spacing)),
        ignore_scheme=(
            morphology.DEFAULT_IGNORE_SCHEME if clean_size is None else imageruler.IgnoreScheme.NONE
        ),
    )


def orbits(shape: tuple[int, int], symmetries: tuple[str, ...]) -> np.ndarray:
    """Return the pixels equivalent to each pixel, with shape `(num_pixels, k)`."""
    unknown = set(symmetries) - set(_IMAGES)
    if unknown:
        raise ValueError(f"Unsupported symmetries {sorted(unknown)}.")
    images = [np.arange(shape[0] * shape[1]).reshape(shape)]
    for name in symmetries:
        for _ in range(3 if name == "rotation_90" else 1):
            images = images + [_IMAGES[name](image) for image in images]
    return np.unique(np.stack([image.ravel() for image in images]), axis=0).T


def _lines(longest: int) -> tuple[np.ndarray, ...]:
    """Return centred horizontal and vertical lines, and two diagonal pairs."""
    lines = [
        np.stack([np.arange(n) - n // 2, np.zeros(n, int)], axis=1) for n in range(2, longest + 1)
    ]
    diagonals = [np.array([[0, 0], [1, 1]]), np.array([[0, 1], [1, 0]])]
    return (np.zeros((1, 2), int), *lines, *(line[:, ::-1] for line in lines), *diagonals)


@functools.lru_cache(maxsize=64)
def _kernel(scale: int) -> np.ndarray:
    return imageruler.kernel_for_length_scale(scale)


def _brush(size: int) -> np.ndarray:
    return np.argwhere(_kernel(size)) - size // 2


# ------------------------------------------------------------------------------
# Length-scale violations.
# ------------------------------------------------------------------------------


def violation_map(grid: Grid, mask: np.ndarray) -> np.ndarray:
    """Return the pixels violating the length scales, as `imageruler` judges them."""
    return _image_violations(grid, mask.reshape(grid.shape)).ravel()


def updated_violations(
    grid: Grid, old: np.ndarray, mask: np.ndarray, changed: np.ndarray
) -> np.ndarray:
    """Return `violation_map(grid, mask)`, given its value `old` before `changed` flipped.

    Flips affect only nearby pixels, so only windows around them are computed again.
    """
    if not changed.size:
        return old
    if any(grid.periodic):
        return violation_map(grid, mask)
    reach = max(grid.minimum_width, grid.minimum_spacing) + FEASIBILITY_GAP
    new = old.reshape(grid.shape).copy()
    image = mask.reshape(grid.shape)
    for box in _boxes(grid, changed, 2 * reach):
        inner = tuple(slice(max(lo - reach, 0), hi + reach) for lo, hi in box)
        outer = tuple(slice(max(lo - 2 * reach, 0), hi + 2 * reach) for lo, hi in box)
        window = _image_violations(grid, image[outer])
        offset = [i.start - o.start for i, o in zip(inner, outer, strict=True)]
        size = new[inner].shape
        new[inner] = window[offset[0] : offset[0] + size[0], offset[1] : offset[1] + size[1]]
    return new.ravel()


def _boxes(grid: Grid, pixels: np.ndarray, gap: int) -> list[tuple[tuple[int, int], ...]]:
    """Return bounding boxes `((i_lo, i_hi), (j_lo, j_hi))` of groups split by wide gaps."""
    groups = [np.divmod(pixels, grid.shape[1])]
    for axis in (0, 1):
        groups = [part for group in groups for part in _split(group, axis, gap)]
    return [tuple((int(c.min()), int(c.max()) + 1) for c in group) for group in groups]


def _split(group: tuple[np.ndarray, ...], axis: int, gap: int) -> list[tuple[np.ndarray, ...]]:
    order = np.argsort(group[axis])
    cuts = np.flatnonzero(np.diff(group[axis][order]) > gap) + 1
    return [tuple(c[part] for c in group) for part in np.split(order, cuts)]


def _image_violations(grid: Grid, image: np.ndarray) -> np.ndarray:
    solid = _phase_violations(image, grid.minimum_width, grid.periodic, grid.ignore_scheme)
    void = _phase_violations(~image, grid.minimum_spacing, grid.periodic, grid.ignore_scheme)
    return solid | void


def _phase_violations(
    image: np.ndarray,
    scale: int,
    periodic: tuple[bool, bool],
    ignore_scheme: imageruler.IgnoreScheme,
) -> np.ndarray:
    """Return `imageruler.length_scale_violations_solid(image, scale, periodic, ignore_scheme)`.

    It is several times faster, as it finds the ignored pixels once instead of for every
    scale in the feasibility gap, and stops when no violation is left.
    """
    image = np.ascontiguousarray(image)
    ignored = morphology.ignored_pixels(image, periodic, ignore_scheme)
    violations = image & ~ignored
    for larger in range(scale, scale + FEASIBILITY_GAP):
        kernel = _kernel(larger)
        violations = violations & ~morphology.binary_opening(
            image, kernel, periodic, morphology.PaddingMode.SOLID
        )
        if not violations.any():
            break
    return violations


# ------------------------------------------------------------------------------
# Moves.
# ------------------------------------------------------------------------------


def flipped(mask: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    new = mask.copy()
    new[pixels] = ~new[pixels]
    return new


def boundary(grid: Grid, mask: np.ndarray) -> np.ndarray:
    """Return the pixels with a differing pixel among their eight neighbours."""
    image = mask.reshape(grid.shape)
    differs = ndi.maximum_filter(image, 3) != ndi.minimum_filter(image, 3)
    return np.flatnonzero(differs.ravel())


def pixels_to_move(
    grid: Grid, mask: np.ndarray, extra: np.ndarray, limit: int, rng: np.random.Generator
) -> np.ndarray:
    """Return free pixels at the boundaries of features, or in the mask `extra`.

    They form whole symmetry orbits. If there are more than `limit`, the result is the
    part nearest to a random one of them.
    """
    wanted = extra.copy()
    wanted[boundary(grid, mask)] = True
    wanted = wanted[grid.partners].any(axis=1) & grid.free
    pixels = np.flatnonzero(wanted)
    if pixels.size <= limit:
        return pixels
    center = np.divmod(rng.choice(pixels), grid.shape[1])
    i, j = np.divmod(grid.partners[pixels], grid.shape[1])
    distance = np.hypot(i - center[0], j - center[1]).min(axis=1)
    nearest = np.zeros(mask.size, dtype=bool)
    nearest[pixels[np.argsort(distance, kind="stable")[:limit]]] = True
    return np.flatnonzero(nearest[grid.partners].all(axis=1))


def line_move(
    grid: Grid, mask: np.ndarray, center: tuple[int, int], line: np.ndarray, mode: str
) -> np.ndarray:
    """Return the pixels flipped by setting `line`, and its symmetry partners."""
    pixels = _covered(grid, center, line)
    if mode == "toggle":
        return pixels
    return pixels[mask[pixels] != (mode == "solid")]


def brush_move(grid: Grid, mask: np.ndarray, center: tuple[int, int], is_solid: bool) -> np.ndarray:
    """Return the pixels flipped by one touch of the solid or void brush.

    Gaps left beside the touch that are too narrow for the other brush are filled too.
    The grown phase stays a union of brush touches, up to those fillings.
    """
    own, other = grid.brushes if is_solid else grid.brushes[::-1]
    pixels = _covered(grid, center, own)
    pixels = pixels[mask[pixels] != is_solid]
    if not pixels.size:
        return pixels
    reach = 2 * int(np.ptp(other)) + 2
    painted = flipped(mask, pixels).reshape(grid.shape)
    scale = grid.minimum_spacing if is_solid else grid.minimum_width
    kernel = _kernel(scale)
    found = [pixels]
    for box in _boxes(grid, pixels, reach):
        window = tuple(slice(max(lo - reach, 0), hi + reach) for lo, hi in box)
        rest = np.ascontiguousarray(painted[window] != is_solid)
        narrow = rest & ~morphology.binary_opening(
            rest, kernel, (False, False), morphology.PaddingMode.SOLID
        )
        edge = reach // 2  # Farther pixels are not affected by this touch.
        i, j = np.nonzero(narrow)
        i, j = i + window[0].start, j + window[1].start
        near = (i >= box[0][0] - edge) & (i < box[0][1] + edge)
        near &= (j >= box[1][0] - edge) & (j < box[1][1] + edge)
        found = [*found, i[near] * grid.shape[1] + j[near]]
    pixels = np.unique(grid.partners[np.concatenate(found)])
    return pixels[grid.free[pixels] & (mask[pixels] != is_solid)]


def _covered(grid: Grid, center: tuple[int, int], offsets: np.ndarray) -> np.ndarray:
    i, j = center[0] + offsets[:, 0], center[1] + offsets[:, 1]
    inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    pixels = np.unique(grid.partners[i[inside] * grid.shape[1] + j[inside]])
    return pixels[grid.free[pixels]]


def random_moves(
    grid: Grid,
    mask: np.ndarray,
    rng: np.random.Generator,
    count: int,
    violations: np.ndarray | None = None,
    anywhere: float = 0.02,
) -> list[np.ndarray]:
    """Return up to `count` distinct random moves, mostly at the boundaries of features.

    Half are lines at a boundary. Half are brush touches, whose centre is at most a brush
    radius from a boundary, so that the boundary shifts by one pixel or more. All are brush
    touches if the grid has no lines. If there are violations, half of the moves are at these.
    """
    edge = boundary(grid, mask)
    broken = np.array([], int) if violations is None else np.flatnonzero(violations)
    radius = max(grid.minimum_width, grid.minimum_spacing) / 2
    moves = []
    for _ in range(count):
        at_edge = edge.size and rng.random() > anywhere
        pixel = edge[rng.integers(edge.size)] if at_edge else rng.integers(mask.size)
        if broken.size and rng.random() < 0.5:
            pixel = broken[rng.integers(broken.size)]
        i, j = divmod(int(pixel), grid.shape[1])
        if grid.lines and rng.random() < 0.5:
            line = grid.lines[rng.integers(len(grid.lines))]
            moves.append(line_move(grid, mask, (i, j), line, MODES[rng.integers(len(MODES))]))
        else:
            distance, angle = radius * rng.random(), 2 * np.pi * rng.random()
            center = (i + round(distance * np.cos(angle)), j + round(distance * np.sin(angle)))
            moves.append(brush_move(grid, mask, center, bool(rng.integers(2))))
    return distinct(moves)


def all_moves(grid: Grid, mask: np.ndarray, centers: np.ndarray) -> list[np.ndarray]:
    """Return every distinct move centred on one of the pixels `centers`."""
    positions = [divmod(int(center), grid.shape[1]) for center in centers]
    lines = [
        line_move(grid, mask, position, line, mode)
        for position in positions
        for line in grid.lines
        for mode in MODES
    ]
    touches = [
        brush_move(grid, mask, position, is_solid)
        for position in positions
        for is_solid in (True, False)
    ]
    return distinct(lines + touches)


def distinct(moves: Iterable[np.ndarray]) -> list[np.ndarray]:
    return list({move.tobytes(): move for move in moves if move.size}.values())


# ------------------------------------------------------------------------------
# Projection onto the length scales.
# ------------------------------------------------------------------------------


def feasible_masks(grid: Grid, mask: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Return masks near `mask` that meet the length scales, or only `mask` if it does.

    The list is empty if no such mask is found.
    """
    if not violation_map(grid, mask).any():
        return [mask]
    found = []
    for solid_first in (True, False):
        repaired = _repair(grid, _open_and_close(grid, mask, solid_first), rng)
        found = found if repaired is None else [*found, repaired]
    if not found or mask.size <= MAX_DIRECT_REPAIR_PIXELS:
        direct = _repair(grid, mask, rng)
        found = found if direct is None else [*found, direct]
    return distinct_masks(found)


def distinct_masks(masks: list[np.ndarray]) -> list[np.ndarray]:
    return list({m.tobytes(): m for m in masks}.values())


def _open_and_close(
    grid: Grid, mask: np.ndarray, solid_first: bool, repeats: int = 10
) -> np.ndarray:
    """Open the solid and void features in turn, keeping fixed pixels."""
    for step in range(2 * repeats):
        is_solid = (step % 2 == 0) == solid_first
        scale = grid.minimum_width if is_solid else grid.minimum_spacing
        opened = morphology.binary_opening(
            (mask == is_solid).reshape(grid.shape),
            _kernel(scale),
            grid.periodic,
            morphology.PaddingMode.SOLID,
        )
        mask = np.where(grid.free, opened.ravel() == is_solid, mask)
        if not violation_map(grid, mask).any():
            break
    return mask


def _repair(grid: Grid, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Remove violations by a random local search, or return `None` on failure."""
    original, violations = mask, violation_map(grid, mask)
    highest = np.array(grid.shape) - 1
    for _ in range(MAX_REPAIR_STEPS):
        if not violations.any():
            return mask
        position = divmod(int(rng.choice(np.flatnonzero(violations))), grid.shape[1])
        i, j = np.clip(np.array(position) + rng.integers(-1, 2, size=2), 0, highest)
        moves = all_moves(grid, mask, np.array([i * grid.shape[1] + j]))
        if not moves:
            continue
        masks = [flipped(mask, move) for move in moves]
        maps = [
            updated_violations(grid, violations, new, move)
            for new, move in zip(masks, moves, strict=True)
        ]
        costs = [
            m.sum() + 0.05 * (new != original).sum() + rng.exponential(0.5)
            for m, new in zip(maps, masks, strict=True)
        ]
        best = int(np.argmin(costs))
        mask, violations = masks[best], maps[best]
    return None
