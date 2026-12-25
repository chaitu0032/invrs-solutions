"""Legaliser: finds a binary periodic pattern, near a given one, that has no features
smaller than the minimum length scale measured by the leaderboard's imageruler.

Violating pixels are found with imageruler's own kernels and ignore rules. Each cluster
of them is either erased or covered by one touch of the circular brush, whichever leaves
the fewest violations and changes the fewest (weighted) pixels. If this does not
converge, it is repeated from increasingly blurred copies of the pattern. Success is
always decided by `imageruler.minimum_length_scale`; a failure returns no pattern.

`brush_moves` lists the small boundary shifts that such brush touches can make.
This module needs only numpy, scipy and imageruler.
"""

import dataclasses
import functools
import time
from typing import Any

import imageruler
import numpy as onp
from imageruler import imageruler as ruler
from scipy import ndimage

Array = onp.ndarray[Any, Any]

MIN_LENGTH_PX = 10
PERIODIC = (True, True)
# Blur (standard deviation in pixels) applied for successive starting points.
START_BLURS = (0.0, 1.5, 3.0, 5.0)
# Patterns with more violating pixels are first cleaned by opening and closing.
MAX_REPAIRABLE_VIOLATIONS = 800
MAX_SWEEPS = 60
# Score penalty per weighted pixel change, relative to one remaining violating pixel.
CHANGE_PENALTY = 0.3
EIGHT_CONNECTED = onp.ones((3, 3), dtype=bool)


@dataclasses.dataclass(frozen=True)
class Legalised:
    """Outcome of a legalisation.

    Attributes:
        pattern: The feasible boolean pattern, or `None` if none was found.
        changed: Number of pixels that differ from the thresholded input.
        length_scale: `(width, spacing)` of `pattern`; zeros if there is none.
        seconds: Duration.
        blur: Blur of the starting point that led to success.
    """

    pattern: Array | None
    changed: int
    length_scale: tuple[int, int]
    seconds: float
    blur: float

    @property
    def feasible(self) -> bool:
        """Whether a feasible pattern was found."""
        return self.pattern is not None


@functools.lru_cache(maxsize=64)
def brush(size: int) -> Array:
    """Return imageruler's circular kernel with the given diameter."""
    return ruler.kernel_for_length_scale(size)


@functools.lru_cache(maxsize=64)
def brush_offsets(size: int) -> Array:
    """Return the `(row, column)` offsets of the pixels in a brush, shape `(n, 2)`."""
    return onp.argwhere(brush(size))


def brush_indices(corner: Array, size: int, shape: tuple[int, ...]) -> tuple[Any, Any]:
    """Return the periodic pixel indices of brushes with the given corner(s)."""
    pixels = corner[..., onp.newaxis, :] + brush_offsets(size)
    return pixels[..., 0] % shape[0], pixels[..., 1] % shape[1]


def brush_moves(
    pattern: Array, phase: bool, size: int, pixels: tuple[int, int]
) -> tuple[Array, Array]:
    """Return the brush touches that switch a number of pixels in the given range.

    Args:
        pattern: The boolean pattern.
        phase: Whether the brush paints solid or void.
        size: Diameter of the brush.
        pixels: Smallest and largest number of pixels that may change.

    Returns:
        The corners of the brush positions, shape `(n, 2)`, and the pixel counts.
    """
    counts = onp.rint(brush_sum(pattern != phase, size)).astype(int)
    corners = onp.argwhere((counts >= pixels[0]) & (counts <= pixels[1]))
    return corners, counts[corners[:, 0], corners[:, 1]]


def brush_sum(values: Array, size: int) -> Array:
    """Return the sum of `values` under a brush, for each periodic corner position."""
    shape = values.shape[-2:]
    kernel = onp.zeros(shape)
    kernel[:size, :size] = brush(size)
    spectrum = onp.fft.rfft2(values) * onp.conj(onp.fft.rfft2(kernel))
    return onp.fft.irfft2(spectrum, s=shape)


def violations(
    solid: Array,
    length: int = MIN_LENGTH_PX,
    periodic: tuple[bool, bool] = PERIODIC,
) -> Array:
    """Return `imageruler.length_scale_violations_solid`, but stop when none is left."""
    ignored = ruler.ignored_pixels(solid, periodic, ruler.DEFAULT_IGNORE_SCHEME)
    remaining = solid & ~ignored
    for size in range(length, length + ruler.DEFAULT_FEASIBILITY_GAP_ALLOWANCE):
        opened = ruler.binary_opening(
            solid, brush(size), periodic, ruler.PaddingMode.SOLID
        )
        remaining = remaining & ~opened
        if not remaining.any():
            break
    return remaining


def count_violations(
    pattern: Array,
    length: int = MIN_LENGTH_PX,
    periodic: tuple[bool, bool] = PERIODIC,
) -> int:
    """Return the number of violating solid and void pixels."""
    solid = violations(pattern, length, periodic)
    return int(solid.sum() + violations(~pattern, length, periodic).sum())


def length_scale(pattern: Array) -> tuple[int, int]:
    """Return the `(width, spacing)` in pixels, measured as on the leaderboard."""
    width, spacing = imageruler.minimum_length_scale(pattern, periodic=PERIODIC)
    return int(width), int(spacing)


def is_feasible(pattern: Array, length: int = MIN_LENGTH_PX) -> bool:
    """Return the leaderboard's verdict, with a fast exit for infeasible patterns."""
    if violations(pattern, length).any() or violations(~pattern, length).any():
        return False
    return min(length_scale(pattern)) >= length


def legalise(
    density: Array,
    weight: Array | None = None,
    length: int = MIN_LENGTH_PX,
    seed: int = 0,
    max_seconds: float = 5.0,
    blurs: tuple[float, ...] = START_BLURS,
) -> Legalised:
    """Return a feasible pattern close to the thresholded `density`.

    Args:
        density: Boolean, or real with values in `[0, 1]`; at least 0.5 is solid.
        weight: Optional nonnegative cost of changing each pixel, e.g. the magnitude of
            the gradient. Only relative values matter.
        length: Minimum width and spacing in pixels.
        seed: Seed for the random choices made when the repair stagnates.
        max_seconds: Time limit, checked between sweeps.
        blurs: Blurs of the starting points, tried in order.

    Returns:
        The result, which is only labelled feasible if imageruler agrees.
    """
    start = time.monotonic()
    density = _validated(density)
    cost = _normalised_cost(weight, density.shape)
    reference = density >= 0.5
    rng = onp.random.default_rng(seed)
    for blur in blurs:
        initial = reference
        if blur > 0:
            initial = ndimage.gaussian_filter(density, blur, mode="wrap") >= 0.5
        deadline = start + max_seconds
        pattern = _repair(initial, reference, cost, length, rng, deadline)
        if pattern is not None and is_feasible(pattern, length):
            trimmed = _undo_needless_changes(pattern, reference, length, deadline)
            pattern = trimmed if is_feasible(trimmed, length) else pattern
            return Legalised(
                pattern=pattern,
                changed=int((pattern != reference).sum()),
                length_scale=length_scale(pattern),
                seconds=time.monotonic() - start,
                blur=blur,
            )
        if time.monotonic() > deadline:
            break
    return Legalised(None, 0, (0, 0), time.monotonic() - start, 0.0)


def _validated(density: Array) -> Array:
    """Return `density` as floats, after checking its shape and values."""
    density = onp.asarray(density, dtype=float)
    if density.ndim != 2 or min(density.shape) < 4 * MIN_LENGTH_PX:
        raise ValueError(f"Expected a large rank-2 array, but got {density.shape}")
    if not onp.isfinite(density).all() or density.min() < 0 or density.max() > 1:
        raise ValueError("`density` must be finite, with values between 0 and 1")
    return density


def _normalised_cost(weight: Array | None, shape: tuple[int, ...]) -> Array:
    """Return the cost of changing each pixel: at least 0.5, and 1 on average."""
    if weight is None:
        return onp.ones(shape)
    weight = onp.asarray(weight, dtype=float)
    if weight.shape != shape or not onp.isfinite(weight).all() or weight.min() < 0:
        raise ValueError("`weight` must be finite, nonnegative and match `density`")
    mean = weight.mean()
    return onp.ones(shape) if mean == 0 else 0.5 + 0.5 * weight / mean


def _open_and_close(pattern: Array, length: int, rounds: int = 3) -> Array:
    """Return `pattern` after alternating openings of its solid and void regions."""
    for _ in range(rounds):
        for invert in (False, True):
            opened = ruler.binary_opening(
                pattern ^ invert, brush(length), PERIODIC, ruler.PaddingMode.SOLID
            )
            pattern = opened ^ invert
    return pattern


def _repair(
    pattern: Array,
    reference: Array,
    cost: Array,
    length: int,
    rng: onp.random.Generator,
    deadline: float,
) -> Array | None:
    """Return a pattern without violations, or `None` if the search did not converge."""
    if count_violations(pattern, length) > MAX_REPAIRABLE_VIOLATIONS:
        pattern = _open_and_close(pattern, length)
    seen: set[bytes] = set()
    noise = 0.0
    for _ in range(MAX_SWEEPS):
        clusters = _violating_clusters(pattern, length)
        if not clusters:
            return pattern
        if time.monotonic() > deadline:
            return None
        key = onp.packbits(pattern).tobytes()
        # Randomise more strongly each time that the search returns to an old state.
        noise = min(noise + 0.5, 3.0) if key in seen else noise * 0.8
        seen = seen | {key}
        for phase, pixels in clusters:
            pattern = _fix_cluster(
                pattern, reference, cost, phase, pixels, length, rng, noise
            )
    return None


def _violating_clusters(pattern: Array, length: int) -> list[tuple[bool, Array]]:
    """Return `(phase, pixel indices)` for each connected group of violating pixels."""
    clusters = []
    for phase in (True, False):
        found = violations(pattern == phase, length)
        labels, number = ndimage.label(found, structure=EIGHT_CONNECTED)
        clusters += [(phase, onp.argwhere(labels == i + 1)) for i in range(number)]
    return clusters


def _fix_cluster(
    pattern: Array,
    reference: Array,
    cost: Array,
    phase: bool,
    pixels: Array,
    length: int,
    rng: onp.random.Generator,
    noise: float,
) -> Array:
    """Return the pattern after the best local edit that removes the violation."""
    pixels = pixels[pattern[pixels[:, 0], pixels[:, 1]] == phase]
    if len(pixels) == 0:
        return pattern
    rows, columns = _window(pixels, 2 * length + 14, pattern.shape)
    window = onp.ix_(rows, columns)
    periodic = (len(rows) == pattern.shape[0], len(columns) == pattern.shape[1])

    def score(option: Array) -> float:
        changes = (cost[window] * (option[window] != reference[window])).sum()
        remaining = count_violations(option[window], length, periodic)
        return float(remaining + CHANGE_PENALTY * changes)

    options = [_with(pattern, (pixels[:, 0], pixels[:, 1]), not phase)]
    for index in _touches(pattern, cost, phase, pixels, length, rng, noise):
        options.append(_with(pattern, index, phase))
    scores = onp.asarray([score(option) for option in options])
    scores = scores * (1 + noise * rng.random(len(scores)))
    return options[int(onp.argmin(scores))]


def _with(pattern: Array, index: tuple[Any, Any], value: bool) -> Array:
    """Return a copy of `pattern` with the indexed pixels set to `value`."""
    result = pattern.copy()
    result[index] = value
    return result


def _window(pixels: Array, margin: int, shape: tuple[int, ...]) -> tuple[Array, Array]:
    """Return the periodic rows and columns within `margin` of the pixels."""
    ranges = []
    for axis, size in enumerate(shape):
        low = pixels[:, axis].min() - margin
        high = pixels[:, axis].max() + margin + 1
        if high - low >= size:
            low, high = 0, size
        ranges.append(onp.arange(low, high) % size)
    return ranges[0], ranges[1]


def _touches(
    pattern: Array,
    cost: Array,
    phase: bool,
    pixels: Array,
    length: int,
    rng: onp.random.Generator,
    noise: float,
) -> list[tuple[Any, Any]]:
    """Return pixel indices of the cheapest brush touches that cover the violation."""
    target = pixels[rng.integers(len(pixels))]
    corners = target - brush_offsets(length)
    index = brush_indices(corners, length, pattern.shape)
    is_target = onp.zeros(pattern.shape, dtype=bool)
    is_target[pixels[:, 0], pixels[:, 1]] = True
    fill_cost = (cost[index] * (pattern[index] != phase)).sum(axis=1)
    fill_cost = fill_cost - is_target[index].sum(axis=1)
    fill_cost = fill_cost + noise * 5 * rng.random(len(corners))
    best = onp.argsort(fill_cost)[:2]
    return [(index[0][i], index[1][i]) for i in best]


def _undo_needless_changes(
    pattern: Array, reference: Array, length: int, deadline: float
) -> Array:
    """Return `pattern` with changed regions restored where this remains feasible."""
    labels, number = ndimage.label(pattern != reference, structure=EIGHT_CONNECTED)
    for i in range(number):
        if time.monotonic() > deadline:
            break
        restored = onp.where(labels == i + 1, reference, pattern)
        if count_violations(restored, length) == 0:
            pattern = restored
    return pattern
