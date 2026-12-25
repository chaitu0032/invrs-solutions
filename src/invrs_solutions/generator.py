"""Conditional generator of always-feasible designs, after Schubert et al. 2022.

Reference: arXiv 2201.12965, Sec. II.B. The generator builds a binary design out of solid
and void brush touches only, so it always meets the length scale of the brush. `latent`
optimises such designs, and `feasible_run` is the command line, also available as
`python -m invrs_solutions.generator`.

This is an independent implementation of the published description; no code was adapted.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from imageruler import imageruler as morphology
from totypes import symmetry

CIRCLE = "circle"
NOTCHED = "notched"
BRUSHES = (CIRCLE, NOTCHED)

# Each function maps an array to its image under one symmetry operation.
_SYMMETRY_OPERATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    symmetry.REFLECTION_NE_SW: lambda a: a[::-1, ::-1].T,
    symmetry.REFLECTION_NW_SE: lambda a: a.T,
    symmetry.REFLECTION_N_S: lambda a: a[::-1, :],
    symmetry.REFLECTION_E_W: lambda a: a[:, ::-1],
    symmetry.ROTATION_180: lambda a: a[::-1, ::-1],
    symmetry.ROTATION_90: lambda a: np.rot90(a),
}


class InfeasibleError(ValueError):
    """No design consistent with the brush and the fixed pixels was found."""


# ---------------------------------------------------------------------------------------
# Brushes.
# ---------------------------------------------------------------------------------------


def make_brush(name: str, size: int) -> np.ndarray:
    """Return a brush `size` pixels wide, as a boolean array.

    The circle is the kernel with which `imageruler` measures a length scale of `size`.
    The notched square is a square without its four corner pixels.
    """
    if name == CIRCLE:
        if size < 1:
            raise ValueError(f"A circle must be at least 1 pixel wide, got {size}.")
        return np.asarray(morphology.kernel_for_length_scale(size), bool)
    if name == NOTCHED:
        if size < 3:
            raise ValueError(f"A notched square must be at least 3 pixels wide, got {size}.")
        edge = np.isin(np.arange(size), (0, size - 1))
        return ~(edge[:, np.newaxis] & edge[np.newaxis, :])
    raise ValueError(f"Unknown brush {name!r}; expected one of {BRUSHES}.")


def declared_scale(name: str, size: int) -> int:
    """Return the length scale which `imageruler` measures for a lone brush touch.

    This is `size` for circles. Notched squares meet a width and spacing rule of
    `size - 2`, but `imageruler` uses circles, which do not fill the corners of large
    notched squares: it measures at most 9 pixels, however large the brush.
    """
    touch = np.pad(make_brush(name, size), 2 * size)
    return int(morphology.minimum_length_scale(touch)[0])


# ---------------------------------------------------------------------------------------
# The generator.
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _State:
    """Pixels of the padded array during generation.

    `solid` and `void` are the known pixels, i.e. fixed or painted. `todo` marks pixels
    of the design which no touch covers yet; it includes fixed pixels at the start.
    """

    solid: np.ndarray
    void: np.ndarray
    todo: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Touches:
    """The solid and void touches which are valid, and the pixels only one can reach."""

    valid_solid: np.ndarray
    valid_void: np.ndarray
    required_solid: np.ndarray
    required_void: np.ndarray


class FeasibleGenerator:
    """Builds binary designs in which every pixel belongs to a solid or void brush touch.

    Algorithm 1 of the paper places one touch at a time: touches that a pixel requires
    come first, and otherwise the touch with the best reward. Placing solid touches never
    invalidates another solid touch, so this class places many touches of one kind at once:
    all those whose reward beats every conflicting touch of the other kind. As in the
    paper, pixels that only one kind can reach are resolved before the kind changes, which
    is why generation cannot fail once the constructor has succeeded.
    Designs are not identical to those of one-at-a-time placement; on small random rewards
    they followed the reward at least as well on average.

    Borders: the design is padded by the brush size less one. Fixed border pixels extend
    into the padding, as the waveguides and cladding do, and touches there must agree with
    them. Beyond border pixels that are not fixed, touches may do anything.

    Symmetry: rewards of equivalent touches are made identical, and equal touches are
    placed together, so designs have exactly the requested symmetries.
    """

    def __init__(
        self,
        shape: tuple[int, int],
        brush: np.ndarray,
        fixed_solid: np.ndarray | None = None,
        fixed_void: np.ndarray | None = None,
        symmetries: tuple[str, ...] = (),
    ) -> None:
        self._shape = tuple(shape)
        self._kernel = np.asarray(brush, bool).astype(np.uint8)
        self._pad = self._kernel.shape[0] - 1
        fixed = [as_mask(mask, self._shape) for mask in (fixed_solid, fixed_void)]
        _validate(self._shape, self._kernel, fixed, tuple(symmetries))

        solid, void = (np.pad(mask, self._pad, mode="edge") for mask in fixed)
        self._inside = np.pad(np.ones(self._shape, bool), self._pad)
        self._free = self._inside & ~solid & ~void
        count = self._sum_window(self._free.astype(float))
        self._free_count = np.rint(count)
        self._representative = _orbit_representatives(count.shape, tuple(symmetries))
        self._start = self._resolve_fixed_pixels(_State(solid, void, self._inside))

    def __call__(self, reward: np.ndarray) -> np.ndarray:
        """Return the design for `reward`, where positive values favour solid."""
        reward = np.asarray(reward, np.float64)
        if reward.shape != self._shape:
            raise ValueError(f"`reward` must have shape {self._shape}, got {reward.shape}.")
        if not np.isfinite(reward).all():
            raise ValueError("`reward` must be finite.")
        solid_score, void_score = _ranks(*self._scores(reward))

        state, solid_turn = self._start, True
        for _ in range(state.todo.size):  # Each pass paints at least one pixel.
            if not state.todo.any():
                break
            touches = self._touches(state)
            if touches.required_solid.any() or touches.required_void.any():
                state = self._resolve(state, touches, solid_score, void_score)
                continue
            solid_best, void_best = self._unbeaten(state, touches, solid_score, void_score)
            place_solid = solid_best.any() if solid_turn else not void_best.any()
            state = self._place(state, solid_best if place_solid else void_best, place_solid)
            solid_turn = not place_solid
        if state.todo.any():
            raise RuntimeError("The generator did not finish; this is a bug.")
        return state.solid[self._unpad]

    @property
    def _unpad(self) -> tuple[slice, slice]:
        rows, columns = self._shape
        return np.s_[self._pad : self._pad + rows, self._pad : self._pad + columns]

    # Touches are indexed by the first row and column of the brush, so that even brush
    # sizes need no special treatment.

    def _sum_window(self, pixels: np.ndarray) -> np.ndarray:
        """Return the sum of `pixels` under each touch."""
        total = cv2.filter2D(
            pixels, cv2.CV_64F, self._kernel, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT
        )
        return total[: pixels.shape[0] - self._pad, : pixels.shape[1] - self._pad]

    def _max_window(self, pixels: np.ndarray) -> np.ndarray:
        """Return the maximum of `pixels` under each touch."""
        highest = _dilate(pixels, self._kernel, anchor=0)
        return highest[: pixels.shape[0] - self._pad, : pixels.shape[1] - self._pad]

    def _max_cover(self, touches: np.ndarray) -> np.ndarray:
        """Return, for each pixel, the maximum of `touches` over touches covering it."""
        lowest = 0 if touches.dtype == bool else -np.inf
        full = np.pad(touches, ((0, self._pad),) * 2, constant_values=lowest)
        return _dilate(full, self._kernel, anchor=self._pad)

    def _scores(self, reward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the scores of solid and void touches.

        The score is the mean reward over the pixels that a touch would set, i.e. those not
        fixed. Away from fixed pixels this orders touches as the paper's sum does. A sum
        would rank touches overhanging the border last. Touches that set no pixel are
        harmless, so they get the highest score.
        """
        total = self._sum_window(np.where(self._free, np.pad(reward, self._pad), 0.0))
        mean = total / np.maximum(self._free_count, 1)
        mean = mean.ravel()[self._representative]
        harmless = self._free_count == 0
        return np.where(harmless, np.inf, mean), np.where(harmless, np.inf, -mean)

    def _touches(self, state: _State) -> _Touches:
        valid_solid = ~self._max_window(state.void)
        valid_void = ~self._max_window(state.solid)
        possible_solid = self._max_cover(valid_solid)
        possible_void = self._max_cover(valid_void)
        if (state.todo & ~possible_solid & ~possible_void).any():
            raise InfeasibleError(
                "Some pixels can be neither solid nor void: the fixed pixels do not "
                "allow a design made with this brush."
            )
        return _Touches(
            valid_solid,
            valid_void,
            required_solid=state.todo & ~possible_void,
            required_void=state.todo & ~possible_solid,
        )

    def _place(self, state: _State, touches: np.ndarray, is_solid: bool) -> _State:
        painted = self._max_cover(touches) & self._inside
        if not (painted & state.todo).any():
            raise RuntimeError("The generator made no progress; this is a bug.")
        return _State(
            solid=state.solid | painted if is_solid else state.solid,
            void=state.void if is_solid else state.void | painted,
            todo=state.todo & ~painted,
        )

    def _resolve(
        self, state: _State, touches: _Touches, solid_score: np.ndarray, void_score: np.ndarray
    ) -> _State:
        """Place touches of one kind which cover pixels that require it."""
        if touches.required_solid.any():
            chosen = self._best_covering(touches.required_solid, touches.valid_solid, solid_score)
            return self._place(state, chosen, is_solid=True)
        chosen = self._best_covering(touches.required_void, touches.valid_void, void_score)
        return self._place(state, chosen, is_solid=False)

    def _best_covering(
        self, required: np.ndarray, valid: np.ndarray, score: np.ndarray
    ) -> np.ndarray:
        """Return touches that are the best choice for every required pixel they cover."""
        useful = valid & self._max_window(required)
        best = self._max_cover(np.where(useful, score, -np.inf))
        return useful & (score >= self._max_window(np.where(required, best, -np.inf)))

    def _unbeaten(
        self, state: _State, touches: _Touches, solid_score: np.ndarray, void_score: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return solid and void touches which no conflicting touch outscores.

        Solid wins ties, so the best touch overall is always among those returned.
        """
        sets_pixels = self._max_window(state.todo)
        solid = np.where(touches.valid_solid & sets_pixels, solid_score, -np.inf)
        void = np.where(touches.valid_void & sets_pixels, void_score, -np.inf)
        return (
            (solid > -np.inf) & (solid >= self._strongest_rival(void)),
            (void > -np.inf) & (void > self._strongest_rival(solid)),
        )

    def _strongest_rival(self, score: np.ndarray) -> np.ndarray:
        """Return the best of `score` among touches sharing a design pixel with each touch."""
        return self._max_window(np.where(self._inside, self._max_cover(score), -np.inf))

    def _resolve_fixed_pixels(self, state: _State) -> _State:
        """Place touches until required pixels, if any, are all solid or all void.

        This covers the fixed pixels, for which both kinds may be required at once. The
        touches chosen set as few free pixels as possible. Being greedy, this may in
        principle reject unusual fixed pixels for which a design exists.
        """
        touches = self._touches(state)
        while touches.required_solid.any() and touches.required_void.any():
            newly_set = self._sum_window((self._free & state.todo).astype(float))
            score = -np.rint(newly_set)
            for is_solid in (True, False):
                required = touches.required_solid if is_solid else touches.required_void
                valid = touches.valid_solid if is_solid else touches.valid_void
                if required.any():
                    chosen = self._best_covering(required, valid, score)
                    state = self._place(state, chosen, is_solid)
                    touches = self._touches(state)
        return state


def generate(
    reward: np.ndarray,
    brush: np.ndarray,
    fixed_solid: np.ndarray | None = None,
    fixed_void: np.ndarray | None = None,
    symmetries: tuple[str, ...] = (),
) -> np.ndarray:
    """Return a feasible design for `reward`; see `FeasibleGenerator`."""
    shape = np.asarray(reward).shape
    return FeasibleGenerator(shape, brush, fixed_solid, fixed_void, symmetries)(reward)


def _ranks(*scores: np.ndarray) -> list[np.ndarray]:
    """Replace scores by their common ranks, which single precision holds exactly.

    Only the order of scores matters, and this halves the time of generation.
    """
    _, ranks = np.unique(np.concatenate([s.ravel() for s in scores]), return_inverse=True)
    if ranks.size >= 2**24:
        raise ValueError("The design has too many pixels.")
    parts = np.split(ranks.astype(np.float32), len(scores))
    return [part.reshape(s.shape) for part, s in zip(parts, scores, strict=True)]


def _dilate(array: np.ndarray, kernel: np.ndarray, anchor: int) -> np.ndarray:
    source = array.astype(np.uint8) if array.dtype == bool else array
    return cv2.dilate(source, kernel, anchor=(anchor, anchor)).astype(array.dtype)


def as_mask(mask: Any, shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, bool)
    mask = np.asarray(mask, bool)
    if mask.shape != shape:
        raise ValueError(f"Fixed pixels must have shape {shape}, got {mask.shape}.")
    return mask


def _validate(
    shape: tuple[int, ...], kernel: np.ndarray, fixed: list[np.ndarray], symmetries: tuple[str, ...]
) -> None:
    if len(shape) != 2:
        raise ValueError(f"Designs must have a two-dimensional shape, got {shape}.")
    if kernel.shape[0] != kernel.shape[1] or not kernel.any():
        raise ValueError("The brush must be a square array with at least one pixel set.")
    if not all((op(kernel) == kernel).all() for op in _SYMMETRY_OPERATIONS.values()):
        raise ValueError("The brush must have the symmetries of a square.")
    if (fixed[0] & fixed[1]).any():
        raise ValueError("Some pixels are fixed to both solid and void.")
    for name in symmetries:
        if name not in _SYMMETRY_OPERATIONS:
            raise ValueError(f"Unknown symmetry {name!r}.")
        if name in symmetry.SYMMETRIES_REQUIRING_SQUARE_ARRAYS and shape[0] != shape[1]:
            raise ValueError(f"{name} needs a square design, got shape {shape}.")
        if any((_SYMMETRY_OPERATIONS[name](mask) != mask).any() for mask in fixed):
            raise ValueError(f"The fixed pixels lack the symmetry {name}.")


def _orbit_representatives(shape: tuple[int, ...], symmetries: tuple[str, ...]) -> np.ndarray:
    """Return, for each element, the lowest flat index among its symmetric images."""
    lowest = np.arange(np.prod(shape)).reshape(shape)
    while True:
        updated = lowest
        for name in symmetries:
            updated = np.minimum(updated, _SYMMETRY_OPERATIONS[name](updated))
        if (updated == lowest).all():
            return lowest
        lowest = updated


if __name__ == "__main__":
    from invrs_solutions import feasible_run

    feasible_run.main()
