"""Binary designs that always meet the minimum feature size.

The design is made of solid and void touches of a circular brush, as in the conditional
generator of Schubert et al. 2022 (arXiv 2201.12965, Sec. II.B). Many touches are placed
at once: all those whose reward beats every conflicting touch of the other kind. This is
the scheme of `invrs_solutions/generator.py`, rewritten for periodic designs.

Touches are indexed by the first row and column of the brush, and wrap around. A design
that is not periodic is padded with its fixed border pixels, so that nothing wraps.
"""

import dataclasses

import cv2
import imageruler
import numpy as np
from totypes import symmetry

_OPERATIONS = {
    symmetry.REFLECTION_NW_SE: (lambda a: a.T, ()),
    symmetry.REFLECTION_N_S: (lambda a: a[::-1], (0,)),
    symmetry.REFLECTION_E_W: (lambda a: a[:, ::-1], (1,)),
}


@dataclasses.dataclass(frozen=True)
class _State:
    solid: np.ndarray
    void: np.ndarray
    todo: np.ndarray
    """Pixels of the design that no touch covers yet."""


class Legaliser:
    """Turns a reward for solid into a legal binary design that follows it."""

    def __init__(
        self,
        shape: tuple[int, int],
        length_px: int,
        periodic: tuple[bool, bool],
        fixed_solid: np.ndarray | None = None,
        fixed_void: np.ndarray | None = None,
        symmetries: tuple[str, ...] = (),
    ) -> None:
        """Prepare the brush and the fixed pixels, for designs of the given shape."""
        self._brush = np.asarray(imageruler.kernel_for_length_scale(length_px), np.uint8)
        self._reach = self._brush.shape[0] - 1
        solid, void = (
            np.zeros(shape, bool) if mask is None else np.asarray(mask, bool)
            for mask in (fixed_solid, fixed_void)
        )
        if all(periodic):
            if solid.any() or void.any():
                raise ValueError("Fixed pixels of periodic designs are not supported.")
            margin = 0
        else:
            border = np.ones(shape, bool)
            border[1:-1, 1:-1] = False
            if not (solid | void)[border].all():
                raise ValueError("Designs that are not periodic need fixed border pixels.")
            margin = 2 * self._brush.shape[0]
        self._inside = np.pad(np.ones(shape, bool), margin)
        self._crop = tuple(slice(margin, margin + n) for n in shape)
        self._margin = margin
        solid, void = (np.pad(mask, margin, mode="edge") for mask in (solid, void))
        self._free = self._inside & ~solid & ~void
        self._free_count = np.rint(self._sum_under(self._free.astype(float)))
        self._orbits = self._orbit_labels(symmetries)
        self._start = self._cover_fixed(_State(solid, void, self._inside))

    def __call__(self, reward: np.ndarray) -> np.ndarray:
        """Return the design, as booleans; positive rewards favour solid."""
        reward = np.asarray(reward, float)
        if not np.isfinite(reward).all():
            raise ValueError("The reward must be finite.")
        total = self._sum_under(np.where(self._free, np.pad(reward, self._margin), 0.0))
        mean = (total / np.maximum(self._free_count, 1)).ravel()[self._orbits]
        idle = self._free_count == 0
        solid_score, void_score = np.where(idle, np.inf, mean), np.where(idle, np.inf, -mean)
        state, solid_turn = self._start, True
        while state.todo.any():
            forced = self._place_required(state, solid_score, void_score)
            if forced is not None:
                state = forced
                continue
            solid, void = self._unbeaten(state, solid_score, void_score)
            use_solid = bool(solid.any()) if solid_turn else not void.any()
            state = self._place(state, solid if use_solid else void, use_solid)
            solid_turn = not use_solid
        return state.solid[self._crop]

    # Windows of the brush. `under` looks from a touch to its pixels, `cover` from a pixel
    # to the touches that contain it.

    def _sum_under(self, pixels: np.ndarray) -> np.ndarray:
        padded = np.pad(pixels, ((0, self._reach),) * 2, mode="wrap")
        kernel = self._brush.astype(float)
        summed = cv2.filter2D(padded, cv2.CV_64F, kernel, anchor=(0, 0))
        return summed[: pixels.shape[0], : pixels.shape[1]]

    def _max_under(self, pixels: np.ndarray) -> np.ndarray:
        padded = np.pad(pixels, ((0, self._reach),) * 2, mode="wrap")
        return self._dilate(padded, 0)[: pixels.shape[0], : pixels.shape[1]]

    def _max_cover(self, touches: np.ndarray) -> np.ndarray:
        padded = np.pad(touches, ((self._reach, 0),) * 2, mode="wrap")
        return self._dilate(padded, self._reach)[self._reach :, self._reach :]

    def _dilate(self, array: np.ndarray, anchor: int) -> np.ndarray:
        source = array.astype(np.uint8) if array.dtype == bool else array
        return cv2.dilate(source, self._brush, anchor=(anchor, anchor)).astype(array.dtype)

    def _orbit_labels(self, symmetries: tuple[str, ...]) -> np.ndarray:
        """Return, for each touch, the lowest index of all touches equivalent to it."""
        labels = np.arange(self._inside.size).reshape(self._inside.shape)
        unknown = set(symmetries) - set(_OPERATIONS)
        if unknown:
            raise ValueError(f"Unsupported symmetries: {sorted(unknown)}.")
        for _ in range(2 * len(symmetries)):
            for name in symmetries:
                transform, flipped = _OPERATIONS[name]
                image = np.roll(transform(labels), [-self._reach] * len(flipped), flipped)
                labels = np.minimum(labels, image)
        return labels

    def _place(self, state: _State, touches: np.ndarray, is_solid: bool) -> _State:
        painted = self._max_cover(touches) & self._inside
        if not (painted & state.todo).any():
            raise RuntimeError("The legaliser made no progress; this is a bug.")
        return _State(
            solid=state.solid | painted if is_solid else state.solid,
            void=state.void if is_solid else state.void | painted,
            todo=state.todo & ~painted,
        )

    def _place_required(
        self, state: _State, solid_score: np.ndarray, void_score: np.ndarray
    ) -> _State | None:
        """Place touches over pixels that only one kind can still reach, if there are any."""
        valid_solid = ~self._max_under(state.void)
        valid_void = ~self._max_under(state.solid)
        needs_solid = state.todo & ~self._max_cover(valid_void)
        needs_void = state.todo & ~self._max_cover(valid_solid)
        if (needs_solid & needs_void).any():
            raise ValueError("The fixed pixels do not allow a design made with this brush.")
        if needs_solid.any():
            chosen = self._best_covering(needs_solid, valid_solid, solid_score)
            return self._place(state, chosen, is_solid=True)
        if needs_void.any():
            chosen = self._best_covering(needs_void, valid_void, void_score)
            return self._place(state, chosen, is_solid=False)
        return None

    def _best_covering(
        self, needed: np.ndarray, valid: np.ndarray, score: np.ndarray
    ) -> np.ndarray:
        """Return touches that are the best choice for each needed pixel they cover."""
        useful = valid & self._max_under(needed)
        best = self._max_cover(np.where(useful, score, -np.inf))
        return useful & (score >= self._max_under(np.where(needed, best, -np.inf)))

    def _unbeaten(
        self, state: _State, solid_score: np.ndarray, void_score: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the touches that no conflicting touch of the other kind outscores."""
        useful = self._max_under(state.todo)
        solid = np.where(~self._max_under(state.void) & useful, solid_score, -np.inf)
        void = np.where(~self._max_under(state.solid) & useful, void_score, -np.inf)

        def rival(score: np.ndarray) -> np.ndarray:
            return self._max_under(np.where(self._inside, self._max_cover(score), -np.inf))

        return (
            (solid > -np.inf) & (solid >= rival(void)),
            (void > -np.inf) & (void > rival(solid)),
        )

    def _cover_fixed(self, state: _State) -> _State:
        """Cover the fixed pixels, with touches that set as few free pixels as possible."""
        for is_solid in (True, False):
            while True:
                own, other = (state.solid, state.void)[:: 1 if is_solid else -1]
                needed = state.todo & own
                if not needed.any():
                    break
                newly_set = self._sum_under((self._free & state.todo).astype(float))
                valid = ~self._max_under(other)
                if not (self._max_cover(valid) | ~needed).all():
                    raise ValueError("The fixed pixels do not allow a design with this brush.")
                chosen = self._best_covering(needed, valid, -np.rint(newly_set))
                state = self._place(state, chosen, is_solid)
        return state
