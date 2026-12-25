"""Measures and enforces the 50 nm minimum width and spacing of a design.

`measure` is the leaderboard's own check: `imageruler.minimum_length_scale` on the
whole array, padding included. `legalize` looks for a nearby design that passes it.
`length_scale_constraints` is a differentiable stand-in for use during optimisation.
"""

import dataclasses
from collections.abc import Callable, Sequence

import cv2
import imageruler
import jax
import jax.numpy as jnp
import numpy as np
from imageruler import imageruler as morphology
from invrs_opt.parameterization import base, filter_project, transforms
from totypes import types

# One thread per core stalls on shared machines that limit us to a few cores.
cv2.setNumThreads(1)

DEFAULT_PIXELS = 10  # 50 nm on the challenge's 5 nm grid.
THRESHOLDS = (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7)
EXTRA_BRUSH_PIXELS = (0, 1, 2)
MAX_SWEEPS = 40
LARGEST_MEASURED_PIXELS = 40

# Thresholds for the Gaussian filter that invrs-opt uses, whose full width at half
# maximum equals the minimum feature size b, so sigma = b / 2.355. A straight latent
# strip of width b peaks at erf(b / (2 sqrt(2) sigma)) = erf(0.833) = 0.761 once
# filtered, and is printed about b wide at the 0.5 level. A solid ridge peaking below
# 0.76 is thus too thin, and so, by symmetry, is a void trough bottoming above 0.24.
# (A conic filter with thresholds 0.75 and 0.25 needs a 50 nm, 10 pixel, radius.)
SOLID_THRESHOLD = 0.76
VOID_THRESHOLD = 0.24
RIDGE_SELECTIVITY = 8.0
INDICATOR_BETA = 16.0


@dataclasses.dataclass(frozen=True)
class LengthScale:
    """Minimum solid width and void spacing, in pixels."""

    width: int
    spacing: int


@dataclasses.dataclass(frozen=True)
class Legalized:
    """Outcome of `legalize`; `binary` is None exactly when no legal design was found."""

    binary: np.ndarray | None
    length_scale: LengthScale | None
    pixels_changed: int | None
    method: str

    @property
    def ok(self) -> bool:
        """Return whether a verified legal design was found."""
        return self.binary is not None


def measure(
    binary: np.ndarray, periodic: tuple[bool, bool] = (False, False)
) -> LengthScale:
    """Measure a boolean design exactly as the leaderboard does."""
    if binary.dtype != bool:
        raise ValueError(f"Expected a boolean array, got {binary.dtype}.")
    width, spacing = imageruler.minimum_length_scale(
        np.ascontiguousarray(binary), periodic=(bool(periodic[0]), bool(periodic[1]))
    )
    return LengthScale(int(width), int(spacing))


def measure_up_to(
    binary: np.ndarray,
    periodic: tuple[bool, bool] = (False, False),
    largest: int = LARGEST_MEASURED_PIXELS,
) -> LengthScale:
    """Measure like `measure`, but report features above `largest` pixels as `largest`.

    The official search tries ever larger brushes, which takes minutes if a design is
    sparse. This one stops early, so use `measure` for a design's final check.
    """

    def widest(phase: np.ndarray) -> int:
        return morphology.maximum_true_arg(
            nearly_monotonic_fn=lambda size: _passes(phase, size, periodic),
            min_arg=1,
            max_arg=largest,
            non_monotonic_allowance=morphology.DEFAULT_FEASIBILITY_GAP_ALLOWANCE,
        )

    return LengthScale(widest(binary), widest(~binary))


def images(array: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return the eight images of a square array under D4."""
    rotated = tuple(np.rot90(array, k) for k in range(4))
    return (*rotated, *(r.T for r in rotated))


def is_symmetric(array: np.ndarray) -> bool:
    """Return whether a square array has all four reflection symmetries exactly."""
    return all(np.array_equal(array, image) for image in images(array))


def _passes(binary: np.ndarray, size: int, periodic: tuple[bool, bool]) -> bool:
    """Return whether solid passes imageruler's own test at one brush size."""
    violations = morphology.length_scale_violations_solid(
        np.ascontiguousarray(binary), size, periodic
    )
    return not violations.any()


def verified_scale(
    binary: np.ndarray,
    fixed_void: np.ndarray,
    min_width: int = DEFAULT_PIXELS,
    min_spacing: int = DEFAULT_PIXELS,
    periodic: tuple[bool, bool] = (False, False),
) -> LengthScale | None:
    """Return a legal design's measured length scale, or None if it is not legal.

    A legal design is symmetric, stays in its region and is wide enough. `record`
    repeats the measurement with the official, uncapped `measure`.
    """
    if np.any(binary & fixed_void) or not is_symmetric(binary):
        return None
    if not (
        _passes(binary, min_width, periodic) and _passes(~binary, min_spacing, periodic)
    ):
        return None
    scale = measure_up_to(binary, periodic)
    legal = scale.width >= min_width and scale.spacing >= min_spacing
    return scale if legal else None


def _threshold(density: np.ndarray, level: float, fixed_void: np.ndarray) -> np.ndarray:
    """Threshold a density, keeping it exactly symmetric and inside its region."""
    mean = np.mean(np.stack(images(density.astype(np.float64))), axis=0)
    solid = (mean > level) & ~fixed_void
    # Rounding can break ties unevenly, so keep only what every image agrees on.
    return np.logical_and.reduce(images(solid))


def _open(binary: np.ndarray, size: int, periodic: tuple[bool, bool]) -> np.ndarray:
    """Remove solid that a brush of diameter `size` cannot paint."""
    return morphology.binary_opening(
        np.ascontiguousarray(binary),
        imageruler.kernel_for_length_scale(size),
        periodic,
        morphology.PaddingMode.SOLID,
    )


def _repair(
    binary: np.ndarray,
    fixed_void: np.ndarray,
    sizes: tuple[int, int],
    solid_first: bool,
    periodic: tuple[bool, bool],
) -> np.ndarray:
    """Open solid and void in turn until nothing changes or the sweeps run out."""
    width, spacing = sizes

    def open_solid(x: np.ndarray) -> np.ndarray:
        return _open(x, width, periodic)

    def open_void(x: np.ndarray) -> np.ndarray:
        return ~_open(~x, spacing, periodic) & ~fixed_void

    order = (open_solid, open_void) if solid_first else (open_void, open_solid)
    for _ in range(MAX_SWEEPS):
        updated = order[1](order[0](binary))
        if np.array_equal(updated, binary):
            break
        binary = updated
    return binary


def legal_candidates(
    density: np.ndarray,
    fixed_void: np.ndarray,
    min_width: int = DEFAULT_PIXELS,
    min_spacing: int = DEFAULT_PIXELS,
    periodic: tuple[bool, bool] = (False, False),
    thresholds: Sequence[float] = THRESHOLDS,
) -> tuple[Legalized, ...]:
    """Return distinct verified legal designs, fewest changed pixels first.

    Changes are counted against the design thresholded at 0.5. The nearest candidate
    is not always the best device, so consider simulating several.
    """
    _validate(density, fixed_void)
    nominal = _threshold(density, 0.5, fixed_void)
    limits = (min_width, min_spacing, periodic)
    scale = verified_scale(nominal, fixed_void, *limits) if nominal.any() else None
    if scale is not None:
        return (Legalized(nominal, scale, 0, "unchanged"),)
    found: tuple[Legalized, ...] = ()
    seen: set[bytes] = set()
    for level in thresholds:
        start = _threshold(density, level, fixed_void)
        for extra in EXTRA_BRUSH_PIXELS:
            sizes = (min_width + extra, min_spacing + extra)
            for solid_first in (True, False):
                result = _repair(start, fixed_void, sizes, solid_first, periodic)
                key = np.packbits(result).tobytes()
                if key in seen:
                    continue
                seen.add(key)
                if not result.any():
                    continue
                scale = verified_scale(result, fixed_void, *limits)
                if scale is None:
                    continue
                order = "solid first" if solid_first else "void first"
                changed = int(np.sum(result != nominal))
                method = f"threshold {level:g}, brush {sizes}, {order}"
                found = (*found, Legalized(result, scale, changed, method))
    return tuple(sorted(found, key=lambda c: c.pixels_changed or 0))


def legalize(
    density: np.ndarray,
    fixed_void: np.ndarray,
    min_width: int = DEFAULT_PIXELS,
    min_spacing: int = DEFAULT_PIXELS,
    periodic: tuple[bool, bool] = (False, False),
) -> Legalized:
    """Return a legal design near `density`, or a result whose `ok` is False.

    Thresholds are tried from 0.5 outwards, stopping at the first that yields a legal
    design. A binary input gives the same result at every threshold.
    """
    binary = bool(np.all((density == 0) | (density == 1)))
    for level in THRESHOLDS[:1] if binary else THRESHOLDS:
        candidates = legal_candidates(
            density, fixed_void, min_width, min_spacing, periodic, (level,)
        )
        if candidates:
            return candidates[0]
    return Legalized(None, None, None, "failed: no candidate passed the check")


def _validate(density: np.ndarray, fixed_void: np.ndarray) -> None:
    """Reject inputs that cannot describe a square design with values in [0, 1]."""
    if density.ndim != 2 or density.shape[0] != density.shape[1]:
        raise ValueError(f"Expected a square design, got shape {density.shape}.")
    if density.shape != fixed_void.shape or fixed_void.dtype != bool:
        raise ValueError("`fixed_void` must be boolean and match the design's shape.")
    if not np.all(np.isfinite(density)) or density.min() < 0 or density.max() > 1:
        raise ValueError("Density values must be finite and lie between 0 and 1.")


def filtered_density(latent: types.Density2DArray) -> jax.Array:
    """Return the latent density after the Gaussian filter, scaled to [0, 1]."""
    symmetric = types.symmetrize_density(latent)
    array = (transforms.normalized_array_from_density(symmetric) + 1) / 2
    fwhm = (latent.minimum_width + latent.minimum_spacing) / 2
    size = int(np.ceil(fwhm * transforms.GAUSSIAN_FWHM_SIZE_MULTIPLE)) | 1
    offset = np.arange(size) - size // 2
    profile = np.exp(-4 * np.log(2) * offset**2 / fwhm**2)
    kernel = jnp.asarray(np.outer(profile, profile) / profile.sum() ** 2, array.dtype)
    pad = size // 2
    padded = jnp.pad(array, pad, mode="edge")
    return transforms.conv(
        padded[jnp.newaxis, jnp.newaxis], kernel[jnp.newaxis, jnp.newaxis], "VALID"
    )[0, 0]


def length_scale_constraints(params: filter_project.FilterProjectParams) -> jax.Array:
    """Return per-pixel violations; the sum of their squares is a mean penalty.

    These are the geometric constraints of Zhou et al. (2015), adapted to a Gaussian
    filter. They act on ridges of solid and troughs of void, where the filtered
    density is locally flat. Uniform grey violates them everywhere, so switch them on
    only after the topology has formed. They do not see the cut at the edge of the
    design region: always finish with `legalize`.
    """
    latent = params.latents.latent_density
    filtered = filtered_density(latent)
    fwhm = (latent.minimum_width + latent.minimum_spacing) / 2
    slope_x, slope_y = jnp.gradient(filtered)
    flat = jnp.exp(-RIDGE_SELECTIVITY * fwhm**2 * (slope_x**2 + slope_y**2))
    solid = jax.nn.sigmoid(2 * INDICATOR_BETA * (filtered - 0.5))
    too_thin = solid * flat * jnp.maximum(SOLID_THRESHOLD - filtered, 0.0)
    too_close = (1 - solid) * flat * jnp.maximum(filtered - VOID_THRESHOLD, 0.0)
    region = np.ones(filtered.shape, bool)
    if latent.fixed_void is not None:
        region = ~np.asarray(latent.fixed_void)
    violations = jnp.stack([too_thin, too_close]) * region
    return violations / np.sqrt(region.sum())


def constrained(
    parameterization: base.Density2DParameterization,
    constraints: Callable[..., jax.Array] = length_scale_constraints,
) -> base.Density2DParameterization:
    """Add the length-scale constraints to a filter-and-project parameterisation.

    Pass the result to `parameterized_lbfgsb` or `parameterized_wrapped_optax` with
    `penalty` above zero; that number multiplies the mean squared violation.
    """
    return dataclasses.replace(parameterization, constraints=constraints)
