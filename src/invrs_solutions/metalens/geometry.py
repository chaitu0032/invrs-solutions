"""Binary-design checks: thresholding, fixed pixels, symmetry and length scale."""

from typing import Any

import imageruler
import numpy as onp
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from invrs_gym.challenges.metalens import component as metalens_component
from scipy import ndimage

GRID_SPACING_NM = 20


def binarize(density: onp.ndarray, threshold: float = 0.5) -> onp.ndarray:
    """Return the symmetric binary design with the challenge's fixed pixels applied."""
    seed = metalens_component.seed_density(metalens_challenge.METALENS_SPEC)
    symmetric = 0.5 * (density + density[::-1])
    solid = ((symmetric > threshold) | seed.fixed_solid) & ~seed.fixed_void
    return solid.astype(float)


def geometry_report(density: onp.ndarray) -> dict[str, Any]:
    """Return binarisation, symmetry, length scale and connectivity of a design."""
    solid = density > 0.5
    # Same call as the invrs-gym leaderboard (`invrs_leaderboard.utils`).
    width, spacing = imageruler.minimum_length_scale(solid, periodic=(False, False))
    labels, count = ndimage.label(solid)
    return {
        "is_binary": bool(onp.all((density == 0) | (density == 1))),
        "is_symmetric": bool(onp.array_equal(density, density[::-1])),
        "min_width_px": int(width),
        "min_spacing_px": int(spacing),
        "min_width_nm": int(width) * GRID_SPACING_NM,
        "min_spacing_nm": int(spacing) * GRID_SPACING_NM,
        "floating_solid_islands": int(count - 1),
    }
