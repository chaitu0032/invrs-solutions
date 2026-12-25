"""Feature sizes and islands of binary designs."""

import dataclasses

import imageruler
import numpy as np
from scipy import ndimage


@dataclasses.dataclass(frozen=True)
class Manufacturability:
    """Measured feature sizes in pixels, and the number of separate regions."""

    minimum_width: int
    minimum_spacing: int
    required_length: int
    solid_regions: int
    void_regions: int
    solid_islands: int
    """Solid regions that touch no fixed solid pixel; all of them, if there are none."""

    @property
    def legal(self) -> bool:
        """Return whether both feature sizes reach the limit of the challenge."""
        return min(self.minimum_width, self.minimum_spacing) >= self.required_length


def label_regions(mask: np.ndarray, periodic: tuple[bool, bool]) -> tuple[np.ndarray, int]:
    """Label the edge-connected regions of `mask`, across periodic borders as well."""
    labels, count = ndimage.label(mask)
    parent = np.arange(count + 1)

    def root(label: int) -> int:
        while parent[label] != label:
            label = parent[label]
        return label

    borders = [(labels[0], labels[-1])] if periodic[0] else []
    borders += [(labels[:, 0], labels[:, -1])] if periodic[1] else []
    for first, last in borders:
        for a, b in zip(first, last, strict=True):
            if a and b:
                low, high = sorted((root(a), root(b)))
                parent[high] = low
    roots = np.asarray([root(label) for label in range(count + 1)])
    values, merged = np.unique(roots[labels], return_inverse=True)
    del values  # Regions are numbered in the order of their roots, after background 0.
    merged = merged.reshape(mask.shape) + (0 if (labels == 0).any() else 1)
    return merged, int(merged.max())


def measure(
    solid: np.ndarray,
    required_length: int,
    periodic: tuple[bool, bool],
    fixed_solid: np.ndarray | None = None,
) -> Manufacturability:
    """Measure a binary design with `imageruler`, the checker of the leaderboard."""
    solid = np.asarray(solid, bool)
    width, spacing = imageruler.minimum_length_scale(solid, periodic=periodic)
    regions, num_solid = label_regions(solid, periodic)
    num_void = label_regions(~solid, periodic)[1]
    attached = 0
    if fixed_solid is not None:
        attached = len(set(np.unique(regions[np.asarray(fixed_solid, bool)])) - {0})
    return Manufacturability(
        minimum_width=int(width),
        minimum_spacing=int(spacing),
        required_length=required_length,
        solid_regions=num_solid,
        void_regions=num_void,
        solid_islands=num_solid - attached,
    )
