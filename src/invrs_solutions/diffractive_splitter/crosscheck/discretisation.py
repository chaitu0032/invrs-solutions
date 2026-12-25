"""Grid, permittivity and numerical dispersion of the simulations, without Meep.

Lateral: pixel edges lie on integer planes of the Yee grid, so the pattern has
no staircasing error. Tangential fields on an edge see the mean of both sides.

Vertical: the air side of the grating lies on an integer plane. The silica side
generally does not match the grid, and is handled by subpixel averaging: arithmetic for
the tangential Ex and Ey, harmonic for the normal Ez.
"""

import dataclasses
import math

import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck.design import (
    INDEX_AIR,
    INDEX_SILICA,
    PIXEL_UM,
    WAVELENGTH_UM,
    Grating,
)

BASE_RESOLUTION = 25  # One grid cell per 40 nm pixel.
COURANT = 0.5


@dataclasses.dataclass(frozen=True)
class Numerics:
    """The grid spacing, and how frequency and index are represented on the grid.

    If `corrected`, the frequency and permittivities are shifted by O(h^2), so that
    waves along a grid axis have exactly their physical wavelength in both media. Both
    choices have the same continuum limit; this one has a smaller error at finite h.
    """

    resolution: int
    corrected: bool = True

    def __post_init__(self) -> None:
        """Checks that pixels coincide with grid cells."""
        if self.resolution <= 0 or self.resolution % BASE_RESOLUTION:
            raise ValueError(f"Resolution must be a multiple of {BASE_RESOLUTION}")

    @property
    def spacing(self) -> float:
        """Return the grid spacing `h` in microns."""
        return 1 / self.resolution

    @property
    def _half_phase(self) -> float:
        """Return `k0 h / 2`."""
        return math.pi * self.spacing / WAVELENGTH_UM

    @property
    def frequency(self) -> float:
        """Return the frequency, in units of c / micron, given to the solver."""
        if not self.corrected:
            return 1 / WAVELENGTH_UM
        half_angle = math.asin(COURANT * math.sin(self._half_phase))
        return half_angle / (math.pi * COURANT * self.spacing)

    @property
    def omega(self) -> float:
        """Return the discrete angular frequency `(2 / dt) sin(w dt / 2)`."""
        step = COURANT * self.spacing
        return 2 / step * math.sin(math.pi * self.frequency * step)

    def permittivity(self, index: np.ndarray | float) -> np.ndarray:
        """Return the permittivity which represents a refractive index."""
        index = np.asarray(index, dtype=float)
        if not self.corrected:
            return index**2
        return (np.sin(index * self._half_phase) / math.sin(self._half_phase)) ** 2


@dataclasses.dataclass(frozen=True)
class Layout:
    """Heights in microns, all of them on integer planes at every resolution."""

    cell: float
    pml: float
    source: float
    reflection: float
    grating: float
    transmission: float


def make_layout(thickness: float, pml_cells: int = 30, pad_cells: int = 12) -> Layout:
    """Return the layout: absorber, air, grating, silica, absorber.

    Args:
        thickness: Thickness of the grating in microns.
        pml_cells: Thickness of each absorber, in units of 40 nm.
        pad_cells: Distance from the grating to the absorber in air, and roughly also in
            silica, in units of 40 nm.
    """
    source = pml_cells + 2
    grating = pml_cells + pad_cells
    transmission = grating + math.ceil(thickness / PIXEL_UM) + pad_cells // 2
    total = transmission + pad_cells // 2 + pml_cells
    total += total % 2  # An even number keeps the integer planes at multiples of h.

    def height(cells: int) -> float:
        return (cells - total / 2) * PIXEL_UM

    return Layout(
        cell=total * PIXEL_UM,
        pml=pml_cells * PIXEL_UM,
        source=height(source),
        reflection=height((source + grating) // 2),
        grating=height(grating),
        transmission=height(transmission),
    )


@dataclasses.dataclass(frozen=True)
class Slab:
    """Permittivity between two heights above the air side of the grating.

    Element `(i, j)` applies at `x = i h / 2` and `y = j h / 2` from the corner of the
    unit cell. Ex lives at (odd, even), Ey at (even, odd) and Ez at (even, even) points,
    so one scalar array gives every field component its own averaged permittivity.
    """

    low: float
    high: float
    permittivity: np.ndarray


def _refine(values: np.ndarray) -> np.ndarray:
    """Sample cells along axis 0 at their edges (mean of both sides) and centres."""
    edges = (values + np.roll(values, 1, axis=0)) / 2
    return np.stack([edges, values], axis=1).reshape(-1, values.shape[1])


def half_grid_permittivity(grating: Grating, numerics: Numerics) -> np.ndarray:
    """Return the laterally averaged permittivity on points spaced by `h / 2`."""
    factor = numerics.resolution // BASE_RESOLUTION
    cells = numerics.permittivity(grating.index)
    cells = np.repeat(np.repeat(cells, factor, axis=0), factor, axis=1)
    return _refine(_refine(cells).T).T


def make_slabs(grating: Grating, numerics: Numerics) -> tuple[Slab, Slab, Slab]:
    """Return the grating as slabs bounded halfway between planes of field points."""
    h = numerics.spacing
    pattern = half_grid_permittivity(grating, numerics)
    air = float(numerics.permittivity(INDEX_AIR))
    silica = float(numerics.permittivity(INDEX_SILICA))
    num_full = math.floor(grating.thickness / h + 1e-9)
    if num_full < 2:
        raise ValueError("The grating must be at least two grid cells thick")
    fraction = max(grating.thickness / h - num_full, 0.0)

    # The last slab holds one half-integer plane (Ez), whose voxel is filled up to
    # `fraction`, and the one integer plane (Ex, Ey) whose voxel contains the interface.
    upper = fraction >= 0.5
    tangential = fraction - 0.5 if upper else fraction + 0.5
    top = tangential * pattern + (1 - tangential) * silica
    normal = 1 / (fraction / pattern + (1 - fraction) / silica)
    even = np.arange(pattern.shape[0]) % 2 == 0
    top = np.where(even[:, None] & even[None, :], normal, top)
    start = (num_full + (0.25 if upper else -0.25)) * h
    return (
        Slab(-h / 4, h / 4, (air + pattern) / 2),
        Slab(h / 4, start, pattern),
        Slab(start, start + h, top),
    )
