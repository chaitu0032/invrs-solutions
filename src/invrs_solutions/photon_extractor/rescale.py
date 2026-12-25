"""Shrinks or grows a design slightly, to move its resonance to another wavelength.

    python -m invrs_solutions.photon_extractor.rescale DESIGN... --factors 0.97 --out DIR

Meep puts our designs' resonances about 16 nm beyond 637 nm. The layer thicknesses are
fixed, so scaling the pattern moves a resonance by somewhat less than the same factor.
Every copy is repaired to the 50 nm limits and checked.
"""

import argparse
import pathlib

import numpy as np
from scipy import ndimage

from invrs_solutions.photon_extractor import fabrication, problem


def rescaled(design: np.ndarray, factor: float) -> np.ndarray:
    """Return the soft density of a binary design scaled about its centre."""
    centre = (design.shape[0] - 1) / 2
    axis = (np.arange(design.shape[0]) - centre) / factor + centre
    rows, columns = np.meshgrid(axis, axis, indexing="ij")
    solid = design > 0.5
    inside = np.asarray(ndimage.distance_transform_edt(solid))
    outside = np.asarray(ndimage.distance_transform_edt(~solid))
    distance = np.where(solid, inside - 0.5, 0.5 - outside)
    moved = ndimage.map_coordinates(distance, [rows, columns], order=1, mode="nearest")
    return np.clip(0.5 + moved / 4, 0.0, 1.0)


def main() -> None:
    """Write every legal scaled copy as `NAME_xFACTOR.npz`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=pathlib.Path)
    parser.add_argument("--factors", nargs="+", type=float, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = problem.make_challenge(20).component.seed_density
    void = np.asarray(seed.fixed_void)
    limits = (seed.minimum_width, seed.minimum_spacing, seed.periodic)
    for path in args.designs:
        for factor in args.factors:
            density = rescaled(problem.load_array(path), factor)
            result = fabrication.legalize(density, void, *limits)
            name = f"{path.stem}_x{factor:g}"
            print(name, result.method, result.pixels_changed, result.length_scale)
            if result.binary is not None:
                np.savez_compressed(args.out / f"{name}.npz", binary=result.binary)


if __name__ == "__main__":
    main()
