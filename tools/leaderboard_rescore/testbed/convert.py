"""Writes our designs in the file formats of NanoComp/photonics-opt-testbed.

    python convert.py --repo <our repository> --testbed <clone>
"""

import argparse
import io
import pathlib
import subprocess

import numpy as np

COMMIT = "HEAD"  # Holds our designs.
CONVERTER = (COMMIT, "results/ceviche/ceviche_mode_converter/rough/params_binary.npz")
METALENS = (COMMIT, "results/metalens/design.csv")
LENS_PX, PADDING_PX = (500, 50), 25  # 10 x 1 um at 20 nm, with the padding of the Mo* files.

FOCUS_TEST = ("MoursInvrs", "Rasmus70nm")  # Also written with 5 nm pixels, for the diagnostic.


def repeat_pixels(array: np.ndarray, factor: int) -> np.ndarray:
    """Divide each pixel into factor x factor equal ones; the shape stays exactly the same."""
    return array.repeat(factor, axis=0).repeat(factor, axis=1)


def lens_to_testbed(array: np.ndarray) -> np.ndarray:
    """Convert a gym metalens (800 x 50, substrate last) to the testbed's 550 x 100 layout.

    The testbed puts the substrate first and pads the lens with 25 px on each side. The gym's
    array holds only void beside the lens, above its last row, which is all substrate.
    """
    if array.shape != (800, 50) or not array[:, -1].all():
        raise ValueError("not a gym metalens with the substrate in its last column")
    margin = (array.shape[0] - LENS_PX[0]) // 2
    if array[:margin, :-1].any() or array[-margin:, :-1].any():
        raise ValueError("the design extends beyond the 10 um lens")
    lens = array[margin - PADDING_PX:PADDING_PX - margin, ::-1]
    solid = np.ones((lens.shape[0], PADDING_PX), int)
    return np.hstack([solid, lens.astype(int), 0 * solid])


def without_padding(array: np.ndarray, pixels_per_um: int) -> np.ndarray:
    """Return the 10 x 1 um in the middle, the region that metalens_check.py simulates."""
    size = (10 * pixels_per_um, pixels_per_um)
    start = [(have - want) // 2 for have, want in zip(array.shape, size, strict=True)]
    return array[start[0]:start[0] + size[0], start[1]:start[1] + size[1]]


def read(repository: pathlib.Path, source: tuple[str, str]) -> np.ndarray:
    """Load one of our designs from a commit."""
    command = ["git", "-C", str(repository), "show", ":".join(source)]
    content = io.BytesIO(subprocess.run(command, check=True, capture_output=True).stdout)
    if source[1].endswith(".npz"):
        with np.load(content) as data:
            return np.asarray(data[data.files[0]], int)
    return np.genfromtxt(content, delimiter=",").astype(int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--testbed", type=pathlib.Path, required=True)
    args = parser.parse_args()

    def save(path: str, array: np.ndarray, delimiter: str = ",") -> None:
        target = args.testbed / path
        target.parent.mkdir(exist_ok=True)
        np.savetxt(target, array, fmt="%d", delimiter=delimiter)
        print(path, array.shape)

    save("waveguide_mode_converter/designs/ours_mode_converter.csv", read(args.repo, CONVERTER))
    # The length-scale script takes files that start with M as 20 nm per pixel.
    save("RGB_metalens/Ex/MoursInvrs.csv", lens_to_testbed(read(args.repo, METALENS)))
    # metalens_check.py reads files separated by blanks.
    for path in sorted((args.testbed / "RGB_metalens/Ex").glob("*.csv")):
        array = np.genfromtxt(path, delimiter=",").astype(int)
        per_um = 50 if path.name.startswith("M") else 100
        lens = without_padding(array, per_um)
        save(f"RGB_metalens/lens/{path.stem}.txt", lens, " ")
        if path.stem in FOCUS_TEST:
            save(f"RGB_metalens/lens/{path.stem}_5nm.txt", repeat_pixels(lens, 200 // per_um), " ")


if __name__ == "__main__":
    main()
