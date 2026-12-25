"""Generate many compliant meta-atoms and simulate each one on its own.

Every atom is binary, mirror symmetric, clear of the void frame and at least 12 px wide
and spaced according to imageruler. Finished shards are kept in `<output>.parts`, so
repeating a command resumes it. JAX is imported only where needed, because the worker
processes import this module and must not claim GPU memory.
"""

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import multiprocessing
import os
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from invrs_solutions.meta_atom_library import lock

GRID = 80
FRAME = 6
HALF_WIDTH = GRID // 2 - FRAME
MINIMUM_LENGTH = 12
BRUSH = 13  # An odd brush is centered; its shapes also satisfy the 12 px check.
CLEANUP_ROUNDS = 8
FIELD_FRACTION = 0.55
HOLE_PROBABILITY = 0.3
MAX_ATTEMPTS_PER_ATOM = 20
# Options that can change between runs without invalidating finished shards.
RESUMABLE_OPTIONS = ("output", "batch_size", "max_seconds", "workers")
SHARD_ATOMS = 32
# Rough allowance of 40 matrices of size (2 * terms)^2 per atom and thickness, doubled.
BYTES_PER_SQUARED_TERM = 2560
BATCH_BYTES = 10e9

Array = np.ndarray
SimulateFn = Callable[[Array], Array]
AXIS = np.arange(GRID) - (GRID - 1) / 2
FIRST, SECOND = np.meshgrid(AXIS, AXIS, indexing="ij")
INTERIOR = np.maximum(np.abs(FIRST), np.abs(SECOND)) < HALF_WIDTH


def random_field(rng: np.random.Generator) -> Array:
    """Return a thresholded smooth random field with one or more mirror axes."""
    frequency = np.fft.fftfreq(GRID)
    squared = frequency[:, None] ** 2 + frequency[None, :] ** 2
    transfer = np.exp(-2 * (np.pi * rng.uniform(4, 14)) ** 2 * squared)
    noise = np.fft.fft2(rng.normal(size=(GRID, GRID)))
    field = np.fft.ifft2(noise * transfer).real
    field = field + field[::-1]
    symmetry = rng.random()
    if symmetry < 0.5:
        field = field + field[:, ::-1]
    if symmetry < 0.2:
        field = field + field.T
    return field > np.quantile(field[INTERIOR], 1 - rng.uniform(0.1, 0.95))


def rounded_box(rng: np.random.Generator) -> Array:
    """Return a centered rectangle with rounded corners."""
    a, b = rng.uniform(BRUSH / 2, HALF_WIDTH, size=2)
    radius = rng.uniform(BRUSH / 2, min(a, b))
    outside = (np.abs(FIRST) - a + radius, np.abs(SECOND) - b + radius)
    return np.hypot(*(np.maximum(x, 0) for x in outside)) <= radius


def ellipse(rng: np.random.Generator, equal: bool = False) -> Array:
    """Return a centered ellipse, or a disc if `equal`."""
    a, b = rng.uniform(BRUSH / 2, HALF_WIDTH, size=2)
    return (FIRST / a) ** 2 + (SECOND / (a if equal else b)) ** 2 <= 1


def lobed(rng: np.random.Generator) -> Array:
    """Return a star-like shape whose radius is a cosine series of the angle."""
    angle = np.arctan2(FIRST, SECOND)
    amplitudes = rng.normal(scale=0.25, size=5)
    ripple = sum(a * np.cos((k + 1) * angle) for k, a in enumerate(amplitudes))
    return np.hypot(FIRST, SECOND) <= rng.uniform(12, HALF_WIDTH) * (1 + ripple)


FAMILIES: dict[str, Callable[[np.random.Generator], Array]] = {
    "disc": lambda rng: ellipse(rng, equal=True),
    "ellipse": ellipse,
    "rectangle": rounded_box,
    "cross": lambda rng: rounded_box(rng) | rounded_box(rng),
    "lobed": lobed,
}


def clean(atom: Array) -> Array:
    """Return `atom` after alternate openings and closings with a round brush."""
    import cv2

    offsets = (np.arange(BRUSH) - BRUSH // 2) ** 2
    brush = (offsets[:, None] + offsets < (BRUSH / 2) ** 2).astype(np.uint8)
    image = np.pad(atom, BRUSH + 1).astype(np.uint8)
    for _ in range(CLEANUP_ROUNDS):
        image = cv2.morphologyEx(image, cv2.MORPH_OPEN, brush)
        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, brush)
    margin = slice(BRUSH + 1, -(BRUSH + 1))
    return image[margin, margin] > 0


def is_compliant(atom: Array) -> bool:
    """Return whether `atom` satisfies the frame, symmetry and 12 px requirements."""
    import imageruler

    framed = atom.any() and not (atom & ~INTERIOR).any()
    if not framed or not np.array_equal(atom, atom[::-1]):
        return False
    contiguous = np.ascontiguousarray(atom)  # As required by OpenCV.
    scales = imageruler.minimum_length_scale(contiguous, periodic=(False, False))
    return min(scales) >= MINIMUM_LENGTH


def make_atom(seed: tuple[int, int]) -> tuple[bytes, str] | None:
    """Return a packed random atom and its family, or `None` if not compliant."""
    rng = np.random.default_rng(seed)
    atom, family = random_field(rng), "field"
    if rng.random() > FIELD_FRACTION:
        family = str(rng.choice(list(FAMILIES)))
        atom = FAMILIES[family](rng)
        if rng.random() < HOLE_PROBABILITY:
            atom, family = atom & ~ellipse(rng), f"{family}-hole"
    atom = clean(atom & INTERIOR)
    return (np.packbits(atom).tobytes(), family) if is_compliant(atom) else None


def random_atoms(num: int, seed: int, workers: int) -> dict[bytes, str]:
    """Return `num` distinct compliant atoms, mapped to their families."""
    found: dict[bytes, str] = {}
    context = multiprocessing.get_context("spawn")  # Safe if JAX has been imported.
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as pool:
        for start in range(0, num * MAX_ATTEMPTS_PER_ATOM, num):
            seeds = [(seed, i) for i in range(start, start + num)]
            made = pool.map(make_atom, seeds, chunksize=16)
            found = {**found, **dict(atom for atom in made if atom)}
            print(f"{len(found)} atoms from {start + num} attempts", flush=True)
            if len(found) >= num:
                return dict(list(found.items())[:num])
    raise RuntimeError(f"Only {len(found)} of {num} atoms are compliant.")


def design_atoms(paths: Sequence[pathlib.Path]) -> dict[bytes, str]:
    """Return distinct compliant atoms, rotated to a common mirror axis."""
    from invrs_solutions.meta_atom_library import problem

    found: dict[bytes, str] = {}
    for path in paths:
        array = np.asarray(problem.load_params(path)["density"].array) > 0.5
        for i, atom in enumerate(array):
            upright = atom if np.array_equal(atom, atom[::-1]) else np.rot90(atom)
            key = np.packbits(upright).tobytes()
            if key not in found and is_compliant(upright):
                found = {**found, key: f"{path.name}#{i}"}
    print(f"{len(found)} compliant atoms from {len(paths)} designs", flush=True)
    return found


def prepare(args: argparse.Namespace, parts: pathlib.Path) -> tuple[Array, Array]:
    """Return packed atoms and their sources, reusing those of a previous run."""
    digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.designs]
    values = {k: v for k, v in vars(args).items() if k not in RESUMABLE_OPTIONS}
    config = json.dumps({**values, "designs": digests})
    path = parts / "atoms.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["config"]) != config:
                raise ValueError(f"{path} has other settings: use a new output.")
            return saved["packed"], saved["sources"]
    index, count = args.shard
    atoms = dict(list(design_atoms(args.designs).items())[index::count])
    if args.num_random:
        # Designs stay first, because a time limit cuts the end of the pool.
        atoms = {**atoms, **random_atoms(args.num_random, args.seed, args.workers)}
    if not atoms:
        raise ValueError("The pool is empty: no compliant atoms were given or made.")
    packed = np.stack([np.frombuffer(key, dtype=np.uint8) for key in atoms])
    sources = np.array(list(atoms.values()))
    save_arrays(path, packed=packed, sources=sources, config=np.array(config))
    return packed, sources


def save_arrays(path: pathlib.Path, **arrays: Array) -> None:
    """Write a compressed npz that is either complete or absent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(partial, path)


def build_simulator(num_terms: int, thicknesses: Array) -> SimulateFn:
    """Return a function giving (atom, thickness, wavelength, 4) transmissions.

    The channels are (rhcp 0, rhcp 1, lhcp 0, lhcp 1), indexed as in the response.
    """
    import jax
    import jax.numpy as jnp

    from invrs_solutions.meta_atom_library import evaluate, problem

    challenge = problem.build_challenge(num_terms, evaluate.EVAL_WAVELENGTHS)
    component = challenge.component
    bounds = component.spec.thickness_metasurface

    @jax.jit
    def simulate(atoms: jax.Array, wavelength: jax.Array, grid: jax.Array) -> Any:
        density = dataclasses.replace(component.seed_density, array=atoms)

        def at_thickness(value: jax.Array) -> jax.Array:
            thickness = dataclasses.replace(bounds, array=value)
            params = {"density": density, "thickness": thickness}
            response, _ = component.response(params, wavelength=wavelength)
            channels = (response.transmission_rhcp, response.transmission_lhcp)
            return jnp.concatenate(channels, axis=-1)[:, 0]

        # Only thickness is mapped, so each eigenproblem is solved once and reused.
        return jnp.swapaxes(jax.vmap(at_thickness)(grid), 0, 1)

    grid = jnp.asarray(thicknesses, jnp.float32)
    waves = [jnp.asarray([w], jnp.float32) for w in evaluate.EVAL_WAVELENGTHS]

    def simulate_all(atoms: Array) -> Array:
        batch = jnp.asarray(atoms, jnp.float32)
        return np.stack([np.asarray(simulate(batch, w, grid)) for w in waves], axis=2)

    return simulate_all


def simulate_shard(simulate: SimulateFn, atoms: Array, batch: int) -> tuple[Array, int]:
    """Return the transmissions of `atoms` and the batch size that fits in memory."""
    count = -(-len(atoms) // batch) * batch
    padded = atoms[np.minimum(np.arange(count), len(atoms) - 1)]  # Avoids recompiling.
    try:
        results = [simulate(part) for part in np.split(padded, count // batch)]
    except RuntimeError as error:
        if "RESOURCE_EXHAUSTED" not in str(error) or batch == 1:
            raise
        return simulate_shard(simulate, atoms, batch // 2)
    return np.concatenate(results)[: len(atoms)], batch


def run(args: argparse.Namespace) -> None:
    """Simulate unfinished shards within the time limit, then write the pool."""
    start = time.monotonic()
    parts = args.output.with_name(args.output.name + ".parts")
    packed, sources = prepare(args, parts)
    grid = np.linspace(args.thickness_min, args.thickness_max, args.num_thicknesses)
    size = BYTES_PER_SQUARED_TERM * args.num_terms**2 * len(grid)
    batch = args.batch_size or int(np.clip(BATCH_BYTES // size, 1, SHARD_ATOMS))
    simulate = build_simulator(args.num_terms, grid)
    finished: list[Array] = []  # Shards run in order, so these are the first atoms.
    for first in range(0, len(packed), SHARD_ATOMS):
        path = parts / f"{first:06d}.npz"
        if not path.exists():
            if time.monotonic() - start > args.max_seconds:
                print("Time limit reached: the pool is truncated.", flush=True)
                break
            bits = np.unpackbits(packed[first : first + SHARD_ATOMS], axis=1)
            shard = bits.reshape(-1, GRID, GRID)
            result, batch = simulate_shard(simulate, shard, batch)
            save_arrays(path, transmissions=result.astype(np.complex64))
            print(first, f"batch {batch} {time.monotonic() - start:.0f}s", flush=True)
        with np.load(path) as saved:
            finished = [*finished, saved["transmissions"]]
    if not finished:
        raise RuntimeError("No shard was finished within the time limit.")
    fields = np.concatenate(finished)
    atoms = {"packed": packed[: len(fields)], "sources": sources[: len(fields)]}
    save_arrays(args.output, **atoms, transmissions=fields, thicknesses=grid)


def main() -> None:
    """Generate and simulate a pool from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--designs", type=pathlib.Path, nargs="*", default=[])
    parser.add_argument(
        "--shard",
        type=int,
        nargs=2,
        default=[0, 1],
        metavar=("INDEX", "COUNT"),
        help="simulate only this share of the distinct atoms of the designs",
    )
    parser.add_argument("--batch-size", type=int, default=0, help="0: from memory")
    counts = {"num-random": 4000, "seed": 0, "num-terms": 100, "num-thicknesses": 11}
    for name, default in {**counts, "workers": min(os.cpu_count() or 1, 16)}.items():
        parser.add_argument(f"--{name}", type=int, default=default)
    limits = {"thickness-min": 0.5, "thickness-max": 0.7, "max-seconds": float("inf")}
    for name, limit in limits.items():
        parser.add_argument(f"--{name}", type=float, default=limit)
    args = parser.parse_args()
    if not 0.5 <= args.thickness_min <= args.thickness_max <= 0.7:
        parser.error("Thicknesses must lie between 0.5 and 0.7 um.")
    if not 0 <= args.shard[0] < args.shard[1]:
        parser.error("--shard needs 0 <= INDEX < COUNT.")
    with lock.simulation_lock():
        run(args)


if __name__ == "__main__":
    main()
