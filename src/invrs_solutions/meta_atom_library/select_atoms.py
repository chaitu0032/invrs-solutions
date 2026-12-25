"""Choose the best 8 meta-atoms of a simulated pool, without further simulation.

The relative efficiency into order +1 is 1 when the transmission of slot n is
A exp(+2 pi i n / 8) for a common amplitude A per wavelength and circular channel. For
each thickness and many random starts, the search alternates between estimating A and
assigning the best atom and rotation to every slot, then replaces one atom at a time
until the metric stops improving. Libraries are ranked by the metric of the challenge,
and saved without rotations, because the challenge chooses and applies them itself.
"""

import argparse
import concurrent.futures
import dataclasses
import json
import multiprocessing
import os
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from invrs_solutions.meta_atom_library import lock

Array = np.ndarray

SLOTS = 8
GRID = 80
# `jnp.fft.fft` has a negative exponent, so order +1 is the mean of x_n * PHASES[n].
PHASES = np.exp(-2j * np.pi * np.arange(SLOTS) / SLOTS).astype(np.complex64)
# Effect of a 90 degree rotation on the channels (rhcp 0, rhcp 1, lhcp 0, lhcp 1): the
# converted ones change sign, see `_rotate_response` in the challenge.
ROTATION = np.array([1, -1, -1, 1], dtype=np.float32)
# All rotations considered by the challenge, in its order; the last slot never rotates.
GYM_ROTATIONS = np.array(
    [[(i >> n) & 1 for n in range(SLOTS)] for i in range(2 ** (SLOTS - 1))], dtype=bool
)
SOFT_EXPONENT = 8
WEIGHT_LIMITS = (0.05, 20.0)
START_CHUNK = 256
START_JITTER = 0.3
TOLERANCE = 1e-6
MAX_SWEEPS = 50


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of the search at one thickness."""

    starts: int = 2048
    iterations: int = 20
    exchanges: int = 96
    seed: int = 0


@dataclasses.dataclass(frozen=True)
class Bank:
    """Candidates at one thickness: entry e is atom e % P, rotated if e >= P."""

    fields: Array  # (2P, wavelength, 4), complex
    reals: Array  # (2P, wavelength, 2 polarizations, 4), interleaved re and im
    powers: Array  # (2P, wavelength, 2 polarizations)


def as_real(array: Array) -> Array:
    """Return interleaved real and imaginary parts along the last axis."""
    return np.ascontiguousarray(array).view(array.real.dtype)


def polarization_power(array: Array) -> Array:
    """Return the power of each polarization, summed over its two channels."""
    power = array.real**2 + array.imag**2
    return power.reshape(*power.shape[:-1], 2, 2).sum(axis=-1)


def order_amplitude(fields: Array) -> Array:
    """Return the amplitude of order +1 for (..., slot, wavelength, 4) fields."""
    return np.einsum("n,...nwc->...wc", PHASES, fields) / SLOTS


def efficiencies(fields: Array) -> Array:
    """Return (..., wavelength, polarization) relative efficiencies into order +1."""
    total = polarization_power(fields).mean(axis=-3)  # Parseval: power of all orders.
    return polarization_power(order_amplitude(fields)) / total


def gym_metric(fields: Array) -> tuple[float, float, Array]:
    """Return the eval metric, mean efficiency and rotations found by the challenge.

    The challenge maximizes the mean efficiency over rotations, not the minimum.
    `fields` are the (slot, wavelength, 4) transmissions of atoms without rotation.
    """
    signs = np.where(GYM_ROTATIONS[:, :, None, None], ROTATION, np.float32(1))
    values = efficiencies(fields * signs)
    means = values.mean(axis=(1, 2))
    best = int(means.argmax())
    return float(values[best].min()), float(means[best]), GYM_ROTATIONS[best]


def make_bank(fields: Array) -> Bank:
    """Return the candidates given (atom, wavelength, 4) transmissions."""
    both = np.concatenate([fields, fields * ROTATION]).astype(np.complex64)
    reals = as_real(both).reshape(*both.shape[:2], 2, 4)
    return Bank(fields=both, reals=reals, powers=polarization_power(both))


def assign(bank: Bank, amplitudes: Array, weights: Array) -> Array:
    """Return the entries of least weighted |PHASES[n] * field - amplitude|^2."""
    scaled = (weights[..., None] * amplitudes)[:, None]
    targets = (scaled * PHASES.conj()[:, None, None]).astype(np.complex64)
    columns = as_real(targets).reshape(-1, bank.reals[0].size).T
    cross = bank.reals.reshape(len(bank.reals), -1) @ columns
    size = bank.powers.sum(axis=-1) @ weights.astype(np.float32).T
    cost = np.repeat(size, SLOTS, axis=1) - 2 * cross
    return cost.argmin(axis=0).reshape(-1, SLOTS)


def alternate(bank: Bank, starts: Array, iterations: int) -> tuple[Array, Array]:
    """Return the best entries and metric reached from each starting amplitude.

    Wavelengths with a low efficiency gain weight, to approach the best minimum.
    """
    amplitudes = starts
    emphasis = np.ones(starts.shape[:2])
    best = np.full(len(starts), -np.inf)
    entries = np.zeros((len(starts), SLOTS), dtype=np.int64)
    for _ in range(iterations):
        power = polarization_power(amplitudes).sum(axis=-1)
        trial = assign(bank, amplitudes, emphasis / np.maximum(power, 1e-6))
        fields = bank.fields[trial]
        values = efficiencies(fields)
        metric = values.min(axis=(1, 2))
        entries = np.where((metric > best)[:, None], trial, entries)
        best = np.maximum(metric, best)
        deficit = 1 - values.min(axis=2) + 1e-6
        ratio = np.sqrt(deficit / deficit.mean(axis=1, keepdims=True))
        emphasis = np.clip(emphasis * ratio, *WEIGHT_LIMITS)
        amplitudes = order_amplitude(fields)
    return entries, best


def score(values: Array, exponent: int | None) -> Array:
    """Return the minimum efficiency, or a smooth approximation of it."""
    if exponent is None:
        return values.min(axis=(-2, -1))
    deficit = np.maximum(1 - values, 0) ** exponent
    return 1 - deficit.mean(axis=(-2, -1)) ** (1 / exponent)


def swap_efficiencies(bank: Bank, entries: Array, slot: int) -> Array:
    """Return the efficiencies with each entry of the bank placed in `slot`."""
    others = np.delete(np.arange(SLOTS), slot)
    fields = bank.fields[entries[others]]
    rest = np.einsum("n,nwc->wc", PHASES[others], fields)
    rest_power = bank.powers[entries[others]].sum(axis=0)
    direction = as_real(rest * PHASES[slot].conj()).reshape(-1, 2, 4)
    cross = np.einsum("ewpr,wpr->ewp", bank.reals, direction)
    order = polarization_power(rest) + bank.powers + 2 * cross
    return order / (SLOTS * (rest_power + bank.powers))


def exchange(bank: Bank, entries: Array, exponent: int | None) -> Array:
    """Return entries that no replacement of a single slot can improve."""
    current = float(score(efficiencies(bank.fields[entries]), exponent))
    unchanged = 0
    for step in range(MAX_SWEEPS * SLOTS):
        slot = step % SLOTS
        scores = score(swap_efficiencies(bank, entries, slot), exponent)
        candidate = int(scores.argmax())
        if scores[candidate] > current + TOLERANCE:
            entries = np.where(np.arange(SLOTS) == slot, candidate, entries)
            current, unchanged = float(scores[candidate]), 0
        else:
            unchanged += 1
        if unchanged == SLOTS:
            break
    return entries


def library_key(atoms: Sequence[int]) -> tuple[int, ...]:
    """Return a key shared by libraries that differ by a cyclic shift of the slots."""
    items = tuple(int(a) for a in atoms)
    return min(items[i:] + items[:i] for i in range(len(items)))


def distinct(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return records in decreasing order of metric, keeping one per library."""
    ranked = sorted(records, key=lambda record: record["metric"])
    unique = {library_key(record["atoms"]): record for record in ranked}
    return sorted(unique.values(), key=lambda record: -record["metric"])


def starting_amplitudes(bank: Bank, settings: Settings) -> Array:
    """Return the fields of random atoms, perturbed once every atom has been used."""
    rng = np.random.default_rng(settings.seed)
    count = len(bank.fields) // 2
    repeats = -(-settings.starts // count)
    order = rng.permuted(np.tile(np.arange(count), (repeats, 1)), axis=1).ravel()
    order = order[: settings.starts]
    noise = rng.normal(size=(2, len(order), *bank.fields.shape[1:]))
    jitter = np.where(np.arange(len(order)) < count, 0, START_JITTER)[:, None, None]
    return bank.fields[order] * (1 + jitter * (noise[0] + 1j * noise[1]))


def search(fields: Array, settings: Settings) -> list[dict[str, Any]]:
    """Return ranked libraries for the (atom, wavelength, 4) fields at a thickness."""
    valid = np.flatnonzero(np.isfinite(fields).all(axis=(1, 2)))
    bank = make_bank(fields[valid])
    starts = starting_amplitudes(bank, settings)
    chunks = [
        alternate(bank, starts[i : i + START_CHUNK], settings.iterations)
        for i in range(0, len(starts), START_CHUNK)
    ]
    records = [
        {"entries": entries, "atoms": entries % len(valid), "metric": metric}
        for rows, metrics in chunks
        for entries, metric in zip(rows, metrics, strict=True)
    ]
    results: list[dict[str, Any]] = []
    for record in distinct(records)[: settings.exchanges]:
        smooth = exchange(bank, record["entries"], SOFT_EXPONENT)
        atoms = exchange(bank, smooth, None) % len(valid)
        metric, mean, rotated = gym_metric(bank.fields[atoms])
        result = {"atoms": valid[atoms].tolist(), "metric": metric, "mean": mean}
        results = [*results, {**result, "rotated": rotated.tolist()}]
    return distinct(results)


def load_pools(paths: Sequence[pathlib.Path]) -> dict[str, Array]:
    """Return the distinct atoms of pools that share a thickness grid.

    Repeated atoms would fill the ranking with copies of one library.
    """
    pools = [dict(np.load(path)) for path in paths]
    grid = pools[0]["thicknesses"]
    if not all(np.array_equal(pool["thicknesses"], grid) for pool in pools):
        raise ValueError("The pools were simulated at different thicknesses.")
    joined = ("packed", "sources", "transmissions")
    merged = {key: np.concatenate([pool[key] for pool in pools]) for key in joined}
    _, first = np.unique(merged["packed"], axis=0, return_index=True)
    kept = np.sort(first)
    print(f"{len(kept)} distinct atoms of {len(merged['packed'])}", flush=True)
    return {**{key: value[kept] for key, value in merged.items()}, "thicknesses": grid}


def passes_strictly(packed: Array) -> bool:
    """Return whether a packed atom passes the size check without edge tolerance."""
    from invrs_solutions.meta_atom_library import discrete

    atom = np.unpackbits(packed).reshape(GRID, GRID).astype(bool)
    return discrete.is_compliant(atom)


def keep_strict(
    pool: dict[str, Array], executor: concurrent.futures.Executor
) -> dict[str, Array]:
    """Return the pool without the atoms that rely on the tolerance of the checker."""
    kept = np.array(list(executor.map(passes_strictly, pool["packed"], chunksize=16)))
    print(f"{kept.sum()} of {len(kept)} atoms need no edge tolerance", flush=True)
    if kept.sum() < SLOTS:
        raise ValueError("Too few atoms pass the size check without edge tolerance.")
    names = ("packed", "sources", "transmissions")
    return {**pool, **{name: pool[name][kept] for name in names}}


def save_libraries(
    records: Sequence[dict[str, Any]], pool: dict[str, Array], output: pathlib.Path
) -> None:
    """Save libraries as params of the challenge, and their ranking as json."""
    import jax.numpy as jnp

    from invrs_solutions.meta_atom_library import problem

    component = problem.build_challenge().component
    bounds = component.spec.thickness_metasurface
    ranking: list[dict[str, Any]] = []
    for rank, record in enumerate(records):
        bits = np.unpackbits(pool["packed"][record["atoms"]], axis=1)
        array = jnp.asarray(bits.reshape(SLOTS, GRID, GRID), jnp.float32)
        height = jnp.asarray(record["thickness_um"], jnp.float32)
        density = dataclasses.replace(component.seed_density, array=array)
        thickness = dataclasses.replace(bounds, array=height)
        name = f"library_{rank:03d}.json"
        params = {"density": density, "thickness": thickness}
        problem.save_params(params, output / name)
        sources = pool["sources"][record["atoms"]].tolist()
        ranking = [*ranking, {"file": name, **record, "sources": sources}]
    (output / "ranking.json").write_text(json.dumps(ranking, indent=1) + "\n")


def run(args: argparse.Namespace) -> None:
    """Search every thickness in parallel, then save the best distinct libraries."""
    pool = load_pools(args.pools)
    names = [field.name for field in dataclasses.fields(Settings)]
    settings = Settings(**{name: getattr(args, name) for name in names})
    context = multiprocessing.get_context("spawn")
    records: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(args.workers, context) as executor:
        pool = keep_strict(pool, executor) if args.strict else pool
        slices = np.moveaxis(pool["transmissions"], 1, 0)
        jobs = [executor.submit(search, fields, settings) for fields in slices]
        for thickness, job in zip(pool["thicknesses"].tolist(), jobs, strict=True):
            found = [{**r, "thickness_um": thickness} for r in job.result()]
            print(f"{thickness:.4f} um: {found[0]['metric']:.4f}", flush=True)
            records = [*records, *found]
    save_libraries(distinct(records)[: args.top], pool, args.output_dir)


def main() -> None:
    """Select libraries from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pools", type=pathlib.Path, nargs="+")
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 16))
    parser.add_argument(
        "--strict", action="store_true", help="drop atoms that need edge tolerance"
    )
    for field in dataclasses.fields(Settings):
        parser.add_argument(f"--{field.name}", type=int, default=field.default)
    args = parser.parse_args()
    with lock.simulation_lock():
        run(args)


if __name__ == "__main__":
    main()
