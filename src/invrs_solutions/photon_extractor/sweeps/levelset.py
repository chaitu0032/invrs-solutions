"""Levelset sweeps: ring-shaped starts, and a density search with levelset finish.

A levelset moves feature edges but rarely creates or removes features, so the start
fixes the topology. Two sources of topology are used: concentric GaP rings, which
suit a dipole on the symmetry axis, and a density-based search.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from collections.abc import Mapping, Sequence
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
import numpy as np
from totypes import types

from invrs_solutions.photon_extractor import guard, problem
from invrs_solutions.photon_extractor.optimize import run_stages, save_run
from invrs_solutions.photon_extractor.stages import Stage, density_stage

PENALTIES: tuple[float, ...] = (0.01, 0.1, 1.0)
HYBRID_BETAS: tuple[float, ...] = (2.0, 8.0)
HYBRID_PENALTY = 0.1
RING_PREFIX = "levelset"
# `levelset_lbfgsb` was seen to need about 14 GB for itself on this project's Mac.
MACHINE_MEMORY_GB = 24.0


@dataclasses.dataclass(frozen=True)
class Rings:
    """A central disk and concentric rings; lengths are in micrometres."""

    disk_radius: float
    period: float
    solid_fraction: float = 0.5


RING_CANDIDATES: tuple[Rings, ...] = tuple(
    Rings(radius, period)
    for radius in (0.10, 0.15, 0.20)
    for period in (0.22, 0.27, 0.32)
)


def configurations(steps: int = 60) -> dict[str, tuple[Stage, ...]]:
    """Return named stage sequences, each with `steps` steps in total."""
    pure = {
        f"{RING_PREFIX}_p{penalty:g}": (
            Stage(
                f"levelset p={penalty:g}",
                invrs_opt.levelset_lbfgsb(penalty=penalty),
                steps,
            ),
        )
        for penalty in PENALTIES
    }
    search_steps = max(1, steps // 3)
    search = tuple(
        density_stage(f"density b={beta:g}", beta, search_steps)
        for beta in HYBRID_BETAS
    )
    finish = Stage(
        f"levelset p={HYBRID_PENALTY:g}",
        invrs_opt.levelset_lbfgsb(penalty=HYBRID_PENALTY),
        max(1, steps - search_steps * len(search)),
    )
    return {**pure, "hybrid_density_levelset": (*search, finish)}


def ring_design(challenge: Any, rings: Rings) -> types.Density2DArray:
    """Return a binary ring design clipped to the challenge's design region."""
    seed = challenge.component.seed_density
    count = seed.array.shape[0]
    pitch = challenge.component.spec.pitch
    axis = (np.arange(count) + 0.5) * pitch / count - pitch / 2
    radius = np.hypot(axis[:, None], axis[None, :])
    phase = np.mod(radius - rings.disk_radius, rings.period) / rings.period
    solid = (radius < rings.disk_radius) | (phase >= 1 - rings.solid_fraction)
    solid = solid & ~np.asarray(seed.fixed_void)
    return dataclasses.replace(seed, array=jnp.asarray(solid, jnp.float32))


def scan_rings(
    challenge: Any, candidates: Sequence[Rings] = RING_CANDIDATES
) -> tuple[dict[str, float], ...]:
    """Score ring designs, best first."""

    @jax.jit
    def metric(params: types.Density2DArray) -> jax.Array:
        return challenge.eval_metric(challenge.component.response(params)[0])

    rows = []
    for rings in candidates:
        value = float(metric(ring_design(challenge, rings)))
        rows.append({**dataclasses.asdict(rings), "eval_metric": value})
        print(json.dumps(rows[-1]), flush=True)
    return tuple(sorted(rows, key=lambda row: -row["eval_metric"]))


def starting_design(
    name: str, challenge: Any, seed: int
) -> tuple[types.Density2DArray, Mapping[str, Any]]:
    """Return the start for config `name` and a description of it.

    Levelset-only configs take the ring design ranked `seed` in the scan; the hybrid
    takes the challenge's own noisy start, with `seed` as the random key.
    """
    if not name.startswith(RING_PREFIX):
        params = challenge.component.init(jax.random.PRNGKey(seed))
        return params, {"start": "challenge init"}
    ranked = scan_rings(challenge)
    chosen = ranked[seed % len(ranked)]
    rings = Rings(**{f.name: chosen[f.name] for f in dataclasses.fields(Rings)})
    return ring_design(challenge, rings), {"start": "rings", "ring_scan": ranked}


def rescore(
    params: types.Density2DArray, terms: Sequence[int], grid_um: float
) -> tuple[dict[str, Any], ...]:
    """Score the binarised design at each term count, stopping at the memory limit."""
    rows: tuple[dict[str, Any], ...] = ()
    binary = problem.binarize(params)
    for count in sorted(terms):
        if guard.memory_exceeded():
            print(f"memory limit reached; skipping {count} terms", flush=True)
            break
        jax.clear_caches()
        start = time.time()
        row = problem.evaluate(binary, problem.make_challenge(count, grid_um))
        extra = {
            "seconds": round(time.time() - start, 1),
            "peak_rss_gb": round(guard.peak_rss_gb(), 2),
        }
        rows = (*rows, {**row, **extra})
        print("rescore", row["num_terms"], row["eval_metric"], extra, flush=True)
    return rows


def main() -> None:
    """Run one configuration and write its results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=sorted(configurations()), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--terms", type=int, default=1200)
    parser.add_argument("--grid", type=float, default=problem.DEFAULT_GRID_UM)
    parser.add_argument("--budget", type=float, default=float("inf"), help="seconds")
    parser.add_argument("--rescore-terms", type=int, nargs="*", default=[])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    guard.require_memory(MACHINE_MEMORY_GB, "levelset_lbfgsb")
    with guard.simulation_slot():
        challenge = problem.make_challenge(args.terms, args.grid)
        params, start_info = starting_design(args.config, challenge, args.seed)
        result = run_stages(
            challenge,
            params,
            configurations(args.steps)[args.config],
            time_budget_s=args.budget,
            log=lambda line: print(line, flush=True),
        )
        settings = {**vars(args), "out": str(args.out), **start_info}
        record = save_run(result, challenge, settings, args.out)
        for kind in ("continuous", "binary"):
            print(kind, record[kind]["num_terms"], record[kind]["eval_metric"])
        print(result.stop_reason, record["seconds"], "s", flush=True)
        if args.rescore_terms:
            rows = rescore(result.params, args.rescore_terms, args.grid)
            (args.out / "rescore.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
