"""Scores finished designs on the unmodified challenge, for record claims.

    JAX_ENABLE_X64=1 python -m invrs_solutions.photon_extractor.record DESIGN... \
        --reference PUBLISHED_RECORD.json --out record.json

The leaderboard scores this challenge at its default settings in 64-bit, so only a
64-bit score can set `beats_record`.
"""

import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import sys
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym import challenges
from totypes import types

from invrs_solutions.photon_extractor import fabrication, guard, problem

RECORD = 13.93144957387209
# Rounding differs between machines; a rescored copy of the record must not "win".
MARGIN = 1e-3
PACKAGES = ("jax", "jaxlib", "fmmax", "invrs_gym", "totypes", "imageruler", "numpy")


def problems_with(array: np.ndarray, seed: types.Density2DArray) -> tuple[str, ...]:
    """List every reason why an array is not a valid design for the challenge."""
    if array.shape != seed.array.shape:
        return (f"shape {array.shape}, expected {seed.array.shape}",)
    solid = array > 0.5
    void_violation = seed.fixed_void is not None and np.any(solid & seed.fixed_void)
    solid_violation = seed.fixed_solid is not None and np.any(~solid & seed.fixed_solid)
    checks = {
        "not binary": not np.all((array == 0) | (array == 1)),
        "not symmetric": not fabrication.is_symmetric(array),
        "fixed pixels changed": void_violation or solid_violation,
    }
    return tuple(reason for reason, failed in checks.items() if failed)


def design_hash(array: np.ndarray) -> str:
    """Hash a binary design as row-major bytes, one per pixel, each 0 or 1."""
    return hashlib.sha256((array > 0.5).astype(np.uint8).tobytes(order="C")).hexdigest()


def score(path: pathlib.Path, challenge: Any) -> dict[str, Any]:
    """Check a design file, then score it if it is valid."""
    seed = challenge.component.seed_density
    array = problem.load_array(path)
    reasons = problems_with(array, seed)
    identity = {"path": path.name, "sha256": design_hash(array)}
    if reasons:
        return {**identity, "refused": list(reasons)}
    dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    params = types.Density2DArray(
        array=jnp.asarray(array, dtype),
        lower_bound=seed.lower_bound,
        upper_bound=seed.upper_bound,
        fixed_solid=seed.fixed_solid,
        fixed_void=seed.fixed_void,
        minimum_width=seed.minimum_width,
        minimum_spacing=seed.minimum_spacing,
        periodic=seed.periodic,
        symmetries=seed.symmetries,
    )
    scale = fabrication.measure(array > 0.5, seed.periodic)
    legal = scale.width >= seed.minimum_width and scale.spacing >= seed.minimum_spacing
    return {
        **identity,
        **problem.evaluate(params, challenge),
        "minimum_width_px": scale.width,
        "minimum_spacing_px": scale.spacing,
        "legal": bool(legal),
    }


def beats_record(
    row: Mapping[str, Any], reference: Mapping[str, Any] | None, x64: bool
) -> bool:
    """Return whether a row is a legal 64-bit score above the record.

    If the record design was rescored on this machine, that score must be beaten too.
    """
    if not x64 or not row.get("legal", False):
        return False
    target = max(RECORD, reference["eval_metric"] if reference else RECORD)
    return bool(row["eval_metric"] > target + MARGIN)


def main() -> int:
    """Score every design, saving after each; fail if any was refused."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=pathlib.Path)
    parser.add_argument(
        "--reference", type=pathlib.Path, help="published record design, to rescore"
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    x64 = bool(jax.config.read("jax_enable_x64"))
    report: dict[str, Any] = {
        "record": RECORD,
        "margin": MARGIN,
        "precision": "float64" if x64 else "float32",
        "device": jax.devices()[0].device_kind,
        "versions": {name: importlib.metadata.version(name) for name in PACKAGES},
        "reference": None,
        "designs": [],
    }
    with guard.simulation_slot():
        challenge = challenges.photon_extractor()
        if args.reference is not None:
            report = {**report, "reference": score(args.reference, challenge)}
            if "refused" in report["reference"]:
                raise ValueError(f"Reference refused: {report['reference']}")
        for path in args.designs:
            row = score(path, challenge)
            claim = beats_record(row, report["reference"], x64)
            row = {**row, "beats_record": claim}
            report = {**report, "designs": [*report["designs"], row]}
            args.out.write_text(json.dumps(report, indent=1))
            print(
                row["path"],
                row.get("refused") or round(row["eval_metric"], 6),
                (row.get("minimum_width_px"), row.get("minimum_spacing_px")),
                "BEATS RECORD" if claim else "does not beat the record",
                flush=True,
            )
    return 1 if any("refused" in row for row in report["designs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
