"""Tests `fabrication` on a remote machine; exits nonzero if it cannot be trusted.

    python -m invrs_solutions.photon_extractor.fabrication_check --out check.json \
        --published published/*.json
"""

import argparse
import dataclasses
import json
import pathlib
import sys
import time
from typing import Any

import imageruler
import jax
import jax.numpy as jnp
import numpy as np
from imageruler import imageruler as morphology
from invrs_gym import challenges
from invrs_opt.parameterization import filter_project

from invrs_solutions.photon_extractor import fabrication, problem

LIMIT = fabrication.DEFAULT_PIXELS
# Width and spacing in pixels, from the leaderboard at commit ed27c5c.
PUBLISHED = {"8569349c": (16, 17), "94f96099": (10, 10)}
LEGAL_SHAPES = ("disk", "wide_rings")


def synthetic_shapes(size: int, fixed_void: np.ndarray) -> dict[str, np.ndarray]:
    """Return symmetric boolean shapes, each showing one fabrication problem.

    Features stay small because imageruler is very slow on large ones.
    """
    axis = np.abs(np.arange(size) + 0.5 - size / 2)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    r, square = np.hypot(x, y), np.maximum(x, y)
    half = int((~fixed_void).any(axis=0).sum()) / 2
    shapes = {
        "disk": r < 25,
        "wide_rings": (r < 25) | ((r > 45) & (r < 65)),
        "thin_wall": (r < 25) | ((r > 45) & (r < 49)),
        "small_gap": (r < 25) | ((r > 29) & (r < 50)),
        "pinhole": (r < 25) & (r > 2.5),
        "sharp_tip": np.sqrt(x) + np.sqrt(y) < np.sqrt(110),
        "touching_corners": (square < 25) | ((np.minimum(x, y) > 25) & (square < 50)),
        "gap_to_region_edge": (square < 25) | ((square > half - 4) & (square < half)),
        "tiny_specks": (r < 25) | ((np.abs(x - 90) < 3) & (np.abs(y - 90) < 3)),
    }
    return {name: shape & ~fixed_void for name, shape in shapes.items()}


def random_field(size: int, fwhm: float, seed: int) -> np.ndarray:
    """Return a symmetric random density in [0, 1] with features near `fwhm` pixels."""
    noise = np.random.default_rng(seed).normal(size=(size, size))
    noise = np.mean(np.stack(fabrication.images(noise)), axis=0)
    frequency = np.fft.fftfreq(size)
    squared = frequency[:, None] ** 2 + frequency[None, :] ** 2
    sigma = fwhm / 2.355
    smooth = np.fft.ifft2(
        np.fft.fft2(noise) * np.exp(-2 * (np.pi * sigma) ** 2 * squared)
    )
    field = np.real(smooth)
    return np.asarray(1 / (1 + np.exp(-3 * field / field.std())))


def check_design(
    density: np.ndarray, fixed_void: np.ndarray, must_be_legal: bool, sparse: bool
) -> dict[str, Any]:
    """Legalise one design and re-verify the claim without `verified_scale`.

    The official measurement takes minutes on sparse designs, so those only get the
    official test at the limit itself.
    """
    start = time.time()
    before = density > 0.5
    result = fabrication.legalize(density, fixed_void)
    seconds = round(time.time() - start, 2)
    row = {
        "ok": result.ok,
        "method": result.method,
        "pixels_changed": result.pixels_changed,
        "seconds": seconds,
        "before": dataclasses.asdict(fabrication.measure_up_to(before & ~fixed_void)),
    }
    if result.binary is None:
        return {**row, "false_claim": False, "error": must_be_legal}
    if sparse:
        legal = not any(
            morphology.length_scale_violations_solid(phase, LIMIT).any()
            for phase in (result.binary, ~result.binary)
        )
        after = (LIMIT, LIMIT) if legal else (0, 0)
    else:
        after = imageruler.minimum_length_scale(result.binary)
    flips = (result.binary.T, result.binary[::-1], result.binary[:, ::-1])
    false_claim = (
        min(after) < LIMIT
        or any(not np.array_equal(result.binary, flip) for flip in flips)
        or bool(np.any(result.binary & fixed_void))
    )
    return {
        **row,
        "after": [int(value) for value in after],
        "false_claim": bool(false_claim),
        "error": bool(false_claim or (must_be_legal and result.pixels_changed != 0)),
    }


def check_penalty(challenge: Any, shapes: dict[str, np.ndarray]) -> dict[str, Any]:
    """Check that the penalty ranks bad shapes above good ones and has gradients."""
    seed = challenge.component.seed_density

    def penalty(array: jax.Array) -> jax.Array:
        params = filter_project.FilterProjectParams(
            latents=filter_project.FilterProjectLatents(
                latent_density=dataclasses.replace(seed, array=array)
            ),
            metadata=filter_project.FilterProjectMetadata(beta=8.0),
        )
        return jnp.sum(fabrication.length_scale_constraints(params) ** 2)

    evaluate = jax.jit(jax.value_and_grad(penalty))
    values, finite = {}, True
    for name in ("disk", "wide_rings", "thin_wall", "small_gap"):
        value, gradient = evaluate(jnp.asarray(shapes[name], jnp.float32))
        values = {**values, name: float(value)}
        finite = finite and bool(jnp.isfinite(value) & jnp.isfinite(gradient).all())
    good = max(values["disk"], values["wide_rings"])
    bad = min(values["thin_wall"], values["small_gap"])
    return {"values": values, "finite": finite, "error": not (finite and bad > good)}


def check_published(path: pathlib.Path) -> dict[str, Any]:
    """Compare our measurement of a published design with the leaderboard's."""
    name = path.stem.split("_")[-1][:8]
    scale = fabrication.measure(problem.load_array(path) > 0.5)
    measured = (scale.width, scale.spacing)
    expected = PUBLISHED.get(name)
    return {
        "measured": measured,
        "leaderboard": expected,
        "error": expected is not None and measured != expected,
    }


def main() -> int:
    """Run every check, write the report, and return 1 if any found an error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", nargs="*", type=pathlib.Path, default=[])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    challenge = challenges.photon_extractor()
    seed = challenge.component.seed_density
    fixed_void = np.asarray(seed.fixed_void)
    size = fixed_void.shape[0]
    shapes = synthetic_shapes(size, fixed_void)
    rows = {
        name: check_design(shape.astype(float), fixed_void, name in LEGAL_SHAPES, True)
        for name, shape in shapes.items()
    }
    for fwhm in (6.0, 10.0, 16.0, 24.0):
        for key in range(args.seeds):
            field = random_field(size, fwhm, key)
            rows[f"random_{fwhm:g}px_s{key}"] = check_design(
                field, fixed_void, False, False
            )
            args.out.write_text(json.dumps({"partial": rows}, indent=1))
    rows["penalty"] = check_penalty(challenge, shapes)
    for path in args.published:
        rows[f"published_{path.stem.split('_')[-1][:8]}"] = check_published(path)
    designs = [row for row in rows.values() if "ok" in row]
    errors = [name for name, row in rows.items() if row["error"]]
    summary = {
        "legalized": f"{sum(row['ok'] for row in designs)} of {len(designs)}",
        "errors": errors,
    }
    args.out.write_text(json.dumps({"summary": summary, "checks": rows}, indent=1))
    print(json.dumps(summary))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
