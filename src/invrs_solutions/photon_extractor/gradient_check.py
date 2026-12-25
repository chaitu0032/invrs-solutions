"""Checks the design gradients that every search relies on.

fmmax holds its tangent field fixed when it differentiates, so its gradients leave out
how the design moves that field. `frozen_field_error` checks the gradient that fmmax
does define: with the field held fixed, central differences must agree closely.

The command line measures what matters for optimisation at full size. `measure` saves
gradients at one precision, plus the real change in loss along useful directions (so
the omitted term counts); `compare` shows how far 32-bit gradients are from 64-bit.
"""

import argparse
import dataclasses
import json
import pathlib
import sys
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from fmmax import vector
from totypes import types

from invrs_solutions.photon_extractor import initial, problem

FROZEN_STEP = 1e-5
# Largest change of any pixel, for differences in 64-bit at full size.
PIXEL_STEP = 1e-3
SMOOTH_PIXELS = 10.0


def _with_dtype(params: types.Density2DArray) -> types.Density2DArray:
    dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32
    return dataclasses.replace(params, array=jnp.asarray(params.array, dtype))


def _symmetric(array: jax.Array, params: types.Density2DArray) -> jax.Array:
    """Symmetrize an array and clear the pixels that are not free to change."""
    masked = jnp.where(params.fixed_void, 0.0, array)
    return types.symmetrize_density(dataclasses.replace(params, array=masked)).array


def _direction(params: types.Density2DArray, smooth_pixels: float) -> jax.Array:
    """Return seeded symmetric noise, blurred if `smooth_pixels` is positive."""
    shape = params.array.shape
    noise = np.random.default_rng(1).standard_normal(shape)
    if smooth_pixels > 0:
        frequency = [np.fft.fftfreq(n) for n in shape]
        squared = frequency[0][:, None] ** 2 + frequency[1][None, :] ** 2
        kernel = np.exp(-2 * (np.pi * smooth_pixels) ** 2 * squared)
        noise = np.fft.ifft2(np.fft.fft2(noise) * kernel).real
    return _symmetric(jnp.asarray(noise, params.array.dtype), params)


def frozen_field_error(challenge: Any, params: types.Density2DArray) -> float:
    """Return the relative gap between the gradient and fixed-field differences.

    Needs 64-bit mode. Swaps fmmax's tangent-field function while it traces.
    """
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Differences are only accurate enough in 64-bit mode.")
    params = _with_dtype(params)
    compute_field = vector.compute_tangent_field

    def loss_with(field_fn: Callable[..., Any], array: jax.Array) -> jax.Array:
        vector.compute_tangent_field = field_fn
        try:
            moved = dataclasses.replace(params, array=array)
            return challenge.loss(challenge.component.response(moved)[0])
        finally:
            vector.compute_tangent_field = compute_field

    def record(array: jax.Array) -> tuple[jax.Array, tuple[Any, ...]]:
        fields: list[Any] = []

        def recorder(*args: Any, **kwargs: Any) -> Any:
            fields.append(compute_field(*args, **kwargs))
            return fields[-1]

        return loss_with(recorder, array), tuple(fields)

    def replay(array: jax.Array, fields: tuple[Any, ...]) -> jax.Array:
        saved = iter(fields)
        return loss_with(lambda *args, **kwargs: next(saved), array)

    direction = _direction(params, 0.0)
    (_, fields), grad = jax.jit(jax.value_and_grad(record, has_aux=True))(params.array)
    frozen = jax.jit(replay)
    upper = frozen(params.array + FROZEN_STEP * direction, fields)
    lower = frozen(params.array - FROZEN_STEP * direction, fields)
    difference = float(upper - lower) / (2 * FROZEN_STEP)
    return abs(float(jnp.sum(grad * direction)) - difference) / abs(difference)


def measure(terms: int, grid_um: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return timings, slopes and gradients for a grey-edged and a binary design."""
    challenge = problem.make_challenge(terms, grid_um)
    soft = _with_dtype(initial.make_initial("noisy_rings", challenge))
    x64 = bool(jax.config.read("jax_enable_x64"))
    step = problem.value_and_grad_fn(challenge)
    report: dict[str, Any] = {"x64": x64, "terms": terms, "grid_um": grid_um}
    gradients: dict[str, np.ndarray] = {}
    for name, params in {"soft": soft, "binary": problem.binarize(soft)}.items():
        params = _with_dtype(params)
        jax.block_until_ready(step(params))
        start = time.time()
        (loss, metric), grad = jax.block_until_ready(step(params))
        slope = _symmetric(grad.array, params)
        row = {
            "step_s": round(time.time() - start, 2),
            "loss": float(loss),
            "eval_metric": float(metric),
        }
        if x64:
            directions = {
                "gradient": slope,
                "smooth": _direction(params, SMOOTH_PIXELS),
            }
            row = {**row, "predicted_over_actual": _ratios(step, params, directions)}
        report = {**report, name: row}
        gradients = {**gradients, name: np.asarray(slope)}
        print(name, json.dumps(row), flush=True)
    return report, gradients


def _ratios(
    step: Callable[..., Any],
    params: types.Density2DArray,
    directions: dict[str, jax.Array],
) -> dict[str, float]:
    """Compare predicted slopes with real ones, tangent field included; 1 is ideal."""
    grad = step(params)[1].array
    ratios = {}
    for name, raw in directions.items():
        unit = raw / jnp.max(jnp.abs(raw))
        losses = [
            float(
                step(dataclasses.replace(params, array=params.array + h * unit))[0][0]
            )
            for h in (PIXEL_STEP, -PIXEL_STEP)
        ]
        actual = (losses[0] - losses[1]) / (2 * PIXEL_STEP)
        ratios[name] = float(jnp.sum(grad * unit)) / actual
    return ratios


def compare(first: pathlib.Path, second: pathlib.Path) -> dict[str, Any]:
    """Compare two saved sets of gradients; the second is the reference."""
    with np.load(first) as a, np.load(second) as b:
        pairs = {name: (a[name].ravel(), b[name].ravel()) for name in b.files}
    return {
        name: {
            "cosine": float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)),
            "relative_error": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        }
        for name, (x, y) in pairs.items()
    }


def main() -> int:
    """Measure gradients, or compare two saved measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terms", type=int, default=1200)
    parser.add_argument("--grid", type=float, default=problem.DEFAULT_GRID_UM)
    parser.add_argument("--compare", nargs=2, type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="a .json file")
    args = parser.parse_args()
    if args.compare:
        report = compare(*args.compare)
        print(json.dumps(report))
    else:
        report, gradients = measure(args.terms, args.grid)
        np.savez_compressed(args.out.with_suffix(".npz"), **gradients)
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
