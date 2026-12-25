"""Quick self-test of the global search, meant for the machine that runs the search.

Every check prints `PASS` or `FAIL`; the exit code is nonzero if any of them fails.
"""

import json
import pathlib
import sys
import tempfile
import time
import traceback
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.diffractive_splitter import core, thin_element
from invrs_solutions.diffractive_splitter.methods import global_search
from invrs_solutions.diffractive_splitter.methods import slice_batch as sb

SETTINGS = sb.Settings(num_slices=3)
NUM_EVALUATIONS = 4
TOP_K = 2
SEARCH_ARGS = (
    *("--seed", "1", "--num-designs", "32", "--batch-size", "8", "--steps", "10"),
    *("--top-k", str(TOP_K), "--num-terms", "100", "--max-seconds", "240"),
    *("--rounds", "1", "--evals-per-round", str(NUM_EVALUATIONS)),
    *("--fit-steps", "5", "--max-slices", "2", "--pool-size", "16"),
)


def make_batch(size: int = 4) -> sb.Batch:
    """Return a few random designs."""
    return sb.random_batch(jax.random.PRNGKey(0), size, (0.6, 0.8))


def binary_densities(batch: sb.Batch) -> jnp.ndarray:
    """Return the binarized densities."""
    return (sb.export_densities(batch) > 0.5).astype(float)


def check_thin_element() -> None:
    """A single slice must equal the thin-element model for binary designs."""
    batch = make_batch()
    densities = binary_densities(batch)
    params = sb.default_params()
    result = sb.predict(sb.Settings(1), params, densities, batch.thickness_um)
    for i, density in enumerate(densities):
        design = global_search.make_params(density, float(batch.thickness_um[i]))
        expected = thin_element.order_efficiencies(design)
        onp.testing.assert_allclose(result[i], expected, rtol=1e-3, atol=1e-6)


def check_slices() -> None:
    """Efficiencies must be physical, and converge with the number of slices."""
    batch = make_batch()
    args = (sb.default_params(), binary_densities(batch), batch.thickness_um)
    results = [sb.predict(sb.Settings(num), *args) for num in (1, 4, 8, 16)]
    for result in results:
        assert jnp.all(jnp.sum(result, axis=(1, 2)) <= 1.0), "power is not conserved"
    errors = [float(jnp.amax(jnp.abs(x - results[-1]))) for x in results[:-1]]
    print("Differences from 16 slices, for 1, 4 and 8 slices:", errors, flush=True)
    assert errors[2] < errors[0], "no convergence with the number of slices"


def check_gradients() -> None:
    """Gradients must be finite, and agree with finite differences."""
    batch = make_batch()
    params = sb.default_params()._replace(
        bias_x_px=jnp.asarray(0.5), blur_px2=jnp.asarray(1.0)
    )

    def evaluate(batch: sb.Batch) -> tuple:
        beta, exponent = jnp.asarray(4.0), jnp.asarray(4.0)
        return sb.loss_and_grad(SETTINGS, params, batch, beta, exponent)

    loss, (by_latents, by_thickness) = evaluate(batch)
    for array in (loss, by_latents, by_thickness):
        assert jnp.all(jnp.isfinite(array)), "values are not finite"

    norm = jnp.sqrt(jnp.sum(by_latents**2, axis=(1, 2), keepdims=True))
    step = 0.01 * by_latents / norm
    high, _ = evaluate(batch._replace(latents=batch.latents + step))
    low, _ = evaluate(batch._replace(latents=batch.latents - step))
    onp.testing.assert_allclose(
        (high - low) / 0.02, norm[:, 0, 0], rtol=0.05, atol=0.05
    )

    step = 0.002
    high, _ = evaluate(batch._replace(thickness_um=batch.thickness_um + step))
    low, _ = evaluate(batch._replace(thickness_um=batch.thickness_um - step))
    expected = (high - low) / (2 * step)
    onp.testing.assert_allclose(by_thickness, expected, rtol=0.05, atol=0.1)


def check_optimiser() -> None:
    """A few steps must reduce the loss, and respect the bounds."""
    schedule = sb.make_schedule(40, first_beta=4.0, first_exponent=8.0, rate=0.03)
    schedule = schedule._replace(betas=jnp.full(40, 4.0), exponents=jnp.full(40, 8.0))
    batch, losses = sb.optimise(SETTINGS, sb.default_params(), make_batch(), schedule)
    print("Losses, first and last:", losses[0], losses[-1], flush=True)
    assert jnp.all(losses[-1] < losses[0]), "loss is not reduced"
    assert jnp.amax(jnp.abs(batch.latents)) <= 1.0, "latents exceed the bounds"


def check_fit() -> None:
    """Fitting must reduce the misfit for data from a model with known corrections."""
    batch = make_batch()
    densities, start = binary_densities(batch), sb.default_params()
    truth = start._replace(phase_scale=jnp.asarray(1.05), bias_x_px=jnp.asarray(1.0))
    targets = sb.predict(SETTINGS, truth, densities, batch.thickness_um)
    args = (densities, batch.thickness_um, targets, jnp.ones(len(targets)))
    params, losses = sb.fit_params(SETTINGS, 100, start, *args)
    print("Misfit:", losses[0], losses[-1], params, flush=True)
    assert losses[-1] < 0.5 * losses[0], "misfit is not reduced"


def check_comparison() -> None:
    """Shifted and reflected copies must agree, unlike independent designs."""
    densities = binary_densities(make_batch())
    copy = jnp.roll(densities[0], (17, -40), axis=(0, 1))[::-1]
    result = sb.agreement(copy, sb.signed_spectra(densities))
    print("Agreement:", result, flush=True)
    assert abs(result[0] - 1) < 1e-3, "copy is not recognised"
    assert jnp.amax(result[1:]) < 0.95, "independent designs agree"


def check_recombination() -> None:
    """Offspring must be finite, within the bounds, and differ from their parents."""
    parents = make_batch()
    partners = parents._replace(latents=parents.latents[::-1])
    children = sb.recombine(jax.random.PRNGKey(1), parents, partners)
    assert children.latents.shape == parents.latents.shape, "wrong shape"
    assert jnp.all(jnp.abs(children.latents) <= 1.0), "latents exceed the bounds"
    assert not jnp.allclose(children.latents, parents.latents), "nothing changed"


def check_search() -> None:
    """A tiny search must write consistent outputs."""
    with tempfile.TemporaryDirectory() as folder:
        out = pathlib.Path(folder)
        global_search.main([*SEARCH_ARGS, "--out", str(out)])
        reports = json.loads((out / "calibration.json").read_text())
        assert len(reports) == 2 and "model" in reports[0], "incomplete calibration"
        ranking = json.loads((out / "ranking.json").read_text())
        designs = ranking["designs"]
        # Without final designs, the search was cut short or found only duplicates.
        num_calibration = reports[0]["num_designs"]
        assert len(designs) > num_calibration, f"only {len(designs)} designs"
        metrics = [design["eval_metric"] for design in designs]
        assert metrics == sorted(metrics, reverse=True), "designs are not ranked"
        assert ranking["by_metric"] == [d["file"] for d in designs], "wrong files"
        for design in designs:
            check_saved_design(out / design["file"], design)
        result = core.evaluate(core.load_params(out / designs[0]["file"]), 100)
        onp.testing.assert_allclose(result["eval_metric"], metrics[0], rtol=1e-2)


def check_saved_design(path: pathlib.Path, info: dict) -> None:
    """A saved design must be loadable, smooth, and have the listed thickness."""
    params = core.load_params(path)
    density = params[core.DENSITY]
    assert density.array.shape == sb.GRID_SHAPE, "wrong shape"
    assert jnp.all((density.array >= -1e-5) & (density.array <= 1 + 1e-5)), "bounds"
    is_gray = (density.array > 0.01) & (density.array < 0.99)
    assert jnp.mean(is_gray) > 0.001, "density is not smooth"
    thickness = float(params[core.THICKNESS_GRATING].array)
    assert abs(thickness - info["thickness_grating_um"]) < 1e-5, "wrong thickness"


CHECKS: tuple[Callable[[], None], ...] = (
    check_thin_element,
    check_slices,
    check_gradients,
    check_optimiser,
    check_fit,
    check_comparison,
    check_recombination,
    check_search,
)


def main() -> None:
    """Runs all checks, continuing after failures so that all errors are reported."""
    print(f"Devices: {jax.devices()}", flush=True)
    failures = []
    for check in CHECKS:
        start = time.time()
        try:
            check()
            status = "PASS"
        except Exception:  # noqa: BLE001 - reported, and fails the self-test
            traceback.print_exc()
            status = "FAIL"
            failures.append(check.__name__)
        print(f"{status} {check.__name__} ({time.time() - start:.1f}s)", flush=True)
    print(f"{len(CHECKS) - len(failures)} of {len(CHECKS)} checks passed", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
