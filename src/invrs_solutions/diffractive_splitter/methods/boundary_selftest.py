"""Quick check of the legaliser and the boundary search, before long runs.

Prints one PASS or FAIL line per check, and exits with status 1 if any check failed:
python -m invrs_solutions.diffractive_splitter.methods.boundary_selftest
"""

import dataclasses
import functools
import json
import pathlib
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from typing import Any
from unittest import mock

import imageruler
import jax
import jax.numpy as jnp
import numpy as onp
from fmmax import vector
from scipy import ndimage

from invrs_solutions.diffractive_splitter import core
from invrs_solutions.diffractive_splitter.methods import boundary_search, legalise

NUM_TERMS = 100
GRID_SHAPE = (180, 180)
THICKNESS_UM = 0.7
CORRELATION_LENGTHS_PX = (5.0, 6.0, 7.0, 8.0, 9.0)
MIN_SUCCESS_RATE = 0.9
ITERATIONS = 3
ERRORS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError)
ERRORS += (SystemExit, TypeError, ValueError)


def smooth_pattern(seed: int, sigma: float) -> onp.ndarray:
    """Return a periodic random density with values in `[0, 1]`."""
    noise = onp.random.default_rng(seed).standard_normal(GRID_SHAPE)
    noise = ndimage.gaussian_filter(noise, sigma, mode="wrap")
    return 0.5 + 0.5 * noise / abs(noise).max()


def check_violations() -> tuple[bool, str]:
    """Compares the fast violation map with imageruler's."""
    for seed in range(4):
        pattern = smooth_pattern(seed, 6.0) >= 0.5
        expected = imageruler.length_scale_violations_solid(
            pattern, legalise.MIN_LENGTH_PX, legalise.PERIODIC
        )
        if not onp.array_equal(expected, legalise.violations(pattern)):
            return False, f"different violations for seed {seed}"
    return True, "4 patterns"


def check_legaliser() -> tuple[bool, str]:
    """Legalises random patterns, and verifies the results with imageruler."""
    results = []
    for seed in range(15):
        sigma = CORRELATION_LENGTHS_PX[seed % len(CORRELATION_LENGTHS_PX)]
        result = legalise.legalise(smooth_pattern(seed, sigma), seed=seed)
        if result.pattern is not None:
            scale = imageruler.minimum_length_scale(result.pattern, (True, True))
            if min(scale) < legalise.MIN_LENGTH_PX:
                return False, f"seed {seed} is labelled feasible, but has {scale}"
        results.append(result)
    rate = float(onp.mean([result.feasible for result in results]))
    seconds = [result.seconds for result in results]
    changed = [result.changed for result in results if result.feasible]
    text = (
        f"success rate {rate:.2f}, median {onp.median(seconds):.2f} s, "
        f"maximum {max(seconds):.2f} s, changed pixels {changed}"
    )
    return rate >= MIN_SUCCESS_RATE, text


def check_jacobian() -> tuple[bool, str]:
    """Compares the Jacobian with central differences in a random direction.

    fmmax excludes the change of the tangent vector field from gradients. The field is
    therefore frozen in the check; the effect of this omission is only reported.
    """
    challenge = core.make_challenge(NUM_TERMS)
    exact = boundary_search.Simulator(challenge, chunk=4)
    frozen = boundary_search.Simulator(challenge, chunk=4)
    dtype = jnp.zeros(()).dtype
    density = jnp.asarray(0.2 + 0.6 * smooth_pattern(0, 6.0), dtype)
    direction = jnp.asarray(smooth_pattern(1, 4.0) - 0.5, dtype)
    thicknesses = jnp.asarray([THICKNESS_UM], dtype)

    solid, void = exact.spec.permittivity_grating, exact.spec.permittivity_encapsulation
    permittivity = void + density * (solid - void)
    field_fn = vector.VECTOR_FIELD_SCHEMES[exact.sim_params.formulation.value]

    def frozen_field_fn(_: jnp.ndarray, expansion: Any, vectors: Any) -> Any:
        return field_fn(permittivity, expansion, vectors)

    frozen.sim_params = dataclasses.replace(
        frozen.sim_params, formulation=frozen_field_fn
    )
    modes, modes_vjp = exact.solve(density)
    jacobian = onp.asarray(exact.pull_back(modes_vjp, modes, thicknesses[0]))
    actual = onp.tensordot(jacobian, onp.asarray(direction), axes=2)

    def error(simulator: boundary_search.Simulator, step: float = 0.02) -> float:
        high, low = (
            simulator.scan(simulator.solve(density + d)[0], thicknesses)[0]
            for d in (step * direction, -step * direction)
        )
        expected = onp.asarray(high - low) / (2 * step)
        return float(onp.linalg.norm(actual - expected) / onp.linalg.norm(expected))

    frozen_error, exact_error = error(frozen), error(exact)
    text = f"relative error {frozen_error:.4f}; with a changing field {exact_error:.4f}"
    return frozen_error < 0.05, text


def write_initial_design(path: pathlib.Path) -> None:
    """Write a random grayscale design, which is not feasible."""
    params = core.make_challenge(NUM_TERMS).component.init(jax.random.PRNGKey(0))
    density = params[core.DENSITY]
    array = jnp.asarray(smooth_pattern(3, 8.0), density.array.dtype)
    core.save_params(
        path, {**params, core.DENSITY: dataclasses.replace(density, array=array)}
    )


def check_search(folder: pathlib.Path) -> tuple[bool, str]:
    """Runs and resumes a search, checking all designs that it saves."""
    write_initial_design(folder / "init.json")
    saved: list[tuple[float, int]] = []
    original_save = boundary_search.save

    def checked_save(
        out: pathlib.Path,
        template: core.Params,
        state: boundary_search.State,
        log: dict[str, Any],
    ) -> None:
        original_save(out, template, state, log)
        params = core.load_params(out / "best_feasible.json")
        if not set(onp.unique(params[core.DENSITY].array)) <= {0.0, 1.0}:
            raise ValueError("A saved design is not binary")
        saved.append((log["history"][-1]["metric"], min(core.length_scale(params))))

    run = functools.partial(
        boundary_search.run, folder / "init.json", folder / "out", NUM_TERMS
    )
    with mock.patch.object(boundary_search, "save", checked_save):
        run(iterations=ITERATIONS - 1)
        log = run(iterations=ITERATIONS)
    history = json.loads((folder / "out" / "log.json").read_text())["history"]
    metrics = [metric for metric, _ in saved]
    outcomes = [entry["outcome"] for entry in history]
    text = f"metrics {[round(m, 5) for m in metrics]}, outcomes {outcomes}"
    if [entry["iteration"] for entry in history] != list(range(ITERATIONS + 1)):
        return False, f"unexpected iterations in the log; {text}"
    if min(scale for _, scale in saved) < legalise.MIN_LENGTH_PX:
        return False, f"infeasible design saved; {text}"
    # A resumed run simulates the design again, with rounding differences.
    if (onp.diff(metrics) < -5e-5).any():
        return False, f"the metric decreased; {text}"
    if "trial" not in history[1]:
        return False, f"no design was simulated; {text}"

    final = core.evaluate(core.load_params(folder / "out/best_feasible.json"), 100)
    difference = abs(final["eval_metric"] - metrics[-1])
    text = f"{text}, differs from the gym by {difference:.1e} ({log['gym_metric']:.5f})"
    return difference < 1e-3, text


def main() -> None:
    """Runs all checks, the quickest first."""
    print(f"Devices: {jax.devices()}", flush=True)
    failures = 0
    with tempfile.TemporaryDirectory() as folder:
        checks: dict[str, Callable[[], tuple[bool, str]]] = {
            "violations": check_violations,
            "legaliser": check_legaliser,
            "jacobian": check_jacobian,
            "search": functools.partial(check_search, pathlib.Path(folder)),
        }
        for name, check in checks.items():
            start = time.monotonic()
            try:
                passed, text = check()
            except ERRORS as error:
                traceback.print_exc(file=sys.stdout)
                passed, text = False, f"{type(error).__name__}: {str(error)[:300]}"
            failures += not passed
            label = "PASS" if passed else "FAIL"
            seconds = time.monotonic() - start
            print(f"{label} {name}: {text} [{seconds:.0f} s]", flush=True)
    print("FAIL" if failures else "PASS", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
