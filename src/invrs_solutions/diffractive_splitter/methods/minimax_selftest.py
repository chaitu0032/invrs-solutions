"""Fast check of the minimax refinement with 100 Fourier terms, meant for a GPU.

Prints a line with PASS, FAIL or INFO for each check, and exits with an error if a check
fails. All checks run even if an earlier one fails.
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

import jax
import jax.numpy as jnp
import numpy as onp
from fmmax import vector
from invrs_gym import utils
from invrs_gym.challenges.diffract import splitter_challenge
from invrs_opt.parameterization import base, gaussian_levelset
from scipy import ndimage

from invrs_solutions.diffractive_splitter import core, levelset_memory
from invrs_solutions.diffractive_splitter.methods import minimax

NUM_TERMS = 100
RADIUS_PX = 0.3
TOLERANCE = 0.05
THICKNESS_UM = 0.7


def smooth_noise(seed: int, width: float) -> onp.ndarray:
    """Return periodic random noise with a largest magnitude of one."""
    noise = onp.random.default_rng(seed).normal(size=(minimax.SIZE, minimax.SIZE))
    noise = ndimage.gaussian_filter(noise, width, mode="wrap")
    return noise / abs(noise).max()


def relative_error(actual: onp.ndarray, expected: onp.ndarray) -> float:
    """Return the norm of the difference relative to the norm of `expected`."""
    return float(onp.linalg.norm(actual - expected) / onp.linalg.norm(expected))


def make_frozen_simulator(solid: onp.ndarray) -> minimax.Simulator:
    """Return a simulator whose tangent field is always that of the design `solid`.

    fmmax excludes the tangent field from its gradients, so finite differences by
    density agree with the Jacobian only if this field does not change.
    """
    spec = splitter_challenge.DIFFRACTIVE_SPLITTER_SPEC
    permittivity = utils.transforms.interpolate_permittivity(
        permittivity_solid=jnp.asarray(spec.permittivity_grating),
        permittivity_void=jnp.asarray(spec.permittivity_encapsulation),
        density=jnp.asarray(solid, jnp.zeros(()).dtype),
    )
    sim_params = splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS
    field_fn = vector.VECTOR_FIELD_SCHEMES[sim_params.formulation.value]

    def frozen_field_fn(_: jnp.ndarray, expansion: Any, vectors: Any) -> Any:
        return field_fn(permittivity, expansion, vectors)

    return minimax.Simulator(
        splitter_challenge.diffractive_splitter(
            sim_params=dataclasses.replace(
                sim_params,
                approximate_num_terms=NUM_TERMS,
                formulation=frozen_field_fn,  # type: ignore[arg-type]
            )
        )
    )


class Checks:
    """The checks, which share one simulator, design and Jacobian."""

    def __init__(self) -> None:
        """Initializes a random smooth design."""
        self.simulator = minimax.Simulator(core.make_challenge(NUM_TERMS))
        self.solid = smooth_noise(seed=13, width=13.0) > 0

    @functools.cached_property
    def jacobian(self) -> list[onp.ndarray]:
        """Efficiencies and their gradients by density and thickness."""
        return self.simulator.jacobian(self.solid, THICKNESS_UM)

    @functools.cached_property
    def model(self) -> minimax.LinearModel:
        """The linear model around the design."""
        amplitude = minimax.fit_amplitude(self.solid)
        design = minimax.Design(
            amplitude=amplitude,
            offset=minimax.fit_offset(self.solid, amplitude),
            thickness=THICKNESS_UM,
            solid=self.solid,
            efficiency=self.jacobian[0],
            length=minimax.length_of(self.solid),
        )
        constraints = minimax.FabricationConstraints(self.simulator.template)
        values, rows = constraints.linearise(amplitude)
        by_pixel = minimax.two_sided_average(self.jacobian[1], self.solid)
        return minimax.LinearModel(design, by_pixel, self.jacobian[2], values, rows)

    def levelset(self) -> tuple[bool, str]:
        """The numpy levelset equals that of invrs-opt."""
        density = self.simulator.template[core.DENSITY]
        amplitude = onp.random.default_rng(0).normal(size=(36, 36))
        params = gaussian_levelset.GaussianLevelsetParams(
            latents=gaussian_levelset.GaussianLevelsetLatents(jnp.asarray(amplitude)),
            metadata=gaussian_levelset.GaussianLevelsetMetadata(
                length_scale_spacing_factor=2.0,
                length_scale_fwhm_factor=1.0,
                smoothing_factor=1,
                density_shape=density.shape,
                density_metadata=base.Density2DMetadata.from_density(density),
            ),
        )
        original = levelset_memory.original_phi_from_params(params, pad_pixels=0)
        error = relative_error(minimax.levelset(amplitude), onp.asarray(original))
        return error < 1e-4, f"relative error {error:.1e}"

    def metric(self) -> tuple[bool, str]:
        """The metric equals that of the challenge, and forward passes agree."""
        efficiency = self.simulator.efficiencies(self.solid, THICKNESS_UM)
        metric = minimax.metric_of(efficiency)
        params = self.simulator.params(self.solid, THICKNESS_UM)
        expected = core.evaluate(params, NUM_TERMS)["eval_metric"]
        error = relative_error(self.jacobian[0], efficiency)
        passed = abs(metric - expected) < 1e-4 and error < 1e-3
        return passed, f"{metric:.6f} vs {expected:.6f}, forward error {error:.1e}"

    def thickness_gradient(self) -> tuple[bool, str]:
        """The gradient by thickness equals central differences."""
        step = 2e-3
        high, low = (
            self.simulator.efficiencies(self.solid, THICKNESS_UM + sign * step)
            for sign in (1, -1)
        )
        error = relative_error(self.jacobian[2], (high - low) / (2 * step))
        return error < TOLERANCE, f"relative error {error:.4f}"

    def density_gradient(self) -> tuple[bool, str]:
        """The gradient along a random direction equals central differences."""
        step, direction = 0.02, smooth_noise(seed=1, width=6.0)
        simulator = make_frozen_simulator(self.solid)
        high, low = (
            simulator.efficiencies(self.solid + sign * step * direction, THICKNESS_UM)
            for sign in (1, -1)
        )
        actual = self.jacobian[1].reshape(minimax.NUM_ORDERS, -1) @ direction.flatten()
        error = relative_error(actual, (high - low) / (2 * step))
        return error < TOLERANCE, f"relative error {error:.4f}"

    def linear_program(self) -> tuple[bool, str]:
        """A step of the linear program improves the linearised metric."""
        design = self.model.design
        metric = minimax.metric_of(design.efficiency)
        error = 1 - metric / design.efficiency.sum()
        free = onp.ones(design.amplitude.shape, bool)
        start = time.time()
        solution = self.model.solve(RADIUS_PX, free, error)
        seconds = time.time() - start
        if solution is None:
            return False, "the linear program has no solution"
        passed = solution[0] > metric
        return passed, f"{metric:.4f} -> {solution[0]:.4f} in {seconds:.2f} s"

    def rounded_step(self) -> tuple[bool | None, str]:
        """Compares predicted and simulated changes of a rounded step; never fails."""
        old = self.model.design
        candidates = minimax.propose_for_radius(self.model, RADIUS_PX, seed=0)
        tried = max(candidates, key=lambda x: x.merit)
        actual = self.simulator.efficiencies(tried.solid, tried.thickness)
        predicted, change = tried.efficiency - old.efficiency, actual - old.efficiency
        correlation = onp.corrcoef(predicted, change)[0, 1]
        slope = float(predicted @ change / (predicted @ predicted))
        metrics = [
            minimax.metric_of(x) for x in (old.efficiency, tried.efficiency, actual)
        ]
        flips = int((tried.solid != old.solid).sum())
        return None, (
            f"{flips} pixels, correlation {correlation:.3f}, slope {slope:.3f}, metric "
            f"{metrics[0]:.4f}, predicted {metrics[1]:.4f}, simulated {metrics[2]:.4f}"
        )

    def iterations(self) -> tuple[bool, str]:
        """Three iterations run, are resumed, and do not lose the best design."""
        with tempfile.TemporaryDirectory() as folder:
            out = pathlib.Path(folder)
            init = out / "init.json"
            core.save_params(init, self.simulator.params(self.solid, THICKNESS_UM))
            settings = minimax.Settings(str(init), NUM_TERMS, RADIUS_PX, 1e-3, 2.0)
            minimax.Run(settings, out, chunk=7).run(2, float("inf"))
            minimax.Run(settings, out, chunk=7).run(3, float("inf"))
            log = json.loads((out / "log.json").read_text())
            best = core.load_params(out / "best_any.json")
            saved = core.evaluate(best, NUM_TERMS)["eval_metric"]
        first, last = log["history"][0]["metric"], log["best"]["any"]["metric"]
        numbers = [entry["iteration"] for entry in log["history"]]
        consistent = abs(saved - last) < 1e-4 and numbers == [0, 1, 2, 3]
        return consistent and last > first, f"metric {first:.4f} -> {last:.4f}"


def report(name: str, check: Callable[[], tuple[bool | None, str]]) -> bool:
    """Run a check, print its result, and return whether it did not fail."""
    start = time.time()
    try:
        passed, text = check()
    except Exception as exc:  # noqa: BLE001 - reported as a failed check
        traceback.print_exc()
        passed, text = False, f"{type(exc).__name__}: {str(exc)[:300]}"
    label = "INFO" if passed is None else "PASS" if passed else "FAIL"
    print(f"{label} {name}: {text} ({time.time() - start:.1f} s)", flush=True)
    return passed is None or bool(passed)


def main() -> None:
    """Runs all checks."""
    print(f"Device: {jax.devices()[0].device_kind}", flush=True)
    checks = Checks()
    results = [
        report(check.__name__, check)
        for check in (
            checks.levelset,
            checks.metric,
            checks.thickness_gradient,
            checks.density_gradient,
            checks.linear_program,
            checks.rounded_step,
            checks.iterations,
        )
    ]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
