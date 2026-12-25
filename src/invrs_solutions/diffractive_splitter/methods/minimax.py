"""Refine a binary splitter design by sequential linear programming on the eval metric.

The variables are the Gaussian levelset amplitudes of invrs-opt (one control point per
5 pixels) and the grating thickness. Each iteration has three steps:

1. Compute the 49 order efficiencies and their gradients by density and thickness.
2. Maximise the linearised total efficiency with a linear program, for several limits on
   the uniformity error, inside a trust region measured in pixels of boundary motion.
3. Simulate the resulting binary design, and accept it if the true metric improves.

Only binary designs are simulated. The levelset is sampled once per pixel (a smoothing
factor of 1), so its density has no gray pixels, and is exactly the scored design. The
threshold has no gradient, hence the linear program treats a pixel at the boundary as
partially covered (`interface_weight`). Its solution is then rounded to whole pixels
with a model that counts the pixels that actually flip, which needs no simulation.
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any

import imageruler
import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.diffract import common, splitter_challenge
from invrs_opt.parameterization import base, gaussian_levelset
from scipy import ndimage, optimize

from invrs_solutions.diffractive_splitter import core, levelset_memory

NUM_ORDERS = splitter_challenge.SPLITTING[0] * splitter_challenge.SPLITTING[1]
LENGTH_PX = 10  # Required width and spacing.
SIZE = 180  # Pixels along each axis of the density.
SPACING = 5  # Pixels per control point, i.e. two points per minimum length.
PERIODIC = (True, True)
THICKNESS_BOUNDS_UM = (0.5, 1.5)
THICKNESS_PER_PX = 0.01  # Thickness change in um allowed per pixel of trust radius.

NUM_CONSTRAINTS = 160
CONSTRAINT_TILE = 12
CONSTRAINT_WEIGHT = 0.05  # Metric lost per unit increase of a levelset constraint.
SHORTFALL_WEIGHT = 0.02  # Metric lost per pixel of missing length scale.
UNIFORMITY_FACTORS = (1.3, 1.0, 0.75, 0.5, 0.3, 0.15, 0.05)
STEP_FRACTIONS = (1.0, 0.75, 0.5, 0.25)
FREEZE_ROUNDS = 3
POLISH_TRIALS = 2000
MIN_GAIN = 1e-6  # Smaller improvements of the merit are treated as numerical noise.


def metric_of(efficiency: onp.ndarray) -> float:
    """Return the eval metric of the gym for the given order efficiencies."""
    high, low = efficiency.max(), efficiency.min()
    return float(efficiency.sum() * 2 * low / (high + low))


def merit_of(metric: float, length: int) -> float:
    """Return the metric with a penalty for a length scale that is too small."""
    return metric - SHORTFALL_WEIGHT * max(0, LENGTH_PX - length)


# -----------------------------------------------------------------------------
# Simulation.
# -----------------------------------------------------------------------------


class Simulator:
    """Computes order efficiencies and their Jacobian with the gym's own simulation."""

    def __init__(
        self, challenge: splitter_challenge.DiffractiveSplitterChallenge, chunk: int = 7
    ) -> None:
        """Initializes the simulator; `chunk` orders are differentiated at a time."""
        template = challenge.component.init(jax.random.PRNGKey(0))
        zeros = {
            key: dataclasses.replace(
                template[key], array=jnp.zeros_like(template[key].array)
            )
            for key in (common.THICKNESS_CAP, common.THICKNESS_SPACER)
        }
        self.template = {**template, **zeros}
        self.challenge = challenge
        self.chunk = chunk
        self._forward_jit = jax.jit(self._forward)
        self._jacobian_jit = jax.jit(self._jacobian)

    def params(self, density: Any, thickness: Any) -> core.Params:
        """Return the gym parameters for a density in `[0, 1]` and a thickness."""
        old_density = self.template[core.DENSITY]
        old_thickness = self.template[core.THICKNESS_GRATING]
        density = jnp.asarray(density, old_density.array.dtype)
        thickness = jnp.asarray(thickness, old_thickness.array.dtype)
        return {
            **self.template,
            core.DENSITY: dataclasses.replace(old_density, array=density),
            core.THICKNESS_GRATING: dataclasses.replace(old_thickness, array=thickness),
        }

    def _forward(self, density: jnp.ndarray, thickness: jnp.ndarray) -> jnp.ndarray:
        response, _ = self.challenge.component.response(self.params(density, thickness))
        return core.order_efficiencies(response).flatten()

    def _jacobian(self, density: jnp.ndarray, thickness: jnp.ndarray) -> Any:
        # The eigendecomposition and the LU factors of the scattering matrices are
        # residuals of the single `vjp`, shared by all orders. Repeated per chunk, but
        # not per order, is the LU of the eigenvectors in the gradient of `fmmax.eig`.
        efficiency, pullback = jax.vjp(self._forward, density, thickness)
        cotangents = jnp.eye(NUM_ORDERS, dtype=efficiency.dtype)
        rows = jax.lax.map(pullback, cotangents, batch_size=self.chunk)
        return efficiency, *rows

    def _call(self, fn: Any, density: Any, thickness: float) -> list[onp.ndarray]:
        dtype = self.template[core.DENSITY].array.dtype
        outputs = fn(jnp.asarray(density, dtype), jnp.asarray(thickness, dtype))
        arrays = [onp.asarray(x, float) for x in jax.tree_util.tree_leaves(outputs)]
        if not all(onp.isfinite(x).all() for x in arrays):
            raise FloatingPointError(
                "The simulation returned values that are not finite"
            )
        return arrays

    def efficiencies(self, density: Any, thickness: float) -> onp.ndarray:
        """Return the 49 order efficiencies."""
        return self._call(self._forward_jit, density, thickness)[0]

    def jacobian(self, density: Any, thickness: float) -> list[onp.ndarray]:
        """Return efficiencies, `(49, 180, 180)` density and `(49,)` thickness rows."""
        return self._call(self._jacobian_jit, density, thickness)


# -----------------------------------------------------------------------------
# Levelset geometry.
# -----------------------------------------------------------------------------


def _make_kernel() -> onp.ndarray:
    """Return the periodic Gaussians of one axis, `(pixels, control points)`."""
    sigma = LENGTH_PX / (2 * onp.sqrt(2 * onp.log(2)))
    pixels = 0.5 + onp.arange(SIZE)[:, onp.newaxis]
    control = SPACING * (0.5 + onp.arange(SIZE // SPACING))
    shifts = (-SIZE, 0, SIZE)
    return sum(onp.exp(-(((pixels - control - s) / sigma) ** 2)) for s in shifts)


KERNEL = _make_kernel()
# Largest change of the levelset function if all amplitudes change by one.
REACH = float(KERNEL.sum(axis=1).max() ** 2)


def levelset(amplitude: onp.ndarray) -> onp.ndarray:
    """Return the levelset function; the design is solid where it is positive."""
    return KERNEL @ amplitude @ KERNEL.T


def fit_amplitude(solid: onp.ndarray, steps: int = 300) -> onp.ndarray:
    """Return amplitudes whose levelset reproduces `solid`, with unit slope at edges.

    With a unit slope, a change of the levelset function by one moves edges by a pixel.
    """
    tiled = onp.tile(solid, (3, 3))
    inside = ndimage.distance_transform_edt(tiled) - 0.5
    outside = ndimage.distance_transform_edt(~tiled) - 0.5
    distance = onp.where(tiled, inside, -outside)[SIZE : 2 * SIZE, SIZE : 2 * SIZE]
    # The sine profile of the narrowest feature that meets the levelset constraints.
    width = LENGTH_PX * gaussian_levelset.DEFAULT_LENGTH_SCALE_CONSTRAINT_FACTOR
    clipped = onp.clip(distance, -width / 2, width / 2)
    target = width / onp.pi * onp.sin(onp.pi * clipped / width)
    sign, inverse = onp.where(solid, 1.0, -1.0), onp.linalg.pinv(KERNEL)
    amplitude = inverse @ target @ inverse.T
    best, fewest = amplitude, onp.inf
    for _ in range(steps):
        phi = levelset(amplitude)
        errors = int(((phi > 0) != solid).sum())
        if errors < fewest:
            best, fewest = amplitude, errors
        # Push pixels that are wrong, or almost wrong, towards the required sign.
        target = target + sign * onp.maximum(0.0, 0.2 - sign * phi)
        amplitude = inverse @ target @ inverse.T
    return best


def fit_offset(solid: onp.ndarray, amplitude: onp.ndarray) -> onp.ndarray:
    """Return the correction that makes the levelset reproduce `solid` exactly.

    It is zero except at the few pixels where the fit is wrong. Without it, these pixels
    could already violate the length scale of a valid design.
    """
    phi = levelset(amplitude)
    return onp.where((phi > 0) != solid, onp.where(solid, 0.1, -0.1) - phi, 0.0)


def interface_weight(phi: onp.ndarray) -> onp.ndarray:
    """Return the change of pixel coverage per change of the levelset function."""
    slopes = [
        abs(onp.roll(phi, -1, axis) - onp.roll(phi, 1, axis)) / 2 for axis in (0, 1)
    ]
    slope = onp.maximum(slopes[0] + slopes[1], 1e-3)
    return onp.maximum(0.0, 1 - abs(phi) / slope) / slope


def two_sided_average(gradient: onp.ndarray, solid: onp.ndarray) -> onp.ndarray:
    """Average gradients over the solid and the void side of nearby edges.

    A flipped pixel changes the permittivity by a finite amount, whereas the gradient by
    density differs between solid and void. The mean of both sides is a better estimate.
    """
    means, weights = [], []
    for mask in (solid, ~solid):
        mask_blur = ndimage.uniform_filter(mask.astype(float), 3, mode="wrap")
        blur = ndimage.uniform_filter(gradient * mask, (1, 3, 3), mode="wrap")
        weights.append(mask_blur > 0.05)
        means.append(onp.where(weights[-1], blur / onp.maximum(mask_blur, 0.05), 0.0))
    return (means[0] + means[1]) / (weights[0].astype(float) + weights[1])


def length_of(solid: onp.ndarray) -> int:
    """Return the smaller of the minimum width and spacing in pixels."""
    return int(min(imageruler.minimum_length_scale(solid, periodic=PERIODIC)))


def away_from_violations(solid: onp.ndarray) -> onp.ndarray:
    """Return a mask of the control points that do not affect a violation."""
    violations = sum(
        imageruler.length_scale_violations_solid(x, LENGTH_PX, periodic=PERIODIC)
        for x in (solid, ~solid)
    )
    size = 2 * LENGTH_PX + 1
    near = ndimage.maximum_filter(violations.astype(int), size, mode="wrap") > 0
    return ~near[SPACING // 2 :: SPACING, SPACING // 2 :: SPACING]


class FabricationConstraints:
    """Levelset length scale and curvature constraints of invrs-opt, linearised."""

    def __init__(self, params: core.Params) -> None:
        """Initializes the constraints for the density metadata in `params`."""
        levelset_memory.apply()
        parameterization = gaussian_levelset.gaussian_levelset(smoothing_factor=1)
        density = params[core.DENSITY]
        metadata = gaussian_levelset.GaussianLevelsetMetadata(
            length_scale_spacing_factor=LENGTH_PX / SPACING,
            length_scale_fwhm_factor=1.0,
            smoothing_factor=1,
            density_shape=density.shape,
            density_metadata=base.Density2DMetadata.from_density(density),
        )

        def values(amplitude: jnp.ndarray) -> jnp.ndarray:
            latents = gaussian_levelset.GaussianLevelsetLatents(amplitude=amplitude)
            levelset_params = gaussian_levelset.GaussianLevelsetParams(
                latents=latents, metadata=metadata
            )
            constraints = parameterization.constraints(levelset_params, pad_pixels=3)
            # Crop the padding, where derivatives are one-sided. Undo the normalisation,
            # and drop the constraint for fixed pixels.
            return constraints[3:-3, 3:-3, :2] * LENGTH_PX**2

        self._values = jax.jit(values)
        self._rows = jax.jit(
            lambda x, index: jax.jacrev(lambda y: values(y).flatten()[index])(x)
        )

    def linearise(self, amplitude: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
        """Return the largest constraint values, at most one per tile, and gradients."""
        x = jnp.asarray(amplitude, jnp.zeros(()).dtype)
        values = onp.nan_to_num(onp.asarray(self._values(x), float), nan=-1.0)
        index = onp.arange(values.size).reshape(values.shape)
        tiles = SIZE // CONSTRAINT_TILE
        shape = (tiles, CONSTRAINT_TILE, tiles, CONSTRAINT_TILE, 2)
        order = (0, 2, 4, 1, 3)
        flat_shape = (-1, CONSTRAINT_TILE**2)
        values = values.reshape(shape).transpose(order).reshape(flat_shape)
        index = index.reshape(shape).transpose(order).reshape(flat_shape)
        top = onp.argsort(-values.max(axis=1))[:NUM_CONSTRAINTS]
        column = values[top].argmax(axis=1)
        rows = onp.asarray(self._rows(x, jnp.asarray(index[top, column])), float)
        return values[top, column], onp.nan_to_num(rows).reshape(len(top), -1)


# -----------------------------------------------------------------------------
# Linear model, linear program and rounding.
# -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Design:
    """A levelset design; `efficiency` is simulated, or predicted for a candidate."""

    amplitude: onp.ndarray
    offset: onp.ndarray
    thickness: float
    solid: onp.ndarray
    efficiency: onp.ndarray
    length: int = 0

    @property
    def merit(self) -> float:
        """Return the penalised metric."""
        return merit_of(metric_of(self.efficiency), self.length)


@dataclasses.dataclass(frozen=True)
class LinearModel:
    """First-order model of the efficiencies and constraints around a `design`."""

    design: Design
    by_pixel: onp.ndarray
    by_thickness: onp.ndarray
    constraints: onp.ndarray
    constraint_rows: onp.ndarray

    def predict(self, solid: onp.ndarray, thickness: float) -> onp.ndarray:
        """Return efficiencies for the pixels that actually flip."""
        flips = solid.astype(float) - self.design.solid
        change = self.by_pixel.reshape(NUM_ORDERS, -1) @ flips.flatten()
        change = change + self.by_thickness * (thickness - self.design.thickness)
        return onp.maximum(self.design.efficiency + change, 1e-9)

    def corrected(self, tried: Design) -> "LinearModel":
        """Return a model that is exact for a simulated design (a Broyden update)."""
        flips = tried.solid.astype(float) - self.design.solid
        error = tried.efficiency - self.predict(tried.solid, tried.thickness)
        update = error[:, None, None] * flips / max(onp.sum(flips**2), 1.0)
        return dataclasses.replace(self, by_pixel=self.by_pixel + update)

    def solve(
        self, radius: float, free: onp.ndarray, uniformity_error: float
    ) -> tuple[float, onp.ndarray, float] | None:
        """Maximise the total efficiency for a limit on the uniformity error.

        Args:
            radius: Trust radius in pixels.
            free: Mask of the control points that may change.
            uniformity_error: The largest allowed uniformity error.

        Returns:
            The predicted metric less the constraint penalty, the change of the
            amplitudes and the change of the thickness; or `None` if infeasible.
        """
        unit, unit_t = radius / REACH, radius * THICKNESS_PER_PX
        weight = interface_weight(levelset(self.design.amplitude) + self.design.offset)
        by_amplitude = KERNEL.T @ (self.by_pixel * weight) @ KERNEL
        rows = onp.column_stack(
            [by_amplitude.reshape(NUM_ORDERS, -1) * unit, self.by_thickness * unit_t]
        )
        # Efficiencies relative to a perfect splitter, so that coefficients are O(1).
        rows, start = rows * NUM_ORDERS, self.design.efficiency * NUM_ORDERS
        limits = self.constraint_rows * unit
        num, num_c = rows.shape[1], len(limits)
        ratio = (1 + uniformity_error) / (1 - uniformity_error)
        ones, zeros = onp.ones((NUM_ORDERS, 1)), onp.zeros((NUM_ORDERS, num_c))
        # Variables: scaled step, lowest efficiency, and slack of the constraints.
        a_ub = onp.block(
            [
                [-rows, ones, zeros],
                [rows, -ratio * ones, zeros],
                [limits, onp.zeros((num_c, 2)), -onp.eye(num_c)],
            ]
        )
        # Existing violations may stay if the design is long enough, else must shrink.
        keep = 1.0 if self.design.length >= LENGTH_PX else 0.5
        allowed = onp.maximum(keep * self.constraints, 0.0) - self.constraints
        gain = rows.sum(axis=0) / NUM_ORDERS
        bound = onp.append(free.astype(float).flatten(), 1.0)
        lower, upper = -bound, bound.copy()
        room = (onp.asarray(THICKNESS_BOUNDS_UM) - self.design.thickness) / unit_t
        lower[-1], upper[-1] = max(-1.0, room[0]), min(1.0, room[1])
        result = optimize.linprog(
            c=onp.concatenate([-gain, [0.0], onp.full(num_c, CONSTRAINT_WEIGHT)]),
            A_ub=a_ub,
            b_ub=onp.concatenate([start, -start, allowed]),
            bounds=onp.column_stack(
                [
                    onp.concatenate([lower, onp.zeros(1 + num_c)]),
                    onp.concatenate([upper, onp.full(1 + num_c, onp.inf)]),
                ]
            ),
            method="highs",
            options={"time_limit": 30.0},
        )
        if result.x is None or not result.success:
            return None
        step = result.x[:num]
        penalty = CONSTRAINT_WEIGHT * float(result.x[num + 1 :].sum())
        score = metric_of((start + rows @ step) / NUM_ORDERS) - penalty
        return score, step[:-1].reshape(free.shape) * unit, float(step[-1] * unit_t)


def polish(model: LinearModel, tried: Design, bound: onp.ndarray, seed: int) -> Design:
    """Improve the rounding of a candidate by a local search on the linear model.

    The linear program moves edges by fractions of a pixel, but pixels flip as a whole.
    Changing one amplitude at a time restores the balance between the orders.
    """
    rng = onp.random.default_rng(seed)
    amplitude, solid, efficiency = tried.amplitude, tried.solid, tried.efficiency
    phi, score = levelset(amplitude) + tried.offset, metric_of(efficiency)
    free = onp.argwhere(bound > 0)
    for _ in range(POLISH_TRIALS if len(free) else 0):
        i, j = free[rng.integers(len(free))]
        old = amplitude[i, j] - model.design.amplitude[i, j]
        new = float(rng.uniform(-bound[i, j], bound[i, j]))
        new_phi = phi + (new - old) * onp.outer(KERNEL[:, i], KERNEL[:, j])
        new_solid = new_phi > 0
        rows, columns = onp.nonzero(new_solid != solid)
        if not len(rows):
            continue
        signs = onp.where(new_solid[rows, columns], 1.0, -1.0)
        new_efficiency = efficiency + model.by_pixel[:, rows, columns] @ signs
        if new_efficiency.min() > 0 and metric_of(new_efficiency) > score:
            amplitude = amplitude.copy()
            amplitude[i, j] = model.design.amplitude[i, j] + new
            phi, solid, efficiency = new_phi, new_solid, new_efficiency
            score = metric_of(efficiency)
    # Evaluate again, since the updates of `phi` accumulate rounding errors.
    return make_candidate(model, amplitude, tried.thickness)


def make_candidate(
    model: LinearModel, amplitude: onp.ndarray, thickness: float
) -> Design:
    """Return a design with predicted efficiencies, but without its length scale."""
    offset = model.design.offset
    solid = levelset(amplitude) + offset > 0
    efficiency = model.predict(solid, thickness)
    return Design(amplitude, offset, thickness, solid, efficiency)


def propose_for_radius(model: LinearModel, radius: float, seed: int) -> list[Design]:
    """Return candidates, freezing control points where the length scale is violated."""
    design, candidates = model.design, []
    free = onp.ones(design.amplitude.shape, bool)
    for _ in range(FREEZE_ROUNDS):
        best = None
        for factor in UNIFORMITY_FACTORS:
            error = 1 - metric_of(design.efficiency) / design.efficiency.sum()
            solution = model.solve(radius, free, min(factor * error, 0.999))
            # The best metric has one maximum as a function of the limit.
            if solution is None or (best is not None and solution[0] < best[0]):
                if factor < 1:
                    break
                continue
            best = solution
        if best is None:
            break
        _, change, change_t = best
        steps = [
            make_candidate(
                model,
                design.amplitude + fraction * change,
                design.thickness + fraction * change_t,
            )
            for fraction in STEP_FRACTIONS
        ]
        rounded = max(steps, key=lambda x: metric_of(x.efficiency))
        polished = polish(model, rounded, free * radius / REACH, seed)
        candidate = dataclasses.replace(polished, length=length_of(polished.solid))
        candidates.append(candidate)
        if candidate.length >= min(LENGTH_PX, design.length):
            break
        free = free & away_from_violations(candidate.solid)
    return candidates


# -----------------------------------------------------------------------------
# Optimisation loop.
# -----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of a run, which must not change when it is resumed."""

    init: str
    num_terms: int
    radius: float
    min_radius: float
    max_radius: float


class Run:
    """An optimisation with its files, which can be resumed after an interruption."""

    def __init__(self, settings: Settings, out: pathlib.Path, chunk: int) -> None:
        """Initializes the run, continuing from the log in `out` if there is one."""
        self.settings, self.out = settings, out
        self.simulator = Simulator(core.make_challenge(settings.num_terms), chunk=chunk)
        self.constraints = FabricationConstraints(self.simulator.template)
        self.history: list[dict[str, Any]] = []
        self.best: dict[str, dict[str, Any]] = {}
        self.start, self.radius = time.time(), settings.radius
        self.model: LinearModel | None = None
        log_path = out / "log.json"
        if log_path.exists():
            self._resume(json.loads(log_path.read_text()))
        else:
            self._initialise()

    def _resume(self, log: dict[str, Any]) -> None:
        if log["settings"] != dataclasses.asdict(self.settings):
            raise SystemExit(f"{self.out} has a run with settings {log['settings']}")
        self.history, self.best = log["history"], log["best"]
        self.start -= self.history[-1]["seconds"]
        state = log["state"]
        self.radius = state["radius"]
        amplitude, offset = onp.asarray(state["amplitude"]), onp.zeros((SIZE, SIZE))
        for i, j, value in state["offset"]:
            offset[i, j] = value
        self.design = Design(
            amplitude=amplitude,
            offset=offset,
            thickness=state["thickness"],
            solid=levelset(amplitude) + offset > 0,
            efficiency=onp.asarray(state["efficiency"]),
            length=state["length"],
        )

    def _initialise(self) -> None:
        params = core.load_params(pathlib.Path(self.settings.init))
        binary = core.binarize(params)[core.DENSITY]
        solid = onp.asarray(binary.array) == binary.upper_bound
        if solid.shape != (SIZE, SIZE):
            raise ValueError(
                f"Expected a {SIZE} x {SIZE} design, but got {solid.shape}"
            )
        thickness = float(params[core.THICKNESS_GRATING].array)
        amplitude = fit_amplitude(solid)
        offset = fit_offset(solid, amplitude)
        design = Design(amplitude, offset, thickness, solid, onp.ones(NUM_ORDERS))
        self.design = self._simulate(design)
        corrected = int(onp.count_nonzero(offset))
        self._record(0, "init", self.design, corrected_pixels=corrected)
        self._save()

    def _simulate(self, design: Design) -> Design:
        """Return `design` with its true efficiencies and length scale."""
        efficiency = self.simulator.efficiencies(design.solid, design.thickness)
        length = length_of(design.solid)
        return dataclasses.replace(design, efficiency=efficiency, length=length)

    def _record(self, iteration: int, kind: str, design: Design, **extra: Any) -> None:
        """Log a simulated design, print it, and save it if it is the best so far."""
        metric, total = metric_of(design.efficiency), float(design.efficiency.sum())
        memory = jax.devices()[0].memory_stats() or {}
        entry = {
            "iteration": iteration,
            "kind": kind,
            "metric": metric,
            "total_efficiency": total,
            "uniformity_error": 1 - metric / total,
            "length_scale_px": design.length,
            "thickness_um": design.thickness,
            "radius_px": self.radius,
            "seconds": time.time() - self.start,
            "peak_memory_gb": memory.get("peak_bytes_in_use", 0) / 1e9,
            **extra,
        }
        self.history = [*self.history, entry]
        for name, allowed in (("feasible", design.length >= LENGTH_PX), ("any", True)):
            if allowed and metric > self.best.get(name, {"metric": -1.0})["metric"]:
                self.best = {**self.best, name: entry}
                params = self.simulator.params(design.solid, design.thickness)
                core.save_params(self.out / f"best_{name}.json", params)
        text = [
            f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in entry.items()
        ]
        print(" ".join(text), flush=True)

    def _save(self) -> None:
        """Write the log, replacing the old one only when the new one is complete."""
        state = {
            "amplitude": self.design.amplitude.tolist(),
            "offset": [
                [int(i), int(j), float(self.design.offset[i, j])]
                for i, j in onp.argwhere(self.design.offset)
            ],
            "thickness": self.design.thickness,
            "efficiency": self.design.efficiency.tolist(),
            "length": self.design.length,
            "radius": self.radius,
        }
        log = {
            "settings": dataclasses.asdict(self.settings),
            "best": self.best,
            "history": self.history,
            "state": state,
        }
        temporary = self.out / "log.json.tmp"
        temporary.write_text(json.dumps(log, indent=1))
        temporary.replace(self.out / "log.json")

    def _make_model(self) -> LinearModel:
        design = self.design
        _, by_pixel, by_thickness = self.simulator.jacobian(
            design.solid, design.thickness
        )
        values, rows = self.constraints.linearise(design.amplitude)
        by_pixel = two_sided_average(by_pixel, design.solid)
        return LinearModel(design, by_pixel, by_thickness, values, rows)

    def step(self, iteration: int) -> None:
        """Do one iteration, and update the trust radius."""
        if self.model is None:
            self.model = self._make_model()
        candidates = [
            candidate
            for radius in (self.radius, self.radius / 2)
            for candidate in propose_for_radius(self.model, radius, seed=iteration)
        ]
        old = self.design
        tried = max(candidates, key=lambda x: x.merit, default=old)
        expected = tried.merit - old.merit
        if expected <= MIN_GAIN:
            # The model sees no improvement, so that a simulation would be wasted.
            self.radius /= 2
            self._record(iteration, "no_step", old, accepted=False)
            self._save()
            return
        new = self._simulate(tried)
        gain = new.merit - old.merit
        accepted = gain > MIN_GAIN
        predicted, flips = metric_of(tried.efficiency), int(
            (new.solid != old.solid).sum()
        )
        self._record(
            iteration, "step", new, predicted=predicted, flips=flips, accepted=accepted
        )
        if gain < 0.25 * expected:
            self.radius /= 2
        elif gain > 0.7 * expected:
            self.radius = min(1.5 * self.radius, self.settings.max_radius)
        if accepted:
            self.design, self.model = new, None
        else:
            self.model = self.model.corrected(new)
        self._save()

    def run(self, iterations: int, max_seconds: float) -> None:
        """Iterate until a limit is reached, or until the trust region has collapsed."""
        begin, longest = time.time(), 0.0
        for iteration in range(self.history[-1]["iteration"] + 1, iterations + 1):
            start = time.time()
            if start - begin + longest > max_seconds:
                print("Stopped: no time for another iteration", flush=True)
                return
            if self.radius < self.settings.min_radius:
                print("Stopped: the trust region has collapsed", flush=True)
                return
            self.step(iteration)
            longest = max(longest, time.time() - start)


def main() -> None:
    """Runs or resumes a refinement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--num-terms", type=int, default=core.DEFAULT_NUM_TERMS)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--radius", type=float, default=0.3, help="In pixels.")
    parser.add_argument("--min-radius", type=float, default=0.02)
    parser.add_argument("--max-radius", type=float, default=2.0)
    parser.add_argument("--chunk", type=int, default=7, help="Orders per batch.")
    args = parser.parse_args()
    settings = Settings(
        init=str(args.init),
        num_terms=args.num_terms,
        radius=args.radius,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    Run(settings, args.out, args.chunk).run(args.iterations, args.max_seconds)


if __name__ == "__main__":
    main()
