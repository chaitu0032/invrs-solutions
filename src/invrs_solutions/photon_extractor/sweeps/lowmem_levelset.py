"""Level-set fine-tuning in megabytes, for sharpening a design that already works.

`invrs_opt.levelset_lbfgsb` evaluates every Gaussian at every sub-pixel in a scan and
stores that dense basis for the reverse pass: sub-pixels times control points, which
is tens of gigabytes at 560 x 560. Here the level set is a tensor-product cubic
B-spline, so two small one-dimensional matrices replace the dense basis.

The level set is in micrometres and positive in solid. Its topology is that of the
start: gaps can close and pieces can shrink away, but new holes rarely appear.
"""

import dataclasses
import json
import math
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import ndimage
from totypes import symmetry, types

from invrs_solutions.photon_extractor import guard, optimize, problem

STAGE_NAME = "lowmem_levelset"
SLOPE_FLOOR = 0.2
DISTANCE_CLIP_UM = 0.1


@dataclasses.dataclass(frozen=True)
class Options:
    """Settings of the level-set tuner; lengths are in micrometres.

    `value_and_grad` replaces the default simulation, for example with a faster one
    that has the same interface as `problem.value_and_grad_fn(challenge)`.
    """

    control_spacing_um: float = 0.025
    supersample: int = 2
    edge_width_px: float = 0.25
    learning_rate_um: float = 0.002
    final_rate_fraction: float = 0.1
    penalty_start: float = 0.5
    penalty_end: float = 20.0
    feature_margin_px: int = 1
    curvature_weight: float = 0.2
    value_and_grad: Callable[..., Any] | None = None


@dataclasses.dataclass(frozen=True)
class Geometry:
    """Fixed arrays that turn control values into a density on the full grid."""

    seed: types.Density2DArray
    basis: np.ndarray
    first: int
    count: int
    grid_um: float


def _cubic_spline(distance: np.ndarray) -> np.ndarray:
    """Evaluate the cardinal cubic B-spline at `distance` control spacings."""
    d = np.abs(distance)
    near = 2 / 3 - d**2 + d**3 / 2
    far = np.clip(2 - d, 0, None) ** 3 / 6
    return np.where(d < 1, near, far)


def _basis(count: int, grid_um: float, spacing_um: float, per_pixel: int) -> np.ndarray:
    """Return the matrix from centred control points to `per_pixel` samples a pixel."""
    samples = count * per_pixel
    positions = (np.arange(samples) + 0.5 - samples / 2) * grid_um / per_pixel
    half = math.ceil(count * grid_um / 2 / spacing_um) + 1
    controls = np.arange(-half, half + 1) * spacing_um
    offsets = (positions[:, np.newaxis] - controls[np.newaxis, :]) / spacing_um
    return _cubic_spline(offsets)


def make_geometry(challenge: Any, options: Options) -> Geometry:
    """Locate the design region and build its interpolation matrix."""
    seed = challenge.component.seed_density
    grid_um = challenge.component.spec.grid_spacing
    free = np.flatnonzero((~np.asarray(seed.fixed_void)).any(axis=1))
    first, count = int(free[0]), len(free)
    if not np.array_equal(free, np.arange(first, first + count)):
        raise ValueError("The design region must be one contiguous square.")
    basis = _basis(count, grid_um, options.control_spacing_um, options.supersample)
    return Geometry(seed, basis.astype(np.float32), first, count, grid_um)


def controls_from_design(
    start: types.Density2DArray, geometry: Geometry, options: Options
) -> jax.Array:
    """Fit control values to the signed distance of the binarised `start`."""
    if start.array.shape != geometry.seed.array.shape:
        raise ValueError(
            "The start must be on the challenge's grid; use problem.place."
        )
    window = slice(geometry.first, geometry.first + geometry.count)
    solid = np.asarray(start.array)[window, window] > 0.5
    if solid.all() or not solid.any():
        raise ValueError("The start has no edges, so there is no level set to tune.")
    inside = np.asarray(ndimage.distance_transform_edt(solid))
    outside = np.asarray(ndimage.distance_transform_edt(~solid))
    pixels = np.where(solid, inside - 0.5, 0.5 - outside)
    distance = np.clip(pixels * geometry.grid_um, -DISTANCE_CLIP_UM, DISTANCE_CLIP_UM)
    basis = _basis(geometry.count, geometry.grid_um, options.control_spacing_um, 1)
    inverse = np.linalg.pinv(basis)
    return jnp.asarray(inverse @ distance @ inverse.T, jnp.float32)


def _disc_offsets(diameter: int) -> tuple[tuple[int, int], ...]:
    """Return the pixels of the length-scale checker's circular brush."""
    centres = np.arange(diameter) + 0.5 - diameter / 2
    inside = centres[:, None] ** 2 + centres[None, :] ** 2 < (diameter / 2) ** 2
    return tuple((int(i), int(j)) for i, j in np.argwhere(inside))


def _opening(array: jax.Array, diameter: int) -> jax.Array:
    """Return the greyscale opening of `array` by a disc."""
    offsets = _disc_offsets(diameter)

    def shifted(x: jax.Array) -> jax.Array:
        rows, columns = (size - diameter + 1 for size in x.shape)
        return jnp.stack([x[i : i + rows, j : j + columns] for i, j in offsets])

    eroded = jnp.min(shifted(jnp.pad(array, diameter - 1, mode="edge")), axis=0)
    return jnp.max(shifted(eroded[::-1, ::-1]), axis=0)[::-1, ::-1]


def _phi_and_edges(
    controls: jax.Array, geometry: Geometry, options: Options
) -> tuple[jax.Array, jax.Array]:
    """Return sub-pixel solid fraction and curvature (per micrometre)."""
    basis = jnp.asarray(geometry.basis)
    symmetric = symmetry.symmetrize(controls, tuple(geometry.seed.symmetries))
    phi = basis @ symmetric @ basis.T
    step = geometry.grid_um / options.supersample
    slope_x = jnp.asarray(jnp.gradient(phi, step, axis=0))
    slope_y = jnp.asarray(jnp.gradient(phi, step, axis=1))
    slope = jnp.sqrt(slope_x**2 + slope_y**2 + SLOPE_FLOOR**2)
    # The floor would shrink distances where the slope is near one, so undo it there.
    distance = phi / slope * math.sqrt(1 + SLOPE_FLOOR**2)
    solid = jax.nn.sigmoid(distance / (options.edge_width_px * geometry.grid_um))
    curvature = jnp.asarray(jnp.gradient(slope_x / slope, step, axis=0)) + jnp.asarray(
        jnp.gradient(slope_y / slope, step, axis=1)
    )
    return solid, curvature


def density_and_penalty(
    controls: jax.Array, geometry: Geometry, options: Options
) -> tuple[jax.Array, jax.Array]:
    """Return the full-grid density and the fabrication penalty.

    The penalty is the area that a disc of the minimum feature size cannot paint, in
    solid and in void, in units of the disc's bounding square. An extra term
    discourages edges that curve more tightly than that disc.
    """
    fine, curvature = _phi_and_edges(controls, geometry, options)
    n, s = geometry.count, options.supersample
    region = fine.reshape(n, s, n, s).mean(axis=(1, 3))
    end = geometry.first + n
    full = jnp.zeros(geometry.seed.array.shape, jnp.float32)
    full = full.at[geometry.first : end, geometry.first : end].set(region)

    minimum = max(geometry.seed.minimum_width, geometry.seed.minimum_spacing)
    diameter = minimum + options.feature_margin_px
    # Pad by one brush, so that slivers against the region's edge are seen.
    padded = jnp.pad(region, diameter)
    unpainted = (padded - _opening(padded, diameter)) ** 2
    void = 1 - padded
    unpainted = unpainted + (void - _opening(void, diameter)) ** 2

    radius = minimum * geometry.grid_um / 2
    excess = jax.nn.relu(jnp.abs(curvature) * radius - 1) ** 2
    near_edge = 4 * fine * (1 - fine)
    bent = jnp.sum(jnp.minimum(excess, 1.0) * near_edge) / s**2
    penalty = (jnp.sum(unpainted) + options.curvature_weight * bent) / minimum**2
    return full, penalty


def _functions(geometry: Geometry, options: Options) -> tuple[Callable, Callable]:
    """Return jitted `forward(controls)` and `pullback(controls, grad, weight)`."""

    def forward(controls: jax.Array) -> tuple[jax.Array, jax.Array]:
        return density_and_penalty(controls, geometry, options)

    def linearised(controls: jax.Array, grad: jax.Array, weight: jax.Array) -> Any:
        density, penalty = forward(controls)
        return jnp.sum(density * grad) + weight * penalty

    return jax.jit(forward), jax.jit(jax.grad(linearised))


def _penalty_weight(step: int, steps: int, options: Options) -> float:
    """Raise the penalty weight geometrically from start to end."""
    progress = step / max(1, steps - 1)
    ratio = options.penalty_end / options.penalty_start
    return options.penalty_start * ratio**progress


def optimize_design(
    challenge: Any,
    start: types.Density2DArray,
    steps: int,
    time_budget_s: float = math.inf,
    log: Callable[[str], None] = print,
    **options: Any,
) -> optimize.RunResult:
    """Move the edges of `start` to improve the loss, keeping features at 50 nm.

    Keyword options are the fields of `Options`. The result's density is binary but
    for a grey edge about one pixel wide. The best step is chosen by loss plus the
    final penalty weight; check it with imageruler, since the penalty is a soft limit.
    """
    settings = Options(**options)
    geometry = make_geometry(challenge, settings)
    controls = controls_from_design(start, geometry, settings)
    forward, pullback = _functions(geometry, settings)
    simulate = settings.value_and_grad or problem.value_and_grad_fn(challenge)
    rate = optax.cosine_decay_schedule(
        settings.learning_rate_um, max(1, steps), settings.final_rate_fraction
    )
    # Gradients are scaled to a peak of one, so this epsilon keeps control points far
    # from any edge still instead of letting Adam amplify their tiny gradients.
    optimizer = optax.adam(rate, eps=1e-2)
    state = optimizer.init(controls)

    began = time.time()
    history: tuple[dict[str, Any], ...] = ()
    best, best_objective = start, math.inf

    def finish(reason: str) -> optimize.RunResult:
        return optimize.RunResult(best, history, time.time() - began, reason)

    for step in range(steps):
        array, penalty = forward(controls)
        params = dataclasses.replace(geometry.seed, array=array)
        (loss, metric), grad = simulate(params)
        objective = float(loss) + settings.penalty_end * float(penalty)
        if not math.isfinite(objective):
            return finish("nan")
        if objective < best_objective:
            best, best_objective = params, objective
        row = {
            "stage": STAGE_NAME,
            "step": step,
            "loss": float(loss),
            "eval_metric": float(metric),
            "elapsed_s": round(time.time() - began, 1),
            "penalty": float(penalty),
        }
        history = (*history, row)
        log(json.dumps(row))
        if time.time() - began > time_budget_s:
            return finish("time")
        if guard.memory_exceeded():
            return finish("memory")
        weight = _penalty_weight(step, steps, settings)
        slope = pullback(controls, jnp.real(grad.array), weight)
        peak = float(jnp.max(jnp.abs(slope)))
        if not math.isfinite(peak):
            return finish("nan")
        if peak == 0.0:
            return finish("stationary")
        updates, state = optimizer.update(slope / peak, state, controls)
        controls = optax.apply_updates(controls, updates)
    return finish("completed")
