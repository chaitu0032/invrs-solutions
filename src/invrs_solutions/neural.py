"""Neural reparameterisation of ceviche designs, after Hoyer et al. 2019 (arXiv 1909.04240).

A small convolutional network with a fixed random input produces a latent image, and Adam
trains its weights. The `direct` model holds the latent image itself instead. Everything
after the latent image is shared, so the two models differ in the parameterisation only:

    latent -> tanh -> symmetries -> conic filter -> field -> projection -> density

The first part of a run simulates continuous densities with rising projection strength. To
control feature sizes it uses either a penalty, which is zero only if the thresholded field
is made of brush touches, or eroded and dilated copies of the design, which are simulated
too. The last part simulates only feasible binary designs, built from the field by
`generator.FeasibleGenerator`, with straight-through gradients. The best of these is the
result, so its eval metric needs no further thresholding.

`--steps` counts simulated designs, so runs with equal `--steps` cost the same.

uv run python -m invrs_solutions.neural <challenge> --model network --steps 200
"""

import argparse
import contextlib
import dataclasses
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from invrs_solutions import run as harness  # Imported first, as it caps the number of threads.

import cv2  # isort: skip
import jax  # isort: skip
import jax.numpy as jnp  # isort: skip
import numpy as np  # isort: skip
import optax  # isort: skip
from totypes import types  # isort: skip

from invrs_solutions import (
    challenges,
    designs,
    fdfd_solver,
    generator,
    locking,
    objective,
    records,
)

PyTree = Any

NETWORK = "network"
DIRECT = "direct"
MODELS = (NETWORK, DIRECT)
DEFAULT_LEARNING_RATES = {NETWORK: 0.003, DIRECT: 0.03}

PENALTY = "penalty"
ROBUST = "robust"
NO_CONTROL = "none"
CONTROLS = (PENALTY, ROBUST, NO_CONTROL)
# Field offsets of the nominal, eroded and dilated designs: thresholds of 0.5, 0.75 and 0.25.
# With a conic filter as wide as the brush, these give the length scale of the brush.
ROBUST_SHIFTS = (0.0, -0.5, 0.5)

FEASIBLE_STAGE = "feasible"
FEASIBLE_BETA = 4.0  # Strength of the projection used for straight-through gradients.
OPTIMIZER_THREADS = 2

# Network sizes. The coarsest layer has about `BASE_SIZE` pixels along the shorter side.
BASE_SIZE = 8
INPUT_SIZE = 32
MAX_CHANNELS = 64
MIN_CHANNELS = 16
KERNEL_SIZE = 5
DTYPE = jnp.float32
INITIAL_FIELD_STD = 0.1
FIT_STEPS = 500
FIT_LEARNING_RATE = 0.01
FIT_LIMIT = 0.9  # Starting designs are scaled to this, as `arctanh(1)` is infinite.
SELECTION_FRACTION = 0.25  # Final share of the continuous stage from which the best is kept.


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of one optimisation. `brush_size` is in pixels of the optimisation grid."""

    steps: int
    brush_size: int
    model: str = NETWORK
    control: str = PENALTY
    seed: int = 0
    num_designs: int = 1
    learning_rate: float | None = None  # `None` selects the default of the model.
    beta_start: float = 4.0
    beta_end: float = 64.0
    penalty: float = 1.0
    feasible_fraction: float = 0.4
    feasible_rate_scale: float = 0.3
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"Unknown model {self.model!r}; expected one of {MODELS}.")
        if self.control not in CONTROLS:
            raise ValueError(f"Unknown control {self.control!r}; expected one of {CONTROLS}.")
        for name in ("steps", "brush_size", "num_designs"):
            if getattr(self, name) < 1:
                raise ValueError(f"`{name}` must be at least 1, got {getattr(self, name)}.")
        for name in ("beta_start", "beta_end", "temperature", "feasible_rate_scale"):
            if not getattr(self, name) > 0:
                raise ValueError(f"`{name}` must be positive, got {getattr(self, name)}.")
        if self.penalty < 0 or not 0 <= self.feasible_fraction <= 1:
            raise ValueError("`penalty` must not be negative, nor `feasible_fraction` outside 0-1.")
        if self.feasible_steps < 1:
            raise ValueError("At least one step must simulate a feasible design.")

    @property
    def rate(self) -> float:
        if self.learning_rate is None:
            return DEFAULT_LEARNING_RATES[self.model]
        return self.learning_rate

    @property
    def feasible_steps(self) -> int:
        return round(self.steps * self.feasible_fraction)

    @property
    def shifts(self) -> tuple[float, ...]:
        return ROBUST_SHIFTS if self.control == ROBUST else ROBUST_SHIFTS[:1]

    @property
    def label(self) -> str:
        suffix = f"_x{self.num_designs}" if self.num_designs > 1 else ""
        return f"neural_{self.model}_{self.control}{suffix}"


@dataclasses.dataclass(frozen=True)
class Step:
    """The outcome of simulating one design."""

    step: int
    stage: str
    loss: float
    eval_metric: float
    seconds: float
    design: int
    shift: float
    beta: float
    violation: float  # Length-scale penalty, before weighting.
    changed: int  # Pixels in which a feasible design differs from the thresholded field.


@dataclasses.dataclass(frozen=True)
class Result:
    solid: np.ndarray  # The best feasible design by eval metric.
    field: np.ndarray  # The field that produced it.
    history: list[Step]


# ---------------------------------------------------------------------------------------
# Models: functions from trainable variables to a batch of latent images.
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Model:
    """A parameterisation of `num_designs` latent images.

    `apply(variables, active)` returns the latents of the designs numbered in `active`.
    """

    variables: PyTree
    apply: Callable[[PyTree, jnp.ndarray], jnp.ndarray]


def make_direct(shape: tuple[int, int], num_designs: int, key: jax.Array) -> Model:
    """Return a model whose variables are the latent images."""
    latents = jax.random.normal(key, (num_designs, *shape), DTYPE)
    return Model(latents, lambda variables, active: variables[active])


def make_network(shape: tuple[int, int], num_designs: int, key: jax.Array) -> Model:
    """Return a network which upsamples a dense layer to `shape`.

    Every design has its own fixed random input, and all share the trainable weights.
    """
    levels = max(1, round(math.log2(min(shape) / BASE_SIZE)))
    base = tuple(math.ceil(n / 2**levels) for n in shape)
    channels = [max(MIN_CHANNELS, MAX_CHANNELS >> i) for i in range(levels)] + [1]
    keys = jax.random.split(key, levels + 2)
    inputs = jax.random.normal(keys[0], (num_designs, INPUT_SIZE), DTYPE)
    dense = jax.random.normal(keys[1], (INPUT_SIZE, channels[0], *base), DTYPE)
    layers = [
        {
            "kernel": _initial_kernel(keys[2 + i], channels[i], channels[i + 1]),
            "offset": jnp.zeros((channels[i + 1], *(n * 2 ** (i + 1) for n in base)), DTYPE),
        }
        for i in range(levels)
    ]

    def apply(variables: PyTree, active: jnp.ndarray) -> jnp.ndarray:
        x = jnp.tensordot(inputs[active], variables["dense"], axes=1) / math.sqrt(INPUT_SIZE)
        for layer in variables["layers"]:
            batch, depth, rows, columns = x.shape
            x = jax.image.resize(jnp.tanh(x), (batch, depth, 2 * rows, 2 * columns), "bilinear")
            x = _convolve(_normalize(x), layer["kernel"]) + layer["offset"]
        return x[:, 0, : shape[0], : shape[1]]

    return Model({"dense": dense, "layers": layers}, apply)


def _initial_kernel(key: jax.Array, num_in: int, num_out: int) -> jnp.ndarray:
    shape = (num_out, num_in, KERNEL_SIZE, KERNEL_SIZE)
    return jax.random.normal(key, shape, DTYPE) / math.sqrt(num_in * KERNEL_SIZE**2)


def _convolve(x: jnp.ndarray, kernel: jnp.ndarray) -> jnp.ndarray:
    margin = ((0, 0), (0, 0)) + ((KERNEL_SIZE // 2,) * 2,) * 2
    padded = jnp.pad(x, margin, mode="edge")
    return jax.lax.conv_general_dilated(padded, kernel, (1, 1), "VALID")


def _normalize(x: jnp.ndarray) -> jnp.ndarray:
    centered = x - x.mean(axis=(2, 3), keepdims=True)
    return centered / jnp.sqrt((centered**2).mean(axis=(2, 3), keepdims=True) + 1e-5)


def make_model(
    settings: Settings, shape: tuple[int, int], smooth: Callable[[jnp.ndarray], jnp.ndarray]
) -> Model:
    """Return the model, scaled so both kinds start with fields of the same strength."""
    make = make_network if settings.model == NETWORK else make_direct
    model = make(shape, settings.num_designs, jax.random.PRNGKey(settings.seed))
    latents = model.apply(model.variables, jnp.arange(settings.num_designs))
    small = 1e-2  # The response of the field to a small latent is linear.
    baseline = smooth(jnp.zeros(shape, DTYPE))
    responses = jax.vmap(lambda latent: smooth(small * latent) - baseline)(latents) / small
    scale = INITIAL_FIELD_STD / float(jnp.std(responses))
    return Model(model.variables, lambda variables, active: scale * model.apply(variables, active))


def fit(model: Model, target: jnp.ndarray, steps: int = FIT_STEPS) -> tuple[Model, float]:
    """Return `model` trained to output `target` for its first design, and the RMS error."""
    active = jnp.arange(1)
    adam = optax.adam(FIT_LEARNING_RATE)

    def error(variables: PyTree) -> jnp.ndarray:
        return jnp.mean((jnp.tanh(model.apply(variables, active)) - jnp.tanh(target)) ** 2)

    @jax.jit
    def train(variables: PyTree) -> PyTree:
        def body(_: int, carry: Any) -> Any:
            variables, state = carry
            updates, state = adam.update(jax.grad(error)(variables), state)
            return optax.apply_updates(variables, updates), state

        return jax.lax.fori_loop(0, steps, body, (variables, adam.init(variables)))[0]

    variables = train(model.variables)
    return Model(variables, model.apply), math.sqrt(float(error(variables)))


# ---------------------------------------------------------------------------------------
# From latent images to designs.
# ---------------------------------------------------------------------------------------


def make_smooth(density: Any, radius: int) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Return the map from one latent image to a field between -1 and 1.

    The filter is conic with the given radius. Fixed pixels enter it as -1 or 1 and extend
    beyond the border, as the waveguides and cladding do.
    """
    solid, void = _fixed(density)
    solid_pad, void_pad = (np.pad(mask, radius, mode="edge") for mask in (solid, void))
    offsets = np.arange(-radius, radius + 1)
    distance = np.hypot(offsets[:, np.newaxis], offsets[np.newaxis, :])
    weights = np.maximum(0.0, 1 - distance / radius)
    kernel = jnp.asarray(weights / weights.sum(), DTYPE)[jnp.newaxis, jnp.newaxis]

    def smooth(latent: jnp.ndarray) -> jnp.ndarray:
        image = dataclasses.replace(density, array=jnp.tanh(latent))
        padded = jnp.pad(types.symmetrize_density(image).array, radius, mode="edge")
        padded = jnp.where(solid_pad, 1.0, jnp.where(void_pad, -1.0, padded)).astype(DTYPE)
        batch = padded[jnp.newaxis, jnp.newaxis]
        field = jax.lax.conv_general_dilated(batch, kernel, (1, 1), "VALID")[0, 0]
        return jnp.where(solid, 1.0, jnp.where(void, -1.0, field)).astype(DTYPE)

    return smooth


def make_project(density: Any) -> Callable[[jnp.ndarray, Any, Any], jnp.ndarray]:
    """Return the map from a field to a density array; a positive shift dilates solids."""
    solid, void = _fixed(density)
    low, high = density.lower_bound, density.upper_bound

    def project(field: jnp.ndarray, beta: Any, shift: Any) -> jnp.ndarray:
        values = jnp.clip(jnp.tanh(beta * (field + shift)) / jnp.tanh(beta), -1.0, 1.0)
        array = low + (high - low) * (1 + values) / 2
        array = jnp.where(solid, high, jnp.where(void, low, array))
        return array.astype(density.array.dtype)

    return project


def make_violation(density: Any, brush: np.ndarray) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Return a function giving the length-scale violation of each pixel of a field.

    A solid pixel of the thresholded field complies if a brush touch covers it which lies
    in the solid, that is if the morphological opening of the field is positive there. The
    violation is the smaller of two changes: of the pixel to void, or of the best touch to
    solid. Void pixels are treated alike. The result is zero everywhere if and only if
    all solid and void pixels of the thresholded field are covered by valid touches.
    """
    size = brush.shape[0]
    pad = size - 1
    rows, columns = density.shape
    fixed = np.logical_or(*_fixed(density))
    inside = np.pad(np.ones(density.shape, bool), pad)
    # Touches may do anything beyond border pixels that are not fixed.
    anything = ~inside & ~np.pad(fixed, pad, mode="edge")
    offsets = [(int(i), int(j)) for i, j in np.argwhere(brush)]

    def one_kind(field: jnp.ndarray) -> jnp.ndarray:
        padded = jnp.where(anything, 1.0, jnp.pad(field, pad, mode="edge"))
        touches = jnp.stack(
            [padded[i : i + rows + pad, j : j + columns + pad] for i, j in offsets]
        ).min(axis=0)
        opened = jnp.stack(
            [touches[pad - i : pad - i + rows, pad - j : pad - j + columns] for i, j in offsets]
        ).max(axis=0)
        return jnp.minimum(jax.nn.relu(field), jax.nn.relu(-opened))

    return lambda field: one_kind(field) + one_kind(-field)


def _fixed(density: Any) -> tuple[np.ndarray, np.ndarray]:
    masks = (density.fixed_solid, density.fixed_void)
    solid, void = (np.zeros(density.shape, bool) if m is None else np.asarray(m) for m in masks)
    return solid, void


# ---------------------------------------------------------------------------------------
# The optimiser.
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Functions:
    """Compiled functions for one problem."""

    fields: Callable[..., jnp.ndarray]  # (variables, active)
    project: Callable[..., jnp.ndarray]  # (field, beta, shift)
    pull_back: Callable[..., jnp.ndarray]  # (field, beta, shift, density gradient)
    violation: Callable[..., tuple[jnp.ndarray, jnp.ndarray]]  # (field), with gradient
    update: Callable[..., tuple[PyTree, Any]]  # (variables, state, active, gradient, scale)


def _make_functions(
    density: Any, settings: Settings, model: Model, smooth: Callable, adam: Any
) -> _Functions:
    project = make_project(density)
    brush = generator.make_brush(generator.CIRCLE, settings.brush_size)
    violation = make_violation(density, brush)

    def fields(variables: PyTree, active: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(smooth)(model.apply(variables, active))

    def pull_back(field: Any, beta: Any, shift: Any, density_grad: Any) -> jnp.ndarray:
        array, vjp = jax.vjp(lambda f: project(f, beta, shift), field)
        return vjp(density_grad.astype(array.dtype))[0]

    def total_violation(field: jnp.ndarray) -> jnp.ndarray:
        return violation(field).sum() / brush.sum()  # Roughly the number of bad touches.

    def update(variables: PyTree, state: Any, active: Any, field_grad: Any, scale: Any) -> Any:
        batch, vjp = jax.vjp(lambda v: fields(v, active), variables)
        (grad,) = vjp(field_grad.astype(batch.dtype))
        updates, state = adam.update(grad, state)
        updates = jax.tree_util.tree_map(lambda u: (u * scale).astype(u.dtype), updates)
        return optax.apply_updates(variables, updates), state

    return _Functions(
        fields=jax.jit(fields),
        project=jax.jit(project),
        pull_back=jax.jit(pull_back),
        violation=jax.jit(jax.value_and_grad(total_violation)),
        update=jax.jit(update),
    )


class _Simulator:
    """Simulates density arrays, and records and reports every simulation."""

    def __init__(self, value_and_grad: Any, density: Any, log: Callable[[str], None]) -> None:
        self._value_and_grad = value_and_grad
        self._density = density
        self._log = log
        self.history: list[Step] = []

    def __call__(self, array: Any, stage: str, **details: Any) -> tuple[float, float, jnp.ndarray]:
        """Return the log of the loss, the eval metric, and the gradient of the log."""
        start = time.perf_counter()
        params = designs.with_array(self._density, array)
        (loss, metric), grad = self._value_and_grad(params)
        loss, metric, gradient = float(loss), float(metric), jnp.asarray(grad.array)
        if not (np.isfinite(loss) and np.isfinite(metric) and loss > 0):
            raise FloatingPointError(f"Simulation gave loss {loss} and eval metric {metric}.")
        seconds = time.perf_counter() - start
        step = Step(len(self.history), stage, loss, metric, seconds, **details)
        self.history = [*self.history, step]
        self._log(
            f"{step.step:4d} {stage:10s} design={step.design} shift={step.shift:+.1f} "
            f"beta={step.beta:.1f} loss={loss:.5g} eval={metric:+.4f} "
            f"violation={step.violation:.3f} changed={step.changed} {seconds:.1f}s"
        )
        return math.log(loss), metric, gradient / loss


def optimize(
    value_and_grad: Callable[[Any], tuple[tuple[Any, Any], Any]],
    density: Any,
    settings: Settings,
    start_from: np.ndarray | None = None,
    log: Callable[[str], None] = lambda line: None,
) -> Result:
    """Optimise `density` and return its best feasible design by eval metric.

    Args:
        value_and_grad: Returns `((loss, eval_metric), gradient)` for a density.
        density: A `totypes` density giving the shape, bounds, fixed pixels and symmetries.
        settings: Settings of the optimisation.
        start_from: Optional density array to start from, on the grid of `density`.
        log: Called with a line of text for each simulation.
    """
    if len(density.shape) != 2 or any(density.periodic):
        raise ValueError("Only two-dimensional densities that are not periodic are supported.")
    build = generator.FeasibleGenerator(
        density.shape,
        generator.make_brush(generator.CIRCLE, settings.brush_size),
        density.fixed_solid,
        density.fixed_void,
        tuple(density.symmetries),
    )
    smooth = make_smooth(density, settings.brush_size)
    model = make_model(settings, density.shape, smooth)
    if start_from is not None:
        model, error = fit_to_density(model, density, start_from, settings)
        log(f"fitted the starting design with an RMS error of {error:.3f}")
    adam = optax.adam(settings.rate)
    functions = _make_functions(density, settings, model, smooth, adam)
    simulator = _Simulator(value_and_grad, density, log)

    variables, state, active = _continuous_stage(
        functions, simulator, settings, model.variables, adam.init(model.variables)
    )
    solid, field = _feasible_stage(functions, simulator, settings, build, variables, state, active)
    return Result(solid, field, simulator.history)


def fit_to_density(
    model: Model, density: Any, array: np.ndarray, settings: Settings
) -> tuple[Model, float]:
    """Return `model` producing the density `array`, and the RMS error of its latent."""
    middle = (density.upper_bound + density.lower_bound) / 2
    scaled = 2 * (jnp.asarray(array) - middle) / (density.upper_bound - density.lower_bound)
    target = jnp.arctanh(FIT_LIMIT * jnp.clip(scaled, -1, 1)).astype(DTYPE)
    if settings.num_designs != 1:
        raise ValueError("Only one design can be optimised from a starting design.")
    return fit(model, target)


def _continuous_stage(
    functions: _Functions, simulator: _Simulator, settings: Settings, variables: PyTree, state: Any
) -> tuple[PyTree, Any, jnp.ndarray]:
    """Optimise continuous designs; return the variables and the number of the best design.

    With several designs, the gradient favours the better ones, and only the best is kept
    once half of the simulations are used.
    """
    budget = settings.steps - settings.feasible_steps
    active = jnp.arange(settings.num_designs)
    weight = settings.penalty if settings.control == PENALTY else 0.0
    best, used = (float("inf"), variables, state), 0
    while used + len(active) * len(settings.shifts) <= budget:
        progress = used / budget
        beta = settings.beta_start * (settings.beta_end / settings.beta_start) ** progress
        fields = functions.fields(variables, active)
        outcomes = [
            _simulate_continuous(functions, simulator, settings.shifts, field, beta, int(design))
            for field, design in zip(fields, active, strict=True)
        ]
        values = np.asarray([value + weight * excess for value, excess, _, _ in outcomes])
        shares = np.asarray(jax.nn.softmax(-values / settings.temperature))
        gradient = jnp.stack(
            [
                share * (grad + weight * progress * excess_grad)
                for share, (_, _, grad, excess_grad) in zip(shares, outcomes, strict=True)
            ]
        )
        if progress >= 1 - SELECTION_FRACTION and values.min() < best[0]:
            best = (values.min(), variables, state)
        variables, state = functions.update(variables, state, active, gradient, 1.0)
        used += len(active) * len(settings.shifts)
        if len(active) > 1 and used >= budget / 2:
            active = active[jnp.asarray([int(values.argmin())])]
    if math.isfinite(best[0]):
        _, variables, state = best
    return variables, state, active[:1]


def _simulate_continuous(
    functions: _Functions,
    simulator: _Simulator,
    shifts: tuple[float, ...],
    field: jnp.ndarray,
    beta: float,
    design: int,
) -> tuple[float, float, jnp.ndarray, jnp.ndarray]:
    """Return the log of the mean loss over shifts, the violation, and their gradients."""
    violation, violation_grad = functions.violation(field)
    logs, grads = [], []
    for shift in shifts:
        array = functions.project(field, beta, shift)
        details = {
            "design": design,
            "shift": shift,
            "beta": beta,
            "violation": float(violation),
            "changed": 0,
        }
        value, _, grad = simulator(array, "continuous", **details)
        logs = [*logs, value]
        grads = [*grads, functions.pull_back(field, beta, shift, grad)]
    shares = np.asarray(jax.nn.softmax(jnp.asarray(logs)))
    gradient = sum(share * grad for share, grad in zip(shares, grads, strict=True))
    value = float(jax.nn.logsumexp(jnp.asarray(logs))) - math.log(len(logs))
    return value, float(violation), gradient, violation_grad


def _feasible_stage(
    functions: _Functions,
    simulator: _Simulator,
    settings: Settings,
    build: generator.FeasibleGenerator,
    variables: PyTree,
    state: Any,
    active: jnp.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimise feasible binary designs, and return the best with its field.

    The gradient is that of the binary design, pulled back through a soft projection.
    """
    weight = settings.penalty if settings.control == PENALTY else 0.0
    best = None
    previous, outcome, idle = None, None, 0
    while len(simulator.history) < settings.steps:
        field = functions.fields(variables, active)[0]
        solid = build(np.asarray(field, float))
        violation, violation_grad = functions.violation(field)
        if previous is None or (solid != previous).any():
            details = {"design": int(active[0]), "shift": 0.0, "beta": FEASIBLE_BETA}
            changed = int((solid != (np.asarray(field) > 0)).sum())
            array = functions.project(jnp.where(solid, 1.0, -1.0), np.inf, 0.0)
            outcome = simulator(
                array, FEASIBLE_STAGE, violation=float(violation), changed=changed, **details
            )
            idle = 0
        else:
            idle += 1  # The design is unchanged, so its simulation still holds.
        if idle > settings.steps:
            break
        previous = solid
        _, metric, grad = outcome
        if best is None or metric > best[0]:
            best = (metric, solid, np.asarray(field))
        gradient = functions.pull_back(field, FEASIBLE_BETA, 0.0, grad) + weight * violation_grad
        variables, state = functions.update(
            variables, state, active, gradient[jnp.newaxis], settings.feasible_rate_scale
        )
    _, solid, field = best
    return solid, field


# ---------------------------------------------------------------------------------------
# Running a challenge.
# ---------------------------------------------------------------------------------------


def default_brush_size(density: Any) -> int:
    """Return the length scale that the challenge asks for, in pixels."""
    return max(density.minimum_width, density.minimum_spacing)


def _on_grid(field: np.ndarray, fine: Any) -> Any:
    """Return `fine` holding a feasible design for `field`, made with its own brush."""
    resized = jax.image.resize(jnp.asarray(field, float), fine.shape, "linear")
    solid = generator.generate(
        np.asarray(resized),
        generator.make_brush(generator.CIRCLE, default_brush_size(fine)),
        fine.fixed_solid,
        fine.fixed_void,
        tuple(fine.symmetries),
    )
    return _with_solid(fine, solid)


def _with_solid(density: Any, solid: np.ndarray) -> Any:
    return designs.with_array(density, np.where(solid, density.upper_bound, density.lower_bound))


def run(
    challenge_name: str,
    settings: Settings | None = None,
    *,
    grid_nm: int | None = None,
    init_from: Path | None = None,
    results_dir: Path = harness.DEFAULT_RESULTS_DIR,
    **options: Any,
) -> records.Record:
    """Optimise a ceviche challenge, then save and return a record of the best design.

    Without `settings`, they are made from `options` and the challenge's length scale.
    """
    start = time.perf_counter()
    if not challenges.is_ceviche(challenge_name):
        raise ValueError(f"Only ceviche challenges are supported, got {challenge_name!r}.")
    cv2.setNumThreads(OPTIMIZER_THREADS)
    fdfd_solver.install()
    key = jax.random.PRNGKey(0)
    challenge = challenges.make(challenge_name, grid_nm)
    density = challenge.component.init(key)
    if not designs.is_density(density):
        raise ValueError(f"{challenge_name} does not have a single density as its parameters.")
    if settings is None:
        if options.get("brush_size") is None:
            options = {**options, "brush_size": default_brush_size(density)}
        settings = Settings(**options)
    start_from = None
    if init_from is not None:
        start_from = np.asarray(designs.load(init_from, like=density).array)
    value_and_grad = objective.make_value_and_grad(challenge, lambda params: params)
    result = optimize(
        value_and_grad, density, settings, start_from, log=lambda line: print(line, flush=True)
    )

    params = _with_solid(density, result.solid)
    if grid_nm is not None:
        challenge = challenges.make(challenge_name)
        params = _on_grid(result.field, challenge.component.init(key))
    evaluation = harness.evaluate(challenge, params)
    record = records.write(
        results_dir=results_dir,
        challenge_name=challenge_name,
        challenge=challenge,
        optimizer=settings.label,
        seed=settings.seed,
        grid_nm=grid_nm,
        init_from=init_from,
        history=result.history,
        params=params,
        evaluation=evaluation,
        runtime_s=time.perf_counter() - start,
    )
    run_dir = results_dir / challenge_name / record.run_id
    np.savez_compressed(run_dir / "field.npz", field=result.field.astype(np.float32))
    records.append_csv(run_dir / "settings.csv", [settings])
    return record


def main() -> None:
    names = [name for name in challenges.NAMES if challenges.is_ceviche(name)]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("challenge", choices=names)
    parser.add_argument("--steps", type=int, default=200, help="number of simulated designs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", choices=MODELS, default=NETWORK)
    parser.add_argument("--control", choices=CONTROLS, default=PENALTY)
    parser.add_argument("--num-designs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta-start", type=float, default=Settings.beta_start)
    parser.add_argument("--beta-end", type=float, default=Settings.beta_end)
    parser.add_argument("--penalty", type=float, default=Settings.penalty)
    parser.add_argument("--feasible-fraction", type=float, default=Settings.feasible_fraction)
    parser.add_argument("--feasible-rate-scale", type=float, default=Settings.feasible_rate_scale)
    parser.add_argument("--temperature", type=float, default=Settings.temperature)
    parser.add_argument("--brush-size", type=int, help="pixels of the grid used")
    parser.add_argument("--grid-nm", type=int, help="coarser grid for full ceviche challenges")
    parser.add_argument("--init-from", type=Path, help="npz file with a design of our own")
    parser.add_argument("--results-dir", type=Path, default=harness.DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="allow parallel runs; only for machines that are not shared",
    )
    options = vars(parser.parse_args())
    name, no_lock = options.pop("challenge"), options.pop("no_lock")
    jax.config.update("jax_enable_x64", True)  # The FDFD solver is 64-bit already.
    with contextlib.nullcontext() if no_lock else locking.simulation_lock():
        record = run(name, **options)
    print(record)


if __name__ == "__main__":
    main()
