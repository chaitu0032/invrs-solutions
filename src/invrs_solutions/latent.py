"""Optimisation of always-feasible designs through a latent array.

After Schubert et al. 2022 (arXiv 2201.12965), Secs. II.C-D. A latent array is smoothed
and squashed to a reward, from which `generator.FeasibleGenerator` builds the design to
simulate. Gradients skip the generator, using the reward as a straight-through estimate of
the design, and drive Adam on the latent.

The state is immutable and can be saved, so that runs can be stopped and continued.
"""

import dataclasses
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import ndimage
from totypes import symmetry

from invrs_solutions import generator

# Values from the paper. It gives a range of 2-8 for beta, held constant.
DEFAULT_BETAS = (4.0,)
DEFAULT_LEARNING_RATES = (0.01,)
ADAM_B1 = 0.667
ADAM_B2 = 0.9
# The paper does not state the scale of its random latent, nor its bias.
DEFAULT_LATENT_SCALE = 0.1
LATENT_MARGIN = 0.01
MAX_HALVINGS = 10
# Variations of an existing design from which the one that best survives is chosen.
TARGET_BLURS = (0.0, 1.0)  # Pixels.
TARGET_BIASES = (0.0, -0.1, 0.1, -0.2, 0.2)
CORE_WEIGHT = 3
_CORE = np.ones((3, 3), bool)
SHARPENING_PASSES = 1  # More passes amplify noise when the brush is small.


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of one optimisation.

    Attributes:
        seed: Seed of the random latent.
        brush: Name of the brush.
        brush_size: Width of the brush in pixels.
        betas: Steepness of the reward in each stage.
        learning_rates: Learning rate in each stage.
        stage_weights: Relative number of steps in each stage; equal if empty.
        patience: Steps without a new best design before rewinding to the best latent and
            multiplying the learning rate by `decay`. Zero never rewinds.
        decay: See `patience`.
        min_rate_factor: When rewinds would reduce the learning rate by more than this, it
            returns to its full value and the latent is disturbed by `kick` instead.
        kick: Standard deviation of the smooth noise added to the latent then.
        max_flip: Fraction of pixels that one step may change. Small changes of the latent
            occasionally give a very different design; a move doing so is halved, up to
            `MAX_HALVINGS` times, before simulating. The limit is reduced together with the
            learning rate. Zero sets no limit.
        latent_scale: Standard deviation of the random latent.
        init_amplitude: Size of the latent made from an existing design.
        init_noise: Standard deviation of noise added to such a latent.
    """

    seed: int = 0
    brush: str = generator.CIRCLE
    brush_size: int = 8
    betas: tuple[float, ...] = DEFAULT_BETAS
    learning_rates: tuple[float, ...] = DEFAULT_LEARNING_RATES
    stage_weights: tuple[float, ...] = ()
    patience: int = 0
    decay: float = 0.5
    min_rate_factor: float = 0.1
    kick: float = 0.0
    max_flip: float = 0.0
    latent_scale: float = DEFAULT_LATENT_SCALE
    init_amplitude: float = 0.25
    init_noise: float = 0.0

    def __post_init__(self) -> None:
        for name in ("betas", "learning_rates", "stage_weights"):
            values = tuple(float(value) for value in getattr(self, name))
            object.__setattr__(self, name, values)
            if not all(value > 0 for value in values):
                raise ValueError(f"`{name}` must be positive, got {values}.")
        if not self.betas or not self.learning_rates:
            raise ValueError("`betas` and `learning_rates` must not be empty.")
        lengths = {len(v) for v in (self.betas, self.learning_rates) if len(v) > 1}
        lengths |= {len(self.stage_weights)} if self.stage_weights else set()
        if len(lengths) > 1 or (self.stage_weights and self.num_stages not in lengths):
            raise ValueError("Stage settings must have equal lengths, or a single value.")
        for name in ("latent_scale", "init_amplitude"):
            if not getattr(self, name) > 0:
                raise ValueError(f"`{name}` must be positive, got {getattr(self, name)}.")
        for name in ("patience", "init_noise", "kick", "max_flip"):
            if getattr(self, name) < 0:
                raise ValueError(f"`{name}` must not be negative.")
        if not 0 < self.decay <= 1:
            raise ValueError(f"`decay` must be in (0, 1], got {self.decay}.")

    @property
    def num_stages(self) -> int:
        return max(len(self.betas), len(self.learning_rates))

    def stage(self, step: int, total_steps: int) -> tuple[int, float, float]:
        """Return the stage index, beta and learning rate at `step` of `total_steps`."""
        weights = np.asarray(self.stage_weights or (1.0,) * self.num_stages)
        ends = np.round(np.cumsum(weights) / weights.sum() * total_steps)
        index = min(int(np.searchsorted(ends, step, side="right")), self.num_stages - 1)
        beta = self.betas[index if len(self.betas) > 1 else 0]
        rate = self.learning_rates[index if len(self.learning_rates) > 1 else 0]
        return index, beta, rate


@dataclasses.dataclass(frozen=True)
class Step:
    """The outcome of one step. All values are for a feasible binary design."""

    step: int
    stage: str
    loss: float
    eval_metric: float
    seconds: float
    generator_seconds: float
    flipped: int  # Pixels that differ from the previous design.


@dataclasses.dataclass(frozen=True)
class Point:
    """A latent, with what is needed to continue from it.

    Attributes:
        latent: The latent.
        beta: The steepness with which its design was made.
        direction: The Adam update direction there, before the learning rate is applied.
        mean, variance, count: The Adam state after computing `direction`.
    """

    latent: np.ndarray
    beta: float
    direction: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    count: int


@dataclasses.dataclass(frozen=True)
class State:
    """Progress of an optimisation on one grid.

    Attributes:
        step: Steps done so far, including those on earlier grids.
        point: The last point evaluated; before the first step, the initial latent.
        best: The point with the highest eval metric on this grid, if any.
        best_metric: Its eval metric.
        rate_factor: Reduction of the learning rate by rewinds.
        waited: Steps since the best design was found or returned to.
        history: All steps, including those on earlier grids.
    """

    step: int
    point: Point
    best: Point | None = None
    best_metric: float = -np.inf
    rate_factor: float = 1.0
    waited: int = 0
    history: tuple[Step, ...] = ()


# Maps a density to `((loss, eval_metric), gradient)`.
ValueAndGrad = Callable[[Any], tuple[tuple[Any, Any], Any]]


class Optimizer:
    """Optimises one density with fixed settings and a fixed total number of steps."""

    def __init__(
        self,
        value_and_grad: ValueAndGrad,
        density: Any,
        settings: Settings,
        total_steps: int,
        label: str = "",
    ) -> None:
        """Prepare the optimisation; `label` is put before the stage in the history."""
        if any(density.periodic):
            raise ValueError("Periodic densities are not supported.")
        if total_steps < 1:
            raise ValueError(f"There must be at least 1 step, got {total_steps}.")
        self._value_and_grad = value_and_grad
        self._density = density
        self._settings = settings
        self._total_steps = total_steps
        self._label = label
        brush = generator.make_brush(settings.brush, settings.brush_size)
        symmetries = tuple(density.symmetries)
        self._generate = generator.FeasibleGenerator(
            density.shape, brush, density.fixed_solid, density.fixed_void, symmetries
        )
        self._smooth = make_smoothing(brush)

        def transform(latent: jnp.ndarray, beta: jnp.ndarray) -> jnp.ndarray:
            reward = jnp.tanh(beta * self._smooth(latent))
            for name in symmetries:
                reward = symmetry.SYMMETRY_FNS[name](reward)
            return reward

        adam = optax.scale_by_adam(b1=ADAM_B1, b2=ADAM_B2)
        # The design is the reward mapped from (-1, 1) to the density bounds. Fixed pixels
        # do not depend on the latent.
        slope = self._movable() * (density.upper_bound - density.lower_bound) / 2

        def find_direction(
            latent: jnp.ndarray, beta: jnp.ndarray, design_grad: jnp.ndarray, adam_state: Any
        ) -> Any:
            _, pull_back = jax.vjp(lambda x: transform(x, beta), latent)
            (latent_grad,) = pull_back((design_grad * slope).astype(latent.dtype))
            return adam.update(latent_grad, adam_state)

        self._transform = jax.jit(transform)
        self._find_direction = jax.jit(find_direction)

    def random_start(self) -> State:
        """Return a random latent, biased so that no reward is negative.

        The first design is then as solid as the fixed pixels allow, as in the paper.
        """
        noise = self._noise(self._settings.latent_scale)
        smooth = self._smooth(noise)
        for name in self._density.symmetries:
            smooth = symmetry.SYMMETRY_FNS[name](smooth)
        bias = max(0.0, -float(jnp.min(smooth))) + LATENT_MARGIN
        return State(step=0, point=self._at_rest(noise + bias))

    def start_from_design(self, density: Any) -> State:
        """Return a latent whose design resembles an existing one, on this or another grid.

        The existing design need not be feasible.
        """
        amplitude, beta = self._settings.init_amplitude, self._settings.betas[0]

        def make_latent(target: jnp.ndarray) -> jnp.ndarray:
            sharpened = target
            for _ in range(SHARPENING_PASSES):  # Counteract the smoothing of the transform.
                sharpened = sharpened + target - self._smooth(sharpened)
            return amplitude * sharpened

        target = self._closest_target(
            density, lambda target: self._design(make_latent(target), beta)
        )
        latent = make_latent(target) + self._noise(self._settings.init_noise)
        return State(step=0, point=self._at_rest(latent))

    def continue_from(self, state: State, design: Any) -> State:
        """Return `state` with the latent made from `design`, its best one on another grid."""
        point = self.start_from_design(design).point
        return State(step=state.step, point=point, history=state.history)

    def resample(self, density: Any) -> Any:
        """Return a feasible design on this grid that resembles one on another grid."""
        target = self._closest_target(density, lambda target: self._generate(np.asarray(target)))
        return self._with_design(self._generate(np.asarray(target)))

    def _closest_target(
        self, density: Any, make_design: Callable[[jnp.ndarray], np.ndarray]
    ) -> jnp.ndarray:
        """Return a version of `density`, from -1 to 1, whose design is closest to it.

        If a feature is too narrow for the brush by even a pixel, the generator may drop all
        of it. Blurring the target, or favouring solid or void slightly, can save it.
        """
        middle = (density.upper_bound + density.lower_bound) / 2
        half = (density.upper_bound - density.lower_bound) / 2
        centred = jnp.asarray((np.asarray(density.array, float) - middle) / half)
        exact = jax.image.resize(centred, self._density.shape, "linear")
        solid = np.asarray(exact) > 0

        def difference(target: jnp.ndarray) -> int:
            changed = make_design(target) != solid
            # Losing a feature matters more than moving its edge.
            return int(changed.sum() + CORE_WEIGHT * ndimage.binary_opening(changed, _CORE).sum())

        candidates = [
            jnp.asarray(ndimage.gaussian_filter(np.asarray(exact), blur)) + bias
            for blur in TARGET_BLURS
            for bias in TARGET_BIASES
        ]
        return min(candidates, key=difference)

    def advance(
        self, state: State, until: int, on_step: Callable[[State], bool] | None = None
    ) -> State:
        """Run until `until` steps are done, or until `on_step` returns `True`."""
        design, outcome = None, None
        while state.step < until:
            start = time.perf_counter()
            stage, beta, rate = self._settings.stage(state.step, self._total_steps)
            before, kick_is_due = self._rewound(state, stage)
            move = -rate * before.rate_factor * before.point.direction
            if kick_is_due:
                move = move + self._kick(state.step)
            latent, new_design = self._move(before, move, beta)
            generator_seconds = time.perf_counter() - start
            flipped = new_design.size if design is None else int((new_design != design).sum())
            design = new_design
            if flipped:  # Otherwise the last result still holds.
                outcome = self._evaluate(design, state.step)
            loss, metric, design_grad = outcome
            point = self._point(latent, beta, design_grad, before.point)
            step = Step(
                step=state.step,
                stage=f"{self._label}beta={beta:g}",
                loss=loss,
                eval_metric=metric,
                seconds=time.perf_counter() - start,
                generator_seconds=generator_seconds,
                flipped=flipped,
            )
            improved = metric > state.best_metric
            state = State(
                step=state.step + 1,
                point=point,
                best=point if improved else state.best,
                best_metric=metric if improved else state.best_metric,
                rate_factor=before.rate_factor,
                waited=0 if improved else before.waited + 1,
                history=(*state.history, step),
            )
            if on_step is not None and on_step(state):
                break
        return state

    def design(self, state: State) -> Any:
        """Return the density holding the best design of `state`."""
        point = state.best or state.point
        return self._with_design(self._design(jnp.asarray(point.latent), point.beta))

    def _rewound(self, state: State, stage: int) -> tuple[State, bool]:
        """Move `state` back to its best point if a stage starts or patience has run out.

        Also returns whether the learning rate has reached its floor, so a kick is due.
        """
        if state.best is None:
            return state, False
        back = dataclasses.replace(state, point=state.best, waited=0, rate_factor=1.0)
        if stage != self._settings.stage(state.step - 1, self._total_steps)[0]:
            return back, False
        if not self._settings.patience or state.waited < self._settings.patience:
            return state, False
        factor = state.rate_factor * self._settings.decay
        if factor < self._settings.min_rate_factor:
            return back, True
        return dataclasses.replace(back, rate_factor=factor), False

    def _move(self, state: State, move: np.ndarray, beta: float) -> tuple[jnp.ndarray, np.ndarray]:
        """Return the latent and design after `move`, shortened if it changes too much."""
        point = state.point
        latent = jnp.asarray(point.latent + move)
        design = self._design(latent, beta)
        if not self._settings.max_flip or not point.count:  # Not yet simulated.
            return latent, design
        # Otherwise this limit, and not the learning rate, would set the length of every move.
        limit = self._settings.max_flip * state.rate_factor * design.size
        start = self._design(jnp.asarray(point.latent), beta)
        for _ in range(MAX_HALVINGS):
            if (design != start).sum() <= limit:
                break
            move = move / 2
            latent = jnp.asarray(point.latent + move)
            design = self._design(latent, beta)
        return latent, design

    def _kick(self, step: int) -> np.ndarray:
        """Return smooth noise, which depends only on the seed and the step."""
        if not self._settings.kick:
            return np.zeros(self._density.shape)
        rng = np.random.default_rng((self._settings.seed, step))
        noise = np.asarray(self._smooth(jnp.asarray(rng.normal(size=self._density.shape))))
        return self._settings.kick * noise / noise.std()

    def _design(self, latent: jnp.ndarray, beta: float) -> np.ndarray:
        return self._generate(np.asarray(self._transform(latent, beta)))

    def _evaluate(self, design: np.ndarray, step: int) -> tuple[float, float, jnp.ndarray]:
        (loss, metric), grad = self._value_and_grad(self._with_design(design))
        if not (np.isfinite(loss) and np.isfinite(metric)):
            raise FloatingPointError(f"Step {step} gave loss {loss} and eval metric {metric}.")
        return float(loss), float(metric), jnp.asarray(grad.array)

    def _point(
        self, latent: jnp.ndarray, beta: float, design_grad: jnp.ndarray, previous: Point
    ) -> Point:
        adam_state = optax.ScaleByAdamState(
            count=jnp.asarray(previous.count, jnp.int32),
            mu=jnp.asarray(previous.mean),
            nu=jnp.asarray(previous.variance),
        )
        direction, adam_state = self._find_direction(latent, beta, design_grad, adam_state)
        return Point(
            latent=np.asarray(latent),
            beta=beta,
            direction=np.asarray(direction),
            mean=np.asarray(adam_state.mu),
            variance=np.asarray(adam_state.nu),
            count=int(adam_state.count),
        )

    def _at_rest(self, latent: jnp.ndarray) -> Point:
        zeros = np.zeros_like(np.asarray(latent))
        return Point(np.asarray(latent), self._settings.betas[0], zeros, zeros, zeros, 0)

    def _noise(self, scale: float) -> jnp.ndarray:
        rng = np.random.default_rng(self._settings.seed)
        return jnp.asarray(rng.normal(size=self._density.shape) * scale)

    def _movable(self) -> np.ndarray:
        shape = self._density.shape
        masks = (self._density.fixed_solid, self._density.fixed_void)
        fixed_solid, fixed_void = (generator.as_mask(mask, shape) for mask in masks)
        return ~(fixed_solid | fixed_void)

    def _with_design(self, solid: np.ndarray) -> Any:
        density = self._density
        array = np.where(solid, density.upper_bound, density.lower_bound)
        return dataclasses.replace(density, array=jnp.asarray(array, density.array.dtype))


def make_smoothing(brush: np.ndarray) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Return a function convolving an array with `brush`.

    The result is an average over the pixels of the brush that lie in the design, so it is
    not weaker at borders. Brushes of even size have no central pixel, so they are averaged
    over the four nearest positions to avoid a half-pixel shift.
    """
    kernel = np.asarray(brush, float)
    if kernel.shape[0] % 2 == 0:
        shifts = [((i, 1 - i), (j, 1 - j)) for i in (0, 1) for j in (0, 1)]
        kernel = sum(np.pad(kernel, shift) for shift in shifts) / 4
    padding = [(kernel.shape[0] // 2,) * 2] * 2

    def convolve(array: jnp.ndarray) -> jnp.ndarray:
        weights = jnp.asarray(kernel, array.dtype)[jnp.newaxis, jnp.newaxis]
        batch = array[jnp.newaxis, jnp.newaxis]
        return jax.lax.conv_general_dilated(batch, weights, (1, 1), padding)[0, 0]

    return lambda array: convolve(array) / convolve(jnp.ones_like(array))
