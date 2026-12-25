"""One optimisation run. Everything but the parametrisation is the same for all methods.

Stage 1 optimises grey designs, while the projection becomes sharper. Stage 2 simulates
only legal binary designs: the filtered field is the reward of `legal.Legaliser`, and
the gradient of the binary design passes straight through to a soft projection. The result
is the best legal design by eval metric, so it needs no further thresholding.
"""

import dataclasses
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from invrs_solutions.neural_param import parametrisations, pipeline
from invrs_solutions.neural_param.legal import Legaliser
from invrs_solutions.neural_param.problems import Outcome, Problem

GREY, LEGAL = "grey", "legal"


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of one run; `learning_rate` is the only one tuned for each method."""

    method: str
    seed: int
    learning_rate: float
    steps: int = 200
    legal_fraction: float = 0.4
    coarse_fraction: float = 0.3
    beta_start: float = 4.0
    beta_end: float = 64.0
    legal_beta: float = 4.0
    legal_rate_scale: float = 0.3
    warmup_steps: int = 5
    extra_rate: float = 0.01

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        if self.method not in parametrisations.METHODS:
            raise ValueError(f"Unknown method {self.method!r}.")
        if not (self.learning_rate > 0 and 0 < self.beta_start <= self.beta_end):
            raise ValueError("The learning rate and the projection strengths must be positive.")
        if not 0 < self.grey_steps < self.steps:
            raise ValueError("Both stages need at least one step.")

    @property
    def grey_steps(self) -> int:
        """Return the number of steps of stage 1."""
        return self.steps - round(self.steps * self.legal_fraction)


@dataclasses.dataclass(frozen=True)
class Step:
    """The record of one step."""

    step: int
    stage: str
    beta: float
    log_loss: float
    eval_metric: float
    extra: float
    seconds: float


@dataclasses.dataclass(frozen=True)
class Result:
    """The best legal design, the last grey design and the history of a run."""

    legal: np.ndarray
    legal_extra: float
    legal_metric: float
    grey: np.ndarray
    grey_extra: float
    num_variables: int
    history: tuple[Step, ...]


class _Designer:
    """Compiled functions between the trainable variables and the density array."""

    def __init__(self, problem: Problem, settings: Settings) -> None:
        self._bounds = problem.extra_bounds
        self.model = parametrisations.make(
            settings.method,
            jax.random.PRNGKey(settings.seed),
            problem.template.shape,
            problem.template.periodic,
            problem.length_px,
            pipeline.make_linear_filter(problem.template),
        )
        project = pipeline.make_projection(problem.template)
        adam = optax.scale_by_adam()

        def design(variables: Any, beta: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
            array = project(self.model.apply(variables["design"]), beta)
            return array, self._bounded(variables["extra"])

        def update(
            variables: Any, state: Any, beta: Any, grads: Any, rate: Any, extra_rate: Any
        ) -> tuple[Any, Any]:
            values, vjp = jax.vjp(lambda v: design(v, beta), variables)
            cotangents = tuple(g.astype(v.dtype) for g, v in zip(grads, values, strict=True))
            steps, state = adam.update(vjp(cotangents)[0], state)
            rates = {"design": rate, "extra": extra_rate}
            updates = {
                name: jax.tree_util.tree_map(lambda u, r=rates[name]: -r * u, steps[name])
                for name in rates
            }
            return optax.apply_updates(variables, updates), state

        self.design, self.update = jax.jit(design), jax.jit(update)
        self.variables = {
            "design": self.model.variables,
            "extra": jnp.asarray(self._unbounded(problem.extra_start)),
        }
        self.state = adam.init(self.variables)

    def _bounded(self, variable: Any) -> jnp.ndarray:
        if self._bounds is None:
            return variable
        low, high = self._bounds
        return low + (high - low) * jax.nn.sigmoid(variable)

    def _unbounded(self, value: float) -> float:
        if self._bounds is None:
            return value
        low, high = self._bounds
        fraction = (value - low) / (high - low)
        return float(np.log(fraction / (1 - fraction)))


def run(
    problem: Problem, settings: Settings, log: Callable[[Step], None] = lambda step: None
) -> Result:
    """Optimise `problem`, and return the best legal design. Uses `settings.steps` steps."""
    designer = _Designer(problem, settings)
    template = problem.template
    legalise = Legaliser(
        template.shape,
        problem.length_px,
        template.periodic,
        template.fixed_solid,
        template.fixed_void,
        tuple(template.symmetries),
    )
    variables, state = designer.variables, designer.state
    history: tuple[Step, ...] = ()
    grey, best = None, None
    previous: tuple[np.ndarray, Outcome] | None = None
    start = time.perf_counter()
    for index in range(settings.steps):
        is_grey = index < settings.grey_steps
        beta = _beta(settings, index)
        array, extra = designer.design(variables, beta)
        if is_grey:
            coarse = index < settings.coarse_fraction * settings.steps
            outcome = problem.simulate(array, float(extra), coarse)
            grey = (np.asarray(array), float(extra))
        else:
            field = np.asarray(designer.design(variables, pipeline.FIELD_BETA)[0], float)
            solid = legalise(field - (template.lower_bound + template.upper_bound) / 2)
            same = previous is not None and problem.extra_bounds is None
            if same and np.array_equal(solid, previous[0]):
                outcome = previous[1]  # The same design, so the same simulation.
            else:
                binary = np.where(solid, template.upper_bound, template.lower_bound)
                outcome = problem.simulate(binary, float(extra), False)
            previous = (solid, outcome)
            if best is None or outcome.eval_metric > best[0]:
                best = (outcome.eval_metric, solid, float(extra))
        step = Step(
            index,
            GREY if is_grey else LEGAL,
            beta,
            outcome.log_loss,
            outcome.eval_metric,
            float(extra),
            time.perf_counter() - start,
        )
        history = (*history, step)
        log(step)
        warmup = min((index + 1) / settings.warmup_steps, 1.0)
        scale = warmup * (1.0 if is_grey else settings.legal_rate_scale)
        grads = (jnp.asarray(outcome.array_grad), jnp.asarray(outcome.extra_grad))
        variables, state = designer.update(
            variables,
            state,
            beta,
            grads,
            scale * settings.learning_rate,
            scale * settings.extra_rate,
        )
    assert grey is not None and best is not None  # Both stages have at least one step.
    return Result(
        legal=best[1],
        legal_extra=best[2],
        legal_metric=best[0],
        grey=grey[0],
        grey_extra=grey[1],
        num_variables=designer.model.num_variables,
        history=history,
    )


def _beta(settings: Settings, index: int) -> float:
    if index >= settings.grey_steps:
        return settings.legal_beta
    progress = index / max(settings.grey_steps - 1, 1)
    return pipeline.beta_at(progress, settings.beta_start, settings.beta_end)
