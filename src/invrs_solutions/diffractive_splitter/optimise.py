"""Staged optimisation loop shared by the thin-element and full-wave models."""

import dataclasses
import time
from collections.abc import Callable
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
import optax

from invrs_solutions.diffractive_splitter import core, levelset_memory

OPTIMIZERS = ("density_lbfgsb", "density_adam", "levelset_lbfgsb", "levelset_adam")


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Defines an optimisation as a sequence of stages with increasing sharpness.

    Attributes:
        optimizer: One of `OPTIMIZERS`.
        betas: Projection sharpness for each stage. For levelset optimizers, which have
            no projection, only the number of entries is relevant.
        steps: Number of function evaluations in each stage.
        learning_rate: Step size, used only with Adam.
        penalty: Weight of the levelset fabrication penalty.
    """

    optimizer: str = "density_lbfgsb"
    betas: tuple[float, ...] = (4.0,)
    steps: tuple[int, ...] = (50,)
    learning_rate: float = 0.02
    penalty: float = 1.0

    def __post_init__(self) -> None:
        """Validates the schedule."""
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"`optimizer` must be in {OPTIMIZERS}: {self.optimizer}")
        if len(self.betas) != len(self.steps):
            raise ValueError(f"Mismatched stages: {self.betas} vs {self.steps}")


@dataclasses.dataclass(frozen=True)
class Result:
    """Final and best parameters, with a `(stage, loss, eval_metric, seconds)` log."""

    params: core.Params
    best_params: core.Params
    history: tuple[tuple[int, float, float, float], ...]


def make_optimizer(schedule: Schedule, beta: float) -> Any:
    """Return the invrs-opt optimizer for one stage of the `schedule`."""
    if schedule.optimizer == "density_lbfgsb":
        return invrs_opt.density_lbfgsb(beta=beta)
    # Without this, a levelset step needs about 14 GB.
    levelset_memory.apply()
    if schedule.optimizer == "levelset_lbfgsb":
        return invrs_opt.levelset_lbfgsb(penalty=schedule.penalty)
    adam = optax.adam(schedule.learning_rate)
    if schedule.optimizer == "density_adam":
        return invrs_opt.density_wrapped_optax(opt=adam, beta=beta)
    return invrs_opt.levelset_wrapped_optax(opt=adam, penalty=schedule.penalty)


def run(
    params: core.Params,
    value_and_grad_fn: core.ValueAndGradFn,
    schedule: Schedule,
    max_seconds: float = float("inf"),
    callback: Callable[[int, core.Params, float, float], None] | None = None,
) -> Result:
    """Optimise `params`, stopping early when `max_seconds` have elapsed.

    The best parameters are those with the highest eval metric in the last stage that
    was reached, since designs in earlier stages are further from being binary.
    """
    start = time.time()
    history: list[tuple[int, float, float, float]] = []
    best_params, best_metric, best_stage = params, -jnp.inf, 0
    for stage, (beta, steps) in enumerate(zip(schedule.betas, schedule.steps)):
        opt = make_optimizer(schedule, beta)
        update_fn, params_fn = jax.jit(opt.update), jax.jit(opt.params)
        state = opt.init(params)
        for _ in range(steps):
            if time.time() - start > max_seconds:
                return Result(params, best_params, tuple(history))
            params = params_fn(state)
            (value, metric), grad = value_and_grad_fn(params)
            if not jnp.isfinite(value):
                raise FloatingPointError(f"Loss is {value} at step {len(history)}")
            history.append((stage, float(value), float(metric), time.time() - start))
            if stage > best_stage or metric > best_metric:
                best_params, best_metric, best_stage = params, float(metric), stage
            if callback is not None:
                callback(len(history), params, float(value), float(metric))
            state = update_fn(grad=grad, value=value, params=params, state=state)
    return Result(params, best_params, tuple(history))
