"""Neural reparameterisation: optimise the weights of a CNN that draws the design.

With one member this follows Hoyer et al. (arXiv:1909.04240): an untrained decoder
replaces the pixels, and its weights and latent input are optimised through the
simulator gradient. With several members, one shared generator draws a design per
latent and a soft maximum favours the best, in the spirit of GLOnets
(arXiv:1906.07843). Unlike GLOnets, the latents are few, trainable and fixed in number,
because GLOnets used 100 fresh samples for each of 1000 iterations.

`steps` always counts simulator calls, whatever the population.
"""

import argparse
import dataclasses
import functools
import json
import math
import pathlib
import time
from collections.abc import Callable
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
import numpy as np
import optax
from invrs_opt.optimizers import lbfgsb
from invrs_opt.parameterization import transforms
from totypes import types

from invrs_solutions.photon_extractor import guard, optimize, problem

BASE_SIZE = 6
KERNEL_SIZE = 5
OFFSET_SCALE = 10.0
LOGIT_SCALE = 2.0
VARIANCE_EPS = 1e-6

Weights = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class NeuralConfig:
    """Settings of one neural run; one beta stage per entry of `betas`.

    `populations` gives the members simulated in each stage; the worst members are
    dropped when it falls. `temperature` is the soft-maximum width in units of the
    challenge loss, whose size is of the same order as the eval metric.
    """

    betas: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
    populations: tuple[int, ...] = (1, 1, 1, 1)
    optimizer: str = "lbfgsb"
    learning_rate: float = 0.01
    temperature: float = 1.0
    latent_size: int = 128
    dense_channels: int = 32
    channels: tuple[int, ...] = (64, 32, 16, 1)

    def __post_init__(self) -> None:
        """Reject settings that cannot run."""
        if len(self.betas) != len(self.populations):
            raise ValueError("`betas` and `populations` must have equal lengths.")
        falling = all(a >= b for a, b in zip(self.populations, self.populations[1:]))
        if not falling or min(self.populations, default=0) < 1:
            raise ValueError("`populations` must be positive and never increase.")
        if self.optimizer not in ("adam", "lbfgsb"):
            raise ValueError(f"Unknown optimizer {self.optimizer!r}.")
        if self.channels[-1] != 1 or self.temperature <= 0:
            raise ValueError("The last channel must be 1 and temperature positive.")


def configurations() -> dict[str, dict[str, Any]]:
    """Return named options for `optimize_design`."""
    return {
        "cnn_lbfgsb": {},
        "cnn_lbfgsb_sharp": {"betas": (4.0, 8.0, 16.0, 32.0)},
        "cnn_adam": {"optimizer": "adam"},
        "population_adam": {"optimizer": "adam", "populations": (4, 2, 1, 1)},
        "population_lbfgsb": {"populations": (4, 2, 1, 1)},
    }


# ------------------------------------------------------------------------------
# Generator.
# ------------------------------------------------------------------------------


def init_weights(key: jax.Array, config: NeuralConfig) -> Weights:
    """Return untrained decoder weights and one latent vector per member."""
    keys = jax.random.split(key, len(config.channels) + 2)
    features = BASE_SIZE**2 * config.dense_channels
    gain = math.sqrt(max(features / config.latent_size, 1.0))
    dense = jax.nn.initializers.orthogonal(gain)(
        keys[1], (config.latent_size, features), jnp.float32
    )
    kernel_init = jax.nn.initializers.variance_scaling(
        1.0, "fan_in", "truncated_normal"
    )
    inputs = (config.dense_channels, *config.channels[:-1])
    kernels = [
        kernel_init(k, (KERNEL_SIZE, KERNEL_SIZE, n_in, n_out), jnp.float32)
        for k, n_in, n_out in zip(keys[2:], inputs, config.channels)
    ]
    sizes = [BASE_SIZE * 2 ** (i + 1) for i in range(len(config.channels))]
    offsets = [jnp.zeros((s, s, c)) for s, c in zip(sizes, config.channels)]
    latents = jax.random.normal(keys[0], (config.populations[0], config.latent_size))
    return {"latents": latents, "dense": dense, "kernels": kernels, "offsets": offsets}


def _normalize(x: jax.Array) -> jax.Array:
    """Normalise over all pixels and channels of one sample."""
    return (x - jnp.mean(x)) / jnp.sqrt(jnp.var(x) + VARIANCE_EPS)


def _decode(weights: Weights, latent: jax.Array) -> jax.Array:
    """Turn one latent vector into a square image of logits."""
    x = (latent @ weights["dense"]).reshape(BASE_SIZE, BASE_SIZE, -1)
    for kernel, offset in zip(weights["kernels"], weights["offsets"]):
        height, width, depth = x.shape
        x = jax.image.resize(jnp.tanh(x), (2 * height, 2 * width, depth), "linear")
        x = jax.lax.conv_general_dilated(
            _normalize(x)[jnp.newaxis],
            kernel,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )[0]
        x = x + OFFSET_SCALE * offset
    return x[..., 0]


def _design_window(seed_density: types.Density2DArray) -> tuple[int, int]:
    """Return the first index and width of the square, centred design region."""
    free = np.flatnonzero(~np.asarray(seed_density.fixed_void).all(axis=1))
    return int(free[0]), int(free[-1] - free[0] + 1)


def render(
    weights: Weights,
    latent: jax.Array,
    beta: jax.Array | float,
    seed_density: types.Density2DArray,
) -> jax.Array:
    """Draw one density array: decode, symmetrise, filter, project, fix pixels."""
    start, width = _design_window(seed_density)
    image = jax.image.resize(_decode(weights, latent), (width, width), "linear")
    logits = jnp.zeros(seed_density.shape, image.dtype)
    logits = logits.at[start : start + width, start : start + width].set(image)
    logits = types.symmetrize_density(
        dataclasses.replace(seed_density, array=logits)
    ).array
    # Outside the design region the latent is void, as for `density_lbfgsb`.
    normalized = jnp.where(
        seed_density.fixed_void, -1.0, jnp.tanh(LOGIT_SCALE * logits)
    )
    latent_density = dataclasses.replace(
        seed_density,
        array=transforms.rescale_array_for_density(normalized, seed_density),
    )
    projected = transforms.density_gaussian_filter_and_tanh(latent_density, beta)
    mid = (seed_density.lower_bound + seed_density.upper_bound) / 2
    scaled = mid + (projected.array - mid) / jnp.tanh(beta)
    drawn = dataclasses.replace(seed_density, array=scaled)
    return jnp.asarray(transforms.apply_fixed_pixels(drawn).array)


# ------------------------------------------------------------------------------
# Optimisation.
# ------------------------------------------------------------------------------


def soft_minimum(losses: np.ndarray, temperature: float) -> tuple[float, np.ndarray]:
    """Return the smooth minimum of `losses` and its gradient (weights summing to 1)."""
    scaled = -(losses - losses.min()) / temperature
    exponentials = np.exp(scaled)
    value = losses.min() - temperature * math.log(exponentials.mean())
    return float(value), exponentials / exponentials.sum()


def _make_optimizer(config: NeuralConfig) -> Any:
    """Return an invrs-opt optimiser; both kinds share one interface."""
    if config.optimizer == "adam":
        return invrs_opt.wrapped_optax(optax.adam(config.learning_rate))
    return invrs_opt.lbfgsb()


@dataclasses.dataclass(frozen=True)
class _Evaluation:
    """Simulator results of one iteration, one entry per member simulated."""

    losses: tuple[float, ...]
    gradients: tuple[jax.Array, ...]
    stop_reason: str | None


class _Run:
    """Simulates designs while recording history, the best design and stop checks."""

    def __init__(
        self,
        challenge: Any,
        budget_s: float,
        log: Callable[[str], None],
        value_and_grad: Callable[..., Any] | None = None,
    ) -> None:
        self.seed_density = challenge.component.seed_density
        self.value_and_grad = value_and_grad or problem.value_and_grad_fn(challenge)
        self.budget_s = budget_s
        self.log = log
        self.start = time.time()
        self.history: tuple[dict[str, Any], ...] = ()
        self.best: types.Density2DArray | None = None
        self.best_loss = math.inf

    def start_stage(self) -> None:
        """Forget the best loss: scores at different beta are not comparable."""
        self.best_loss = math.inf

    def result(self, reason: str, fallback: types.Density2DArray) -> optimize.RunResult:
        """Package the run; `fallback` is used if nothing was scored."""
        params = fallback if self.best is None else self.best
        return optimize.RunResult(
            params, self.history, time.time() - self.start, reason
        )

    def evaluate(
        self, arrays: jax.Array, members: tuple[int, ...], stage: str, step: int
    ) -> _Evaluation:
        """Simulate each member in turn, stopping on NaN, time or memory."""
        losses: tuple[float, ...] = ()
        gradients: tuple[jax.Array, ...] = ()
        for index, member in enumerate(members):
            params = dataclasses.replace(self.seed_density, array=arrays[index])
            (loss, metric), grad = self.value_and_grad(params)
            finite = math.isfinite(float(loss)) and bool(jnp.isfinite(grad.array).all())
            if not finite:
                return _Evaluation(losses, gradients, "nan")
            if float(loss) < self.best_loss:
                self.best, self.best_loss = params, float(loss)
            row = {
                "stage": stage,
                "step": step + index,
                "loss": float(loss),
                "eval_metric": float(metric),
                "elapsed_s": round(time.time() - self.start, 1),
                "member": member,
            }
            self.history = (*self.history, row)
            self.log(json.dumps(row))
            losses, gradients = (*losses, float(loss)), (*gradients, grad.array)
            if time.time() - self.start > self.budget_s:
                return _Evaluation(losses, gradients, "time")
            if guard.memory_exceeded():
                return _Evaluation(losses, gradients, "memory")
        return _Evaluation(losses, gradients, None)


def _generator_fns(seed_density: types.Density2DArray) -> tuple[Callable, Callable]:
    """Return jitted functions drawing members and pulling gradients back."""

    def draw(weights: Weights, members: jax.Array, beta: jax.Array) -> jax.Array:
        one = functools.partial(render, beta=beta, seed_density=seed_density)
        return jax.vmap(one, in_axes=(None, 0))(weights, weights["latents"][members])

    def pull_back(
        weights: Weights, members: jax.Array, beta: jax.Array, cotangents: jax.Array
    ) -> Weights:
        _, vjp_fn = jax.vjp(lambda w: draw(w, members, beta), weights)
        return vjp_fn(cotangents)[0]

    return jax.jit(draw), jax.jit(pull_back)


def _stage_calls(steps: int, stages: int) -> tuple[int, ...]:
    """Split `steps` over the stages, earlier stages taking any remainder."""
    share, extra = divmod(steps, stages)
    return tuple(share + (index < extra) for index in range(stages))


def optimize_design(
    challenge: Any,
    seed: int,
    steps: int,
    time_budget_s: float = math.inf,
    log: Callable[[str], None] = print,
    value_and_grad: Callable[..., Any] | None = None,
    **options: Any,
) -> optimize.RunResult:
    """Optimise a generator for `steps` simulator calls; options fill `NeuralConfig`.

    `value_and_grad` may replace the simulator with a cheaper, search-only one.
    """
    config = NeuralConfig(**options)
    calls = _stage_calls(steps, len(config.betas))
    if any(c < p for c, p in zip(calls, config.populations)):
        raise ValueError(f"{steps} steps cannot cover the stages of {config}.")
    seed_density = challenge.component.seed_density
    draw, pull_back = _generator_fns(seed_density)
    weights = init_weights(jax.random.PRNGKey(seed), config)
    optimizer = _make_optimizer(config)
    state = optimizer.init(weights)
    members = tuple(range(config.populations[0]))
    run = _Run(challenge, time_budget_s, log, value_and_grad)
    first = draw(weights, jnp.asarray(members), jnp.asarray(config.betas[0]))
    fallback = dataclasses.replace(seed_density, array=first[0])

    for index, (beta, count) in enumerate(zip(config.betas, config.populations)):
        members = members[:count]
        if index > 0 and config.optimizer == "lbfgsb":
            # The objective changed, so its curvature history no longer applies.
            state = optimizer.init(optimizer.params(state))
        run.start_stage()
        chosen, sharpness = jnp.asarray(members), jnp.asarray(beta)
        losses: tuple[float, ...] = ()
        for step in range(calls[index] // count):
            weights = optimizer.params(state)
            arrays = draw(weights, chosen, sharpness)
            scored = run.evaluate(arrays, members, f"beta_{beta:g}", step * count)
            if scored.stop_reason:
                return run.result(scored.stop_reason, fallback)
            losses = scored.losses
            value, shares = soft_minimum(np.asarray(losses), config.temperature)
            cotangents = jnp.stack(
                [float(w) * g for w, g in zip(shares, scored.gradients)]
            )
            state = optimizer.update(
                grad=pull_back(weights, chosen, sharpness, cotangents),
                value=jnp.asarray(value),
                params=weights,
                state=state,
            )
            if config.optimizer == "lbfgsb" and bool(lbfgsb.is_converged(state)):
                break
        members = tuple(m for _, m in sorted(zip(losses, members)))
    return run.result("completed", fallback)


# ------------------------------------------------------------------------------
# Command line.
# ------------------------------------------------------------------------------


def main() -> None:
    """Run one named configuration and save it like the other sweeps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=sorted(configurations()), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=120, help="simulator calls")
    parser.add_argument("--terms", type=int, default=1200)
    parser.add_argument("--grid", type=float, default=problem.DEFAULT_GRID_UM)
    parser.add_argument("--time-budget", type=float, default=math.inf)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    options = configurations()[args.config]
    settings = {
        "family": "neural",
        "config": args.config,
        "seed": args.seed,
        "steps": args.steps,
        **dataclasses.asdict(NeuralConfig(**options)),
    }
    with guard.simulation_slot():
        challenge = problem.make_challenge(args.terms, args.grid)
        result = optimize_design(
            challenge,
            args.seed,
            args.steps,
            args.time_budget,
            lambda line: print(line, flush=True),
            **options,
        )
        record = optimize.save_run(result, challenge, settings, args.out)
    for kind in ("continuous", "binary"):
        print(kind, record[kind]["num_terms"], record[kind]["eval_metric"])


if __name__ == "__main__":
    main()
