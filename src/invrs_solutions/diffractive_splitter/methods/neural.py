"""Topology optimisation of the splitter with a neural reparameterisation.

The optimised variables are the weights of a small convolutional generator of the
density, as in Hoyer et al. 2019 (arXiv 1909.04240), but with periodic boundaries, and
followed by a filter and projection. Many generators are trained with the thin-element
model, a few compete in the first full-wave stage, and the best one then continues.
"""

import argparse
import contextlib
import dataclasses
import functools
import json
import math
import pathlib
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp
import optax
from invrs_opt.parameterization import transforms
from jax.flatten_util import ravel_pytree
from scipy import optimize

from invrs_solutions.diffractive_splitter import core, thin_element

# Architecture of Hoyer et al., except that the upsampling factors suit 180 pixels: the
# dense layer yields 15 x 15 cells of 12 pixels, close to the minimum feature size.
LATENT_SIZE, DENSE_CHANNELS, KERNEL_SIZE = 128, 32, 5
UPSAMPLING = (1, 2, 2, 3, 1)
FILTERS = (128, 64, 32, 16, 1)
OFFSET_SCALE = 10.0
BASE_SIZE = 180 // math.prod(UPSAMPLING)

THICKNESS_MIN_UM, THICKNESS_RANGE_UM = 0.5, 1.0
# Sets how fast the thickness changes, relative to the weights of the network.
THICKNESS_SCALE = 3.0
SAVE_EVERY, WARMUP_STEPS = 10, 5
PRETRAIN_TIME_FRACTION = 0.25
DEFAULT_STAGES = "500:60:4:8 500:60:8:16 800:60:16:16 800:60:32:32"
COLUMNS = [
    "stage",
    "candidate",
    "step",
    "loss",
    "metric",
    "total",
    "thickness_um",
    "seconds",
]
ADAM = optax.scale_by_adam()


class StageFinished(Exception):
    """Raised instead of an evaluation when a stage has used its steps or time."""


@dataclasses.dataclass(frozen=True)
class Stage:
    """Fourier terms, evaluations, projection sharpness and loss exponent."""

    num_terms: int
    steps: int
    beta: float
    exponent: float

    @classmethod
    def parse(cls, text: str) -> "Stage":
        """Return the stage given as `num_terms:steps:beta:exponent`."""
        values = text.split(":")
        stage = cls(int(values[0]), int(values[1]), *map(float, values[2:]))
        if min(dataclasses.astuple(stage)) <= 0:
            raise ValueError(f"Stage values must be positive: {text!r}")
        return stage


class Candidate(NamedTuple):
    """A generator during optimisation; `score` is its best binary eval metric."""

    name: int
    vector: jnp.ndarray
    adam_state: Any
    score: float = -math.inf


def init_weights(key: jax.Array, thickness_um: Any) -> dict[str, Any]:
    """Return random weights, with the thickness variable set to `thickness_um`."""
    dtype = jnp.zeros(()).dtype
    keys = jax.random.split(key, 2 + len(FILTERS))
    dense_size = BASE_SIZE**2 * DENSE_CHANNELS
    dense_init = jax.nn.initializers.orthogonal(math.sqrt(dense_size / LATENT_SIZE))
    kernel_init = jax.nn.initializers.lecun_normal()
    channels = (DENSE_CHANNELS, *FILTERS)
    sizes = [BASE_SIZE * math.prod(UPSAMPLING[: i + 1]) for i in range(len(FILTERS))]
    fraction = jnp.asarray(
        (thickness_um - THICKNESS_MIN_UM) / THICKNESS_RANGE_UM, dtype
    )
    return {
        "latent": jax.random.normal(keys[0], (LATENT_SIZE,), dtype),
        "dense": dense_init(keys[1], (LATENT_SIZE, dense_size), dtype),
        "dense_bias": jnp.zeros((dense_size,), dtype),
        "kernels": [
            kernel_init(k, (KERNEL_SIZE, KERNEL_SIZE, *channels[i : i + 2]), dtype)
            for i, k in enumerate(keys[2:])
        ],
        "offsets": [jnp.zeros((s, s, f), dtype) for s, f in zip(sizes, FILTERS)],
        "thickness": jax.scipy.special.logit(fraction) / THICKNESS_SCALE,
    }


def periodic_pad(x: jnp.ndarray, pad: int) -> jnp.ndarray:
    """Return `x`, with shape `(i, j, channels)`, periodically extended by `pad`."""
    return jnp.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")


def decode(x: jnp.ndarray, weights: dict[str, Any]) -> jnp.ndarray:
    """Return the logits computed from coarse features by the convolutional stages."""
    dims = ("NHWC", "HWIO", "NHWC")
    for zoom, kernel, offset in zip(UPSAMPLING, weights["kernels"], weights["offsets"]):
        # With one cell of padding, linear interpolation is exact in the cropped area.
        shape = (zoom * (x.shape[0] + 2), zoom * (x.shape[1] + 2), x.shape[2])
        x = jax.image.resize(periodic_pad(jnp.tanh(x), 1), shape, method="linear")
        x = x[zoom:-zoom, zoom:-zoom]
        x = (x - jnp.mean(x)) / jnp.sqrt(jnp.var(x) + 1e-6)
        x = periodic_pad(x, KERNEL_SIZE // 2)[jnp.newaxis]
        x = jax.lax.conv_general_dilated(x, kernel, (1, 1), "VALID", None, None, dims)
        x = x[0] + OFFSET_SCALE * offset
    return x[..., 0]


def project(density: Any, logits: jnp.ndarray, beta: Any) -> Any:
    """Return `density` with the filtered and projected `logits` as its array.

    The logits are bounded before the filter. Otherwise, the network could make them
    arbitrarily large, and so evade both `beta` and the minimum feature size.
    """
    latent = transforms.rescale_array_for_density(jnp.tanh(logits), density)
    projected = transforms.density_gaussian_filter_and_tanh(
        dataclasses.replace(density, array=latent), beta
    )
    midpoint = (density.lower_bound + density.upper_bound) / 2
    array = midpoint + (projected.array - midpoint) / jnp.tanh(beta)
    return dataclasses.replace(density, array=array)


class Model:
    """Maps flat weight vectors to designs, and caches the compiled simulations."""

    def __init__(self) -> None:
        """Initializes the model; cap and spacer keep their default of zero."""
        self.template = core.make_challenge(100).component.init(jax.random.PRNGKey(0))
        self.unravel = ravel_pytree(init_weights(jax.random.PRNGKey(0), 0.73))[1]
        self.compiled = functools.cache(self._compile)

    def params(self, vector: jnp.ndarray, beta: Any) -> core.Params:
        """Return the challenge params generated by the weights in `vector`."""
        weights = self.unravel(vector)
        x = weights["latent"] @ weights["dense"] + weights["dense_bias"]
        logits = decode(x.reshape(BASE_SIZE, BASE_SIZE, -1), weights)
        fraction = jax.nn.sigmoid(THICKNESS_SCALE * weights["thickness"])
        array = THICKNESS_MIN_UM + THICKNESS_RANGE_UM * fraction
        grating = self.template[core.THICKNESS_GRATING]
        grating = dataclasses.replace(grating, array=array)
        density = project(self.template[core.DENSITY], logits, beta)
        return self.template | {core.DENSITY: density, core.THICKNESS_GRATING: grating}

    def _compile(self, num_terms: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """Return the value and gradient of the loss, and the loss of binary designs.

        Their arguments are `(vector, beta, exponent)`; aux is metric, total, thickness.
        """
        challenge = core.make_challenge(num_terms)

        def loss_fn(vector: Any, beta: Any, exponent: Any, binary: bool = False) -> Any:
            params = self.params(vector, beta)
            params = core.binarize(params) if binary else params
            response, _ = challenge.component.response(params)
            efficiency = core.order_efficiencies(response)
            loss = core.log_uniformity_loss(efficiency, exponent)
            aux = (challenge.eval_metric(response), jnp.sum(efficiency))
            return loss, (*aux, params[core.THICKNESS_GRATING].array)

        value_and_grad = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
        return value_and_grad, jax.jit(functools.partial(loss_fn, binary=True))


@jax.jit
def adam_step(vector: jnp.ndarray, grad: jnp.ndarray, state: Any, rate: Any) -> Any:
    """Return the updated `(vector, state)`."""
    updates, state = ADAM.update(grad, state)
    return vector - rate * updates, state


def make_pretrain(model: Model, first: Stage, steps: int, rate: float) -> Any:
    """Return a function `(key, thickness_um) -> (vector, losses, binary_metric)`.

    It uses the thin-element model, and `beta` changes to that of the stage `first`.
    """
    progress = jnp.linspace(0.0, 1.0, steps)
    betas = 1.0 + (first.beta - 1.0) * jnp.minimum(progress / 0.75, 1.0)

    def loss_fn(vector: jnp.ndarray, beta: Any) -> jnp.ndarray:
        efficiency = thin_element.order_efficiencies(model.params(vector, beta))
        return core.log_uniformity_loss(efficiency, first.exponent)

    def step(carry: Any, inputs: Any) -> Any:
        loss, grad = jax.value_and_grad(loss_fn)(carry[0], inputs[0])
        return adam_step(carry[0], grad, carry[1], inputs[1]), loss

    @jax.jit
    def pretrain(key: jax.Array, thickness_um: Any) -> Any:
        vector = ravel_pytree(init_weights(key, thickness_um))[0]
        scanned = (betas, rate * (0.5 + 0.5 * jnp.cos(jnp.pi * progress)))
        carry, losses = jax.lax.scan(step, (vector, ADAM.init(vector)), scanned)
        binary = core.binarize(model.params(carry[0], first.beta))
        metric = thin_element.eval_metric(thin_element.order_efficiencies(binary))
        return carry[0], losses, metric

    return pretrain


def run_lbfgs(evaluate: Callable[..., Any], vector: jnp.ndarray) -> jnp.ndarray:
    """Return the vector with the lowest loss, restarting until the stage finishes."""
    best_loss, best_vector = math.inf, vector

    def fun(x: onp.ndarray) -> tuple[float, onp.ndarray]:
        nonlocal best_loss, best_vector
        candidate = jnp.array(x, vector.dtype)
        loss, grad = evaluate(candidate)
        if loss < best_loss:
            best_loss, best_vector = loss, candidate
        return loss, onp.asarray(grad, onp.float64)

    options = {"ftol": 0.0, "gtol": 0.0}
    with contextlib.suppress(StageFinished):
        while True:
            x = onp.asarray(best_vector, onp.float64)
            optimize.minimize(fun, x, jac=True, method="L-BFGS-B", options=options)
    return best_vector


class Run:
    """Runs the optimisation, and writes `best.json`, `log.json` and stage designs."""

    def __init__(self, args: argparse.Namespace, model: Model) -> None:
        """Initializes the run; its time budget starts now."""
        self.args, self.model, self.start = args, model, time.time()
        settings = {key: str(value) for key, value in vars(args).items()}
        self.log: dict[str, Any] = {"settings": settings, "best": None, "stages": []}
        self.log |= {"pretraining": [], "history_columns": COLUMNS, "history": []}
        # `(metric, vector)` since the last save; `(metric, total, vector)` of a stage.
        self.pending = self.stage_best = None

    def save_log(self) -> None:
        """Write the log."""
        (self.args.out / "log.json").write_text(json.dumps(self.log, indent=1))

    def checkpoint(self, index: int, name: int) -> None:
        """Score the pending design after binarisation; save it if it is the best."""
        if self.pending is None:
            return
        vector, self.pending = self.pending[1], None
        stage: Stage = self.args.stages[index]
        beta, evaluate = stage.beta, self.model.compiled(self.args.eval_terms)[1]
        metric, total = map(float, evaluate(vector, beta, stage.exponent)[1][:2])
        print(f"  binary: {metric=:.4f} {total=:.4f}", flush=True)
        if self.stage_best is None or metric > self.stage_best[0]:
            self.stage_best = (metric, total, vector)
        if self.log["best"] is None or metric > self.log["best"]["binary_metric"]:
            self.log["best"] = {
                "binary_metric": metric,
                "stage": index,
                "candidate": name,
            }
            path = self.args.out / "best.json"
            core.save_params(path, self.model.params(vector, beta))
        self.save_log()

    def make_evaluate(self, index: int, name: int) -> Callable[..., Any]:
        """Return the loss and gradient function of a stage, which records each call."""
        stage: Stage = self.args.stages[index]
        value_and_grad = self.model.compiled(stage.num_terms)[0]
        steps = iter(range(1, stage.steps + 1))

        def evaluate(vector: jnp.ndarray) -> tuple[float, jnp.ndarray]:
            step = next(steps, None)
            if step is None or time.time() - self.start > self.args.max_seconds:
                raise StageFinished
            (loss, aux), grad = value_and_grad(vector, stage.beta, stage.exponent)
            loss, metric, total, thickness = map(float, (loss, *aux))
            if not (math.isfinite(loss) and bool(jnp.all(jnp.isfinite(grad)))):
                raise FloatingPointError(f"Loss {loss} or its gradient is not finite")
            row = (index, name, step, loss, metric, total, thickness)
            self.log["history"].append((*row, time.time() - self.start))
            text = f"{loss=:.4f} {metric=:.4f} {total=:.4f} {thickness=:.4f}"
            print(f"stage={index} candidate={name} {step=} {text}", flush=True)
            if self.pending is None or metric > self.pending[0]:
                self.pending = (metric, vector)
            if step % SAVE_EVERY == 0:
                self.checkpoint(index, name)
            return loss, grad

        return evaluate

    def run_stage(self, index: int, candidate: Candidate) -> Candidate:
        """Return the `candidate` optimised in one stage, and save its best design."""
        stage, name = self.args.stages[index], candidate.name
        evaluate = self.make_evaluate(index, name)
        vector, state = candidate.vector, candidate.adam_state
        self.pending = self.stage_best = None
        if self.args.optimizer == "lbfgs":
            vector = run_lbfgs(evaluate, vector)
        else:
            stage_steps = [s.steps for s in self.args.stages]
            done, total = sum(stage_steps[:index]), sum(stage_steps)
            angle = math.pi if self.args.rate_schedule == "cosine" else 0.0
            with contextlib.suppress(StageFinished):
                for step in range(done, done + stage.steps):
                    grad = evaluate(vector)[1]
                    decay = 0.5 + 0.5 * math.cos(angle * step / total)
                    factor = min((step + 1) / WARMUP_STEPS, decay)
                    rate = self.args.learning_rate * factor
                    vector, state = adam_step(vector, grad, state, rate)
        self.checkpoint(index, name)
        if self.stage_best is None:
            return candidate
        metric, efficiency, best_vector = self.stage_best
        params = self.model.params(best_vector, stage.beta)
        core.save_params(self.args.out / f"stage{index}_candidate{name}.json", params)
        summary = {"stage": index, "candidate": name, **dataclasses.asdict(stage)}
        summary |= {"binary_metric": metric, "binary_total_efficiency": efficiency}
        summary |= {"length_scale_px": core.length_scale(params)}
        summary |= {"seconds": time.time() - self.start}
        self.log["stages"].append(summary)
        self.save_log()
        print(json.dumps(summary), flush=True)
        return Candidate(name, vector, state, metric)


def select_candidates(run: Run) -> list[Candidate]:
    """Return the generators with the lowest full-wave loss after pre-training."""
    args, model, first = run.args, run.model, run.args.stages[0]
    pretrain = make_pretrain(model, first, args.pretrain_steps, args.pretrain_rate)
    rng = onp.random.default_rng(args.seed)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.pretrain_seeds)
    pretrain_end = run.start + PRETRAIN_TIME_FRACTION * args.max_seconds
    trained = []
    for name, key in enumerate(keys):
        if trained and time.time() > pretrain_end:
            break
        vector, _, metric = pretrain(key, rng.uniform(*args.thickness_um))
        entry = {"candidate": name, "thin_element_binary_metric": float(metric)}
        run.log["pretraining"].append(entry)
        print(json.dumps(entry), flush=True)
        trained.append((entry, onp.asarray(vector)))
    trained.sort(key=lambda item: -item[0]["thin_element_binary_metric"])
    ranked, value_and_grad = [], model.compiled(first.num_terms)[0]
    for entry, vector in trained[: args.shortlist]:
        (loss, aux), _ = value_and_grad(vector, first.beta, first.exponent)
        entry |= {"full_wave_loss": float(loss), "full_wave_metric": float(aux[0])}
        print(json.dumps(entry), flush=True)
        ranked.append((float(loss), entry["candidate"], jnp.asarray(vector)))
    best = sorted(ranked)[: args.candidates]
    return [Candidate(name, vector, ADAM.init(vector)) for _, name, vector in best]


def optimise(args: argparse.Namespace, model: Model) -> dict[str, Any]:
    """Run all stages, and return the log."""
    args.out.mkdir(parents=True, exist_ok=True)
    run = Run(args, model)
    try:
        candidates = select_candidates(run)
        for index in range(len(args.stages)):
            candidates = [run.run_stage(index, c) for c in candidates]
            candidates = [max(candidates, key=lambda c: c.score)]
    finally:
        run.save_log()
        print("Best:", run.log["best"], flush=True)
    return run.log


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Return the command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--seed", type=int, default=0)
    add("--out", type=pathlib.Path, required=True)
    add("--max-seconds", type=float, default=math.inf)
    stages = [Stage.parse(text) for text in DEFAULT_STAGES.split()]
    text = "One or more of num_terms:steps:beta:exponent."
    add("--stages", type=Stage.parse, nargs="+", default=stages, help=text)
    add("--optimizer", choices=("adam", "lbfgs"), default="adam")
    add("--learning-rate", type=float, default=1e-3)
    add("--rate-schedule", choices=("cosine", "constant"), default="cosine")
    add("--pretrain-seeds", type=int, default=32)
    add("--pretrain-steps", type=int, default=600)
    add("--pretrain-rate", type=float, default=2e-3)
    add("--thickness-um", type=float, nargs=2, default=(0.70, 0.76))
    add("--shortlist", type=int, default=6, help="Designs ranked by full-wave loss.")
    add("--candidates", type=int, default=2, help="Designs in the first stage.")
    add("--eval-terms", type=int, default=800, help="Terms for the binary metric.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    optimise(parse_args(), Model())
