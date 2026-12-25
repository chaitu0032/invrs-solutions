"""Optimise the metalens through a neural reparameterisation of its density.

In the style of Hoyer et al., "Neural reparameterization improves structural optimization"
(2019): the optimised variables are the weights and input of an untrained convolutional
decoder, whose output is filtered, projected and simulated as in `optimize.py`.

Example:
    python -m invrs_solutions.metalens.neural --seed 0 --output neural_s0.npz
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as onp
import optax
from invrs_opt.parameterization import filter_project
from totypes import types

from invrs_solutions.metalens import fast_solver, optimize

TRUSTED_NUM_TERMS = 280
CHECKPOINT_EVERY = 10
LATENT_SIZE = 128
KERNEL_SIZE = 5
# Grid and channels of each decoder stage; the last grid is that of the density.
GRIDS = ((50, 4), (100, 7), (200, 13), (400, 25), (800, 50))
CHANNELS = (64, 48, 32, 24, 16)
# Shrinks the initial logits, so that optimisation starts from a nearly uniform gray.
OUTPUT_INIT_SCALE = 0.1

Params = dict[str, Any]
glorot = jax.nn.initializers.glorot_normal


@dataclasses.dataclass(frozen=True)
class NeuralConfig:
    """Settings of one neural reparameterisation run.

    Attributes:
        betas: Projection sharpness of each stage.
        steps: Number of Adam steps of each stage; same length as `betas`.
        length_weights: Weight of the length-scale penalty in each stage; a single
            value applies to all stages.
        learning_rate: Adam learning rate.
        softmin_scale: Smoothing of the softmin over wavelengths, in enhancement units.
        seed: Seed of the decoder's weights and input.
        minimum_width: Full width at half maximum of the density filter, in pixels.
        length_px: Minimum width and spacing targeted by the penalty, in pixels.
        num_terms: Fourier terms, in the official (two-sided) count.
        num_layers: Number of z-slices.
        solver: One of `fast_solver.SOLVERS`.
    """

    betas: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0, 64.0)
    steps: tuple[int, ...] = (80, 50, 50, 50, 50)
    length_weights: tuple[float, ...] = (0.005, 0.02, 0.05, 0.15, 0.4)
    learning_rate: float = 0.005
    softmin_scale: float = 1.0
    seed: int = 0
    minimum_width: int = 6
    length_px: int = 5
    num_terms: int = 280
    num_layers: int = 25
    solver: str = "symmetric"

    def __post_init__(self) -> None:
        if len(self.betas) != len(self.steps) or min(self.steps) < 1:
            raise ValueError("`steps` needs one positive value per beta.")
        if len(self.length_weights) not in (1, len(self.betas)):
            raise ValueError("`length_weights` needs one value, or one per stage.")
        if self.learning_rate <= 0:
            raise ValueError("`learning_rate` must be positive.")

    def stages(self) -> tuple[tuple[float, int, float], ...]:
        """Return `(beta, steps, length_weight)` of each stage."""
        weights = self.length_weights
        weights = weights * len(self.betas) if len(weights) == 1 else weights
        return tuple(zip(self.betas, self.steps, weights))

    def objective(self) -> optimize.RunConfig:
        """Return the equivalent `optimize.py` settings, which define the objective."""
        return optimize.RunConfig(
            loss="softmin",
            softmin_scale=self.softmin_scale,
            minimum_width=self.minimum_width,
            num_terms=self.num_terms,
            num_layers=self.num_layers,
            solver=self.solver,
            length_px=self.length_px,
        )


def init_decoder(key: jax.Array) -> Params:
    """Return single-precision decoder parameters, including the trainable latent."""
    latent_key, dense_key, *conv_keys = jax.random.split(key, 2 + len(GRIDS))
    size = GRIDS[0][0] * GRIDS[0][1] * CHANNELS[0]
    outputs = (*CHANNELS[1:], 1)
    scales = (1.0,) * (len(GRIDS) - 1) + (OUTPUT_INIT_SCALE,)
    return {
        "latent": jax.random.normal(latent_key, (LATENT_SIZE,), jnp.float32),
        "dense": glorot()(dense_key, (LATENT_SIZE, size), jnp.float32),
        "kernels": [
            scale * glorot()(k, (KERNEL_SIZE, KERNEL_SIZE, c_in, c_out), jnp.float32)
            for k, c_in, c_out, scale in zip(conv_keys, CHANNELS, outputs, scales)
        ],
        "offsets": [
            jnp.zeros((*grid, c_out), jnp.float32) for grid, c_out in zip(GRIDS, outputs)
        ],
    }


def _normalize(x: jnp.ndarray) -> jnp.ndarray:
    """Normalise each channel to zero mean and unit variance over the grid."""
    mean = jnp.mean(x, axis=(0, 1), keepdims=True)
    variance = jnp.var(x, axis=(0, 1), keepdims=True)
    return (x - mean) / jnp.sqrt(variance + 1e-5)


def decode(params: Params) -> jnp.ndarray:
    """Return the logit field, with the shape of the last entry of `GRIDS`."""
    x = (params["latent"] @ params["dense"]).reshape(*GRIDS[0], CHANNELS[0])
    for grid, kernel, offset in zip(GRIDS, params["kernels"], params["offsets"]):
        x = jax.image.resize(jnp.tanh(x), (*grid, x.shape[-1]), method="linear")
        x = jax.lax.conv_general_dilated(
            _normalize(x)[None], kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        x = x[0] + offset
    return x[..., 0]


def density_from_logits(
    logits: jnp.ndarray, beta: jnp.ndarray, template: types.Density2DArray
) -> types.Density2DArray:
    """Symmetrise, filter and project logits, then apply the template's fixed pixels.

    The logits are squashed to the bounds of the density before filtering, so that the
    filter keeps its length scale however large they grow.
    """
    latent = dataclasses.replace(template, array=jax.nn.sigmoid(logits.astype(jnp.float64)))
    # Only the forward map is used, for which a traced `beta` is fine.
    return filter_project.filter_project(beta).to_density(
        filter_project.FilterProjectParams(
            latents=filter_project.FilterProjectLatents(latent_density=latent),
            metadata=filter_project.FilterProjectMetadata(beta=beta),
        )
    )


def make_step(config: NeuralConfig, optimizer: optax.GradientTransformation) -> Callable[..., Any]:
    """Return a jitted function evaluating the parameters and then updating them."""
    template = optimize.initial_params(config.objective())
    if template.shape != GRIDS[-1]:
        raise ValueError(f"The decoder yields {GRIDS[-1]}, but the design is {template.shape}")
    objective = optimize.make_loss(config.objective())

    def loss_fn(params: Params, beta: jnp.ndarray, weight: jnp.ndarray) -> tuple[Any, Any]:
        density = density_from_logits(decode(params), beta, template)
        loss, (enhancement, penalty) = objective(density, weight)
        return loss, (enhancement, penalty, density.array)

    @jax.jit
    def step(params: Params, state: Any, beta: jnp.ndarray, weight: jnp.ndarray) -> Any:
        (loss, aux), grad = jax.value_and_grad(loss_fn, has_aux=True)(params, beta, weight)
        updates, new_state = optimizer.update(grad, state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_state, loss, aux, optax.global_norm(grad)

    return step


def run(config: NeuralConfig, checkpoint: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Run all stages, returning the last-stage design with the best loss.

    Columns of `history` are beta, loss, the three enhancements, the penalty and the
    gradient norm. The optimiser state is carried from one stage to the next.
    """
    optimizer = optax.adam(config.learning_rate)
    step_fn = make_step(config, optimizer)
    params = init_decoder(jax.random.PRNGKey(config.seed))
    state = optimizer.init(params)
    history: list[list[float]] = []
    result: dict[str, Any] = {}
    start = time.time()
    for beta, steps, weight in config.stages():
        best = onp.inf
        for step in range(steps):
            params, state, value, aux, norm = step_fn(
                params, state, jnp.asarray(beta), jnp.asarray(weight)
            )
            loss, grad_norm = float(value), float(norm)
            enhancement, penalty, density = map(onp.asarray, aux)
            if not onp.isfinite([loss, grad_norm]).all():
                raise FloatingPointError(f"{beta=} {step=}: {loss=}, {grad_norm=}")
            history = [*history, [beta, loss, *enhancement.tolist(), float(penalty), grad_norm]]
            if loss < best:
                best = loss
                result = {"density": density, "beta": beta}
            print(
                f"beta={beta:g} step={step} loss={loss:.3f} enh={onp.round(enhancement, 2)} "
                f"pen={float(penalty):.2f} grad={grad_norm:.2e} t={time.time() - start:.0f}s",
                flush=True,
            )
            if step % CHECKPOINT_EVERY == CHECKPOINT_EVERY - 1 or step == steps - 1:
                checkpoint({**result, "history": onp.asarray(history)})
    return {**result, "history": onp.asarray(history), "runtime": time.time() - start}


def _parse_args() -> tuple[NeuralConfig, pathlib.Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in dataclasses.fields(NeuralConfig):
        name, default = "--" + field.name.replace("_", "-"), field.default
        if isinstance(default, tuple):
            parser.add_argument(name, type=type(default[0]), nargs="+", default=default)
        else:
            choices = fast_solver.SOLVERS if field.name == "solver" else None
            parser.add_argument(name, type=type(default), default=default, choices=choices)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    args = {k: tuple(v) if isinstance(v, list) else v for k, v in args.items()}
    return NeuralConfig(**args), output


def main() -> None:
    """Command-line entry point."""
    config, output = _parse_args()
    if config.num_terms < TRUSTED_NUM_TERMS:
        print(f"Warning: scores below {TRUSTED_NUM_TERMS} terms are not trustworthy.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(dataclasses.asdict(config))

    def save(data: dict[str, Any]) -> None:
        onp.savez_compressed(output, config=config_json, **data)

    save(run(config, checkpoint=save))


if __name__ == "__main__":
    main()
