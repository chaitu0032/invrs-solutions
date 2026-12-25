"""Optimise the metalens with invrs-opt, using the symmetry-reduced solver.

Example:
    python -m invrs_solutions.metalens.optimize --optimizer density_lbfgsb \
        --betas 2 4 8 16 --steps 40 30 30 20 --output run.npz
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any, Callable

import invrs_opt
import jax
import jax.numpy as jnp
import numpy as onp
import optax
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from invrs_opt.optimizers import wrapped_optax
from invrs_opt.parameterization import filter_project
from totypes import types

from invrs_solutions.metalens import fast_solver, length_scale

OPTIMIZERS = ("density_lbfgsb", "density_adam", "levelset_lbfgsb")
LOSSES = ("official", "softmin")


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """Settings of one optimisation run.

    Attributes:
        optimizer: One of `OPTIMIZERS`.
        betas: Projection sharpness of each stage (density optimisers).
        steps: Number of steps of each stage; same length as `betas`.
        loss: `official`, or `softmin` for a log-sum-exp whose gradient is exact.
        softmin_scale: Smoothing of the `softmin` loss, in enhancement units.
        learning_rate: Adam learning rate.
        penalty: Levelset constraint penalty.
        seed: Seed of the official noisy initialiser.
        minimum_width: Minimum width and spacing, in 20 nm pixels.
        num_terms: Fourier terms, in the official (two-sided) count.
        num_layers: Number of z-slices.
        solver: One of `fast_solver.SOLVERS`.
        init_file: Optional `.npz` (key `density`) or `.csv` initial design.
        length_weights: Weight of the length-scale penalty in each stage; a single
            value applies to all stages.
        length_px: Minimum width and spacing targeted by the penalty.
    """

    optimizer: str = "density_lbfgsb"
    betas: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
    steps: tuple[int, ...] = (40, 30, 30, 20)
    loss: str = "official"
    softmin_scale: float = 1.0
    learning_rate: float = 0.02
    penalty: float = 1.0
    seed: int = 0
    minimum_width: int = metalens_challenge.MINIMUM_WIDTH
    num_terms: int = 280
    num_layers: int = 25
    solver: str = "general"
    init_file: str | None = None
    length_weights: tuple[float, ...] = (0.0,)
    length_px: int = 5

    def __post_init__(self) -> None:
        if self.optimizer not in OPTIMIZERS or self.loss not in LOSSES:
            raise ValueError(f"Unknown optimizer or loss: {self.optimizer}, {self.loss}")
        if len(self.betas) != len(self.steps):
            raise ValueError("`betas` and `steps` must have equal length.")
        if len(self.length_weights) not in (1, len(self.betas)):
            raise ValueError("`length_weights` needs one value, or one per stage.")


def load_density(path: str | pathlib.Path) -> onp.ndarray:
    """Load a density array from a `.npz` or `.csv` file."""
    if str(path).endswith(".csv"):
        return onp.loadtxt(path, delimiter=",")
    with onp.load(path) as data:
        return onp.asarray(data["density"])


def initial_params(config: RunConfig) -> types.Density2DArray:
    """Return initial parameters from the challenge initialiser or a file."""
    challenge = metalens_challenge.metalens(
        minimum_width=config.minimum_width, minimum_spacing=config.minimum_width
    )
    params = challenge.component.init(jax.random.PRNGKey(config.seed))
    if config.init_file is not None:
        array = load_density(config.init_file)
        if array.shape != params.array.shape:
            raise ValueError(f"Expected shape {params.array.shape}, got {array.shape}")
        params = dataclasses.replace(params, array=jnp.asarray(array))
    return dataclasses.replace(params, array=jnp.asarray(params.array, jnp.float64))


def make_loss(config: RunConfig) -> Callable[..., tuple[Any, Any]]:
    """Return a function of params and penalty weight giving `(loss, (enh, penalty))`."""
    sim = fast_solver.FastSimParams(
        config.num_terms,
        config.num_layers,
        solver=config.solver,
        vectorized=fast_solver.on_gpu(),
    )

    def loss_fn(params: types.Density2DArray, weight: float) -> tuple[jnp.ndarray, Any]:
        enhancement = fast_solver.enhancement_ex(params.array, sim)
        if config.loss == "official":
            loss = fast_solver.loss_from_enhancement(enhancement)
        else:
            scale = config.softmin_scale
            loss = scale * jax.nn.logsumexp(-enhancement / scale)
        penalty = length_scale.length_scale_penalty(params.array, config.length_px)
        return loss + weight * penalty, (enhancement, penalty)

    return loss_fn


def _adam(config: RunConfig, beta: float, from_latents: bool = False) -> Any:
    """Return `invrs_opt.density_wrapped_optax` with Adam.

    With `from_latents`, the array given to `init` is taken as the latent density itself,
    which avoids inverting the projection.
    """
    parameterization = filter_project.filter_project(beta=beta)
    if from_latents:
        metadata = filter_project.FilterProjectMetadata(beta=beta)

        def from_density(density: types.Density2DArray) -> filter_project.FilterProjectParams:
            latents = filter_project.FilterProjectLatents(latent_density=density)
            return filter_project.FilterProjectParams(latents=latents, metadata=metadata)

        parameterization = dataclasses.replace(parameterization, from_density=from_density)
    return wrapped_optax.parameterized_wrapped_optax(
        opt=optax.adam(config.learning_rate),
        density_parameterization=parameterization,
        penalty=0.0,
    )


def make_optimizer(config: RunConfig, beta: float) -> Any:
    """Return the invrs-opt optimiser for one stage."""
    if config.optimizer == "density_lbfgsb":
        return invrs_opt.density_lbfgsb(beta=beta)
    if config.optimizer == "density_adam":
        return _adam(config, beta)
    return invrs_opt.levelset_lbfgsb(penalty=config.penalty)


def _carry_latents(state: Any, beta: float) -> types.Density2DArray:
    """Return params from which a new stage at `beta` recovers the same latents.

    The filter-project parameterisation initialises latents by inverting only the
    projection. Applying the new projection to the old latents makes this exact, so
    raising beta sharpens a design without filtering it a second time.
    """
    latent = state.latent_params.latents.latent_density
    normalized = 2 * jnp.asarray(latent.array) - 1
    array = 0.5 + 0.5 * jnp.tanh(beta * normalized) / jnp.tanh(beta)
    return dataclasses.replace(latent, array=array)


def start_stage(
    config: RunConfig, beta: float, state: Any, params: types.Density2DArray
) -> tuple[Any, Any]:
    """Return the optimiser of a stage and its state, continuing from an earlier `state`.

    Args:
        config: Run settings.
        beta: Projection sharpness of the new stage.
        state: Final state of the previous stage, or `None` to start from `params`.
        params: Starting design, used only without a previous state.
    """
    optimizer = make_optimizer(config, beta)
    if state is None:
        return optimizer, optimizer.init(params)
    if config.optimizer == "density_adam":
        # Inverting the projection gives infinite latents where `tanh` rounds to one.
        # L-BFGS-B clips these to its bounds, but Adam would turn them into NaN.
        latent = state.latent_params.latents.latent_density
        return optimizer, _adam(config, beta, from_latents=True).init(latent)
    if config.optimizer == "density_lbfgsb":
        return optimizer, optimizer.init(_carry_latents(state, beta))
    return optimizer, optimizer.init(optimizer.params(state))


def run(config: RunConfig, checkpoint: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Run all stages, returning the last-stage design with the best loss."""
    value_and_grad = jax.jit(jax.value_and_grad(make_loss(config), has_aux=True))
    params = initial_params(config)
    history: list[list[float]] = []
    start = time.time()
    result: dict[str, Any] = {}
    state = None
    weights = config.length_weights
    weights = weights * len(config.betas) if len(weights) == 1 else weights
    for beta, steps, weight in zip(config.betas, config.steps, weights):
        optimizer, state = start_stage(config, beta, state, params)
        best = -onp.inf
        for step in range(steps):
            params = optimizer.params(state)
            (value, (enhancement, penalty)), grad = value_and_grad(params, weight)
            history = history + [[beta, float(value), *map(float, enhancement), float(penalty)]]
            if -float(value) > best:
                best = -float(value)
                result = {"density": onp.asarray(params.array), "beta": beta}
            print(
                f"beta={beta:g} step={step} loss={float(value):.3f} "
                f"enh={onp.round(onp.asarray(enhancement), 2)} pen={float(penalty):.2f} t={time.time() - start:.0f}s",
                flush=True,
            )
            if step % 10 == 9 or step == steps - 1:
                checkpoint({**result, "history": onp.asarray(history)})
            state = optimizer.update(grad=grad, value=value, params=params, state=state)
    return {**result, "history": onp.asarray(history), "runtime": time.time() - start}


def _parse_args() -> tuple[RunConfig, pathlib.Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in dataclasses.fields(RunConfig):
        name = "--" + field.name.replace("_", "-")
        if isinstance(field.default, tuple):
            item_type = type(field.default[0])
            parser.add_argument(name, type=item_type, nargs="+", default=field.default)
        else:
            item_type = str if field.default is None else type(field.default)
            parser.add_argument(name, type=item_type, default=field.default)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    args = {k: tuple(v) if isinstance(v, list) else v for k, v in args.items()}
    return RunConfig(**args), output


def main() -> None:
    """Command-line entry point."""
    config, output = _parse_args()
    output.parent.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(dataclasses.asdict(config))

    def save(data: dict[str, Any]) -> None:
        onp.savez_compressed(output, config=config_json, **data)

    save(run(config, checkpoint=save))


if __name__ == "__main__":
    main()
