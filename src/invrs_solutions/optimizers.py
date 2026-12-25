"""Optimisation stages built from the `invrs_opt` optimisers."""

import dataclasses
from typing import Any, Callable

import invrs_opt
import optax
from invrs_opt.parameterization import filter_project

from invrs_solutions import designs

PyTree = Any

DENSITY_LBFGSB = "density_lbfgsb"
DENSITY_ADAM = "density_adam"
LEVELSET_LBFGSB = "levelset_lbfgsb"
NAMES = (DENSITY_LBFGSB, DENSITY_ADAM, LEVELSET_LBFGSB)

DEFAULT_BETAS = (4.0, 8.0, 16.0, 32.0)
DEFAULT_LEARNING_RATE = 0.02
DEFAULT_PENALTY = 1.0


@dataclasses.dataclass(frozen=True)
class Stage:
    """One optimisation stage.

    Attributes:
        label: Name used in logs.
        steps: Number of steps.
        optimizer: An `invrs_opt` optimiser acting on the stage variables.
        to_params: Maps the stage variables to physical challenge parameters.
    """

    label: str
    steps: int
    optimizer: Any
    to_params: Callable[[PyTree], PyTree]


def make_stages(
    name: str,
    steps: int,
    betas: tuple[float, ...] = DEFAULT_BETAS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    penalty: float = DEFAULT_PENALTY,
) -> list[Stage]:
    """Return the stages for optimiser `name`, sharing `steps` between them.

    The density optimisers use the filter-and-project parameterisation of
    `invrs_opt.density_lbfgsb`. The latent density is held here, rather than inside the
    optimiser, so that it can be passed on when `beta` increases.
    """
    if steps < 1:
        raise ValueError(f"`steps` must be positive, got {steps}.")
    if name == LEVELSET_LBFGSB:
        optimizer = invrs_opt.levelset_lbfgsb(penalty=penalty)
        return [Stage("levelset", steps, optimizer, lambda params: params)]
    if name not in NAMES:
        raise ValueError(f"Unknown optimizer {name!r}; expected one of {NAMES}.")
    betas = betas[:steps]
    counts = [steps // len(betas) + (i < steps % len(betas)) for i in range(len(betas))]
    return [
        Stage(f"beta={beta:g}", count, _pixel_optimizer(name, learning_rate), project(beta))
        for beta, count in zip(betas, counts, strict=True)
    ]


def project(beta: float) -> Callable[[PyTree], PyTree]:
    """Return a function that filters and projects every latent density."""
    parameterization = filter_project.filter_project(beta=beta)

    def _project(latent: Any) -> Any:
        return parameterization.to_density(
            filter_project.FilterProjectParams(
                latents=filter_project.FilterProjectLatents(latent_density=latent),
                metadata=filter_project.FilterProjectMetadata(beta=beta),
            )
        )

    return lambda variables: designs.map_densities(_project, variables)


def _pixel_optimizer(name: str, learning_rate: float) -> Any:
    if name == DENSITY_LBFGSB:
        return invrs_opt.lbfgsb()
    return invrs_opt.wrapped_optax(optax.adam(learning_rate))
