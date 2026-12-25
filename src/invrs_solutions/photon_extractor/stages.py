"""Optimiser stages, and how a stage takes over from the one before it."""

import dataclasses
from typing import Any

import invrs_opt
import optax
from invrs_opt.optimizers import lbfgsb, wrapped_optax
from invrs_opt.parameterization import base, filter_project


@dataclasses.dataclass(frozen=True)
class Stage:
    """One optimiser and its step count; stages run in order (continuation).

    `optimizer` starts from a density. `resume`, if given, starts from the latent
    density of an earlier filter-and-project stage.
    """

    name: str
    optimizer: Any
    steps: int
    resume: Any | None = None


def latent_filter_project(beta: float) -> base.Density2DParameterization:
    """Return a filter-and-project scheme that starts from latents, not a density.

    invrs-opt recovers latents from a density by undoing the projection but not the
    Gaussian filter, so restarting from a density blurs the design at every stage.
    """

    def from_latents(density: Any) -> filter_project.FilterProjectParams:
        return filter_project.FilterProjectParams(
            latents=filter_project.FilterProjectLatents(latent_density=density),
            metadata=filter_project.FilterProjectMetadata(beta=beta),
        )

    return dataclasses.replace(
        filter_project.filter_project(beta=beta), from_density=from_latents
    )


def density_stage(name: str, beta: float, steps: int) -> Stage:
    """Return a `density_lbfgsb` stage that can resume from latents."""
    resume = lbfgsb.parameterized_lbfgsb(
        density_parameterization=latent_filter_project(beta), penalty=0.0
    )
    return Stage(name, invrs_opt.density_lbfgsb(beta=beta), steps, resume)


def adam_stage(name: str, learning_rate: float, beta: float, steps: int) -> Stage:
    """Return an Adam filter-and-project stage that can resume from latents."""
    opt = optax.adam(learning_rate)
    resume = wrapped_optax.parameterized_wrapped_optax(
        opt=opt, density_parameterization=latent_filter_project(beta), penalty=0.0
    )
    return Stage(name, invrs_opt.density_wrapped_optax(opt, beta=beta), steps, resume)


def latent_density(state: Any) -> Any | None:
    """Return a state's latent density, or None if it has no filter-project latents."""
    params = state.latent_params
    if not isinstance(params, filter_project.FilterProjectParams):
        return None
    return params.latents.latent_density
