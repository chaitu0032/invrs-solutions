"""Numerical models of the challenge: the official one and alternatives to it.

The physics never changes, only how it is computed. Scores from anything but the
default `Case` are not leaderboard scores.
"""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import fmmax
import jax
import jax.numpy as jnp
from invrs_gym import challenges
from invrs_gym.challenges.extractor import challenge as extractor

from invrs_solutions.photon_extractor import problem

DEFAULT_FORMULATION = extractor.EXTRACTOR_SIM_PARAMS.formulation.name


@dataclasses.dataclass(frozen=True)
class Case:
    """One choice of numerical settings; lengths are in micrometres."""

    terms: int = 1200
    formulation: str = DEFAULT_FORMULATION
    pml_um: float = 0.4
    padding_um: float = 0.25
    wavelength_um: float = 0.637


def build(case: Case) -> Any:
    """Return the challenge with this case's numerical settings."""
    return challenges.photon_extractor(
        spec=dataclasses.replace(
            extractor.EXTRACTOR_SPEC,
            width_pml=case.pml_um,
            width_padding=case.padding_um,
        ),
        sim_params=dataclasses.replace(
            extractor.EXTRACTOR_SIM_PARAMS,
            approximate_num_terms=case.terms,
            formulation=fmmax.Formulation[case.formulation],
            wavelength=case.wavelength_um,
        ),
    )


def averaged_value_and_grad_fn(models: Sequence[Any]) -> Callable[..., Any]:
    """Return a function like `problem.value_and_grad_fn`'s, averaged over models.

    A design that scores well in several models does not rely on the errors of one.
    The models run one after another, so memory does not grow with their number.
    """
    steps = tuple(problem.value_and_grad_fn(model) for model in models)

    def averaged(params: Any) -> Any:
        total = steps[0](params)
        for step in steps[1:]:
            total = jax.tree_util.tree_map(jnp.add, total, step(params))
        return jax.tree_util.tree_map(lambda x: x / len(steps), total)

    return averaged
