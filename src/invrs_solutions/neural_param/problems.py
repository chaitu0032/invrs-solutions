"""The challenges of the comparison, behind one interface for the search."""

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym import challenges
from invrs_gym.challenges.diffract import splitter_challenge
from jax.scipy.special import logsumexp
from totypes import types

LIGHTWEIGHT = (
    "ceviche_lightweight_waveguide_bend",
    "ceviche_lightweight_beam_splitter",
    "ceviche_lightweight_mode_converter",
)
FULL = ("ceviche_waveguide_bend", "ceviche_beam_splitter")
METAGRATING = "metagrating"
SPLITTER = "diffractive_splitter"
NAMES = (*LIGHTWEIGHT, *FULL, METAGRATING, SPLITTER)

DENSITY, THICKNESS = "density", "thickness_grating"
SPLITTER_COARSE_TERMS = 500
"""Fourier terms of the early search; fewer are not a usable proxy of the score."""
SPLITTER_EXPONENT = 16.0
LOSS_FLOOR = 1e-12


@dataclasses.dataclass(frozen=True)
class Outcome:
    """One simulation: the log of the loss, the eval metric, and the loss's gradients."""

    log_loss: float
    eval_metric: float
    array_grad: np.ndarray
    extra_grad: float


@dataclasses.dataclass(frozen=True)
class Problem:
    """A challenge as a function of its density array and at most one extra scalar.

    `simulate(array, extra, coarse)` returns an `Outcome`. `extra` is the thickness of the
    splitter's grating, and has no effect elsewhere.
    """

    name: str
    template: Any
    simulate: Callable[[Any, float, bool], Outcome]
    extra_bounds: tuple[float, float] | None = None
    extra_start: float = 0.0

    @property
    def length_px(self) -> int:
        """Return the minimum feature size that the challenge asks for."""
        return max(self.template.minimum_width, self.template.minimum_spacing)


def is_ceviche(name: str) -> bool:
    """Return whether the challenge is simulated by ceviche, on the CPU."""
    return name.startswith("ceviche_")


def density_of(params: Any) -> Any:
    """Return the density among the parameters of a challenge."""
    return params[DENSITY] if isinstance(params, dict) else params


def with_design(params: Any, array: Any, extra: Any) -> Any:
    """Return `params` with another density array and, for the splitter, thickness."""
    if not isinstance(params, dict):
        return dataclasses.replace(params, array=array)
    return {
        **params,
        DENSITY: dataclasses.replace(params[DENSITY], array=array),
        THICKNESS: dataclasses.replace(params[THICKNESS], array=extra),
    }


def make(name: str) -> Problem:
    """Return the named problem. Ceviche problems need 64-bit JAX."""
    if name not in NAMES:
        raise ValueError(f"Unknown problem {name!r}; expected one of {NAMES}.")
    if is_ceviche(name):
        return _make_ceviche(name)
    challenge = challenges.BY_NAME[name]()
    params = challenge.component.init(jax.random.PRNGKey(0))
    fine = _compile(challenge, params, _splitter_loss if name == SPLITTER else None)
    if name == METAGRATING:
        return Problem(name, params, lambda a, e, coarse: _outcome(fine, a, e))
    sim_params = dataclasses.replace(
        splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
        approximate_num_terms=SPLITTER_COARSE_TERMS,
    )
    cheap = challenges.BY_NAME[name](sim_params=sim_params)
    rough = _compile(cheap, params, _splitter_loss)
    thickness: types.BoundedArray = params[THICKNESS]
    return Problem(
        name,
        params[DENSITY],
        lambda a, e, coarse: _outcome(rough if coarse else fine, a, e),
        extra_bounds=(float(thickness.lower_bound), float(thickness.upper_bound)),
        extra_start=float(thickness.array),
    )


def _make_ceviche(name: str) -> Problem:
    from invrs_solutions.neural_param import fdfd

    if not jax.config.jax_enable_x64:
        raise RuntimeError("Ceviche problems need 64-bit JAX.")
    challenge = challenges.BY_NAME[name]()
    fdfd.install(len(challenge.component.ceviche_model.output_wavelengths))
    params = challenge.component.init(jax.random.PRNGKey(0))
    compiled = _compile(challenge, params, None)
    return Problem(name, params, lambda a, e, coarse: _outcome(compiled, a, e))


def _compile(challenge: Any, params: Any, loss: Callable | None) -> Callable:
    """Return the compiled gradient of the log of the loss, with the eval metric.

    The logarithm keeps the size of the gradients similar while the loss falls by orders
    of magnitude. Without `loss`, the loss is the challenge's own.
    """

    def log_loss(array: Any, extra: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
        response, _ = challenge.component.response(with_design(params, array, extra))
        if loss is None:
            value = jnp.log(challenge.loss(response) + LOSS_FLOOR)
        else:
            value = loss(response)
        return value, challenge.eval_metric(response)

    return jax.jit(jax.value_and_grad(log_loss, argnums=(0, 1), has_aux=True))


def _splitter_loss(response: Any) -> jnp.ndarray:
    """Return a smooth substitute of `-log(eval_metric)` of the splitter.

    The metric depends only on the sum, minimum and maximum of the efficiencies. Smooth
    means replace the extrema. The challenge's own loss is flat near its window, and gave
    poor designs in `invrs_solutions/diffractive_splitter`.
    """
    efficiency = splitter_challenge.extract_orders_for_splitting(
        response.transmission_efficiency,
        expansion=response.expansion,
        splitting=splitter_challenge.SPLITTING,
        polarization=splitter_challenge.POLARIZATION,
    )
    logs = jnp.log(efficiency + 1e-6).flatten()
    count = jnp.log(logs.size)
    highest = (logsumexp(SPLITTER_EXPONENT * logs) - count) / SPLITTER_EXPONENT
    lowest = -(logsumexp(-SPLITTER_EXPONENT * logs) - count) / SPLITTER_EXPONENT
    uniformity = jnp.log(2.0) + lowest - jnp.logaddexp(highest, lowest)
    return -(jnp.log(jnp.sum(efficiency)) + uniformity)


def _outcome(function: Callable, array: Any, extra: float) -> Outcome:
    dtype = jnp.zeros(()).dtype
    values = jnp.asarray(array, dtype), jnp.asarray(extra, dtype)
    (loss, metric), (array_grad, extra_grad) = function(*values)
    outcome = Outcome(float(loss), float(metric), np.asarray(array_grad), float(extra_grad))
    if not (np.isfinite([outcome.log_loss, outcome.eval_metric, outcome.extra_grad]).all()):
        raise FloatingPointError(f"The simulation gave {loss=}, {metric=}, {extra_grad=}.")
    if not np.isfinite(outcome.array_grad).all():
        raise FloatingPointError("The gradient of the loss is not finite.")
    return outcome
