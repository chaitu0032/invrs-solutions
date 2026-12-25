"""Challenge construction and loss functions for the meta-atom library."""

import dataclasses
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from invrs_gym.challenges import meta_atom_library
from invrs_gym.challenges.library import challenge as library
from totypes import json_utils

Params = dict[str, Any]
LossFn = Callable[[Any], jax.Array]

DEFAULT_WAVELENGTHS = (0.45, 0.55, 0.65)
LOSS_NAMES = ("gym", "relative")
RELATIVE_LOSS_NORM = 8
RELATIVE_LOSS_EFFICIENCY_WEIGHT = 0.02


def build_challenge(
    num_terms: int = 200,
    wavelengths: Sequence[float] = DEFAULT_WAVELENGTHS,
    minimum_width: int = library.MINIMUM_WIDTH,
    minimum_spacing: int = library.MINIMUM_SPACING,
) -> library.LibraryChallenge:
    """Return the challenge with the given Fourier order and wavelengths (um)."""
    sim_params = dataclasses.replace(
        library.LIBRARY_SIM_PARAMS,
        approximate_num_terms=num_terms,
        wavelength=jnp.asarray(wavelengths),
    )
    return meta_atom_library(
        minimum_width=minimum_width,
        minimum_spacing=minimum_spacing,
        sim_params=sim_params,
    )


def simulate(
    challenge: library.LibraryChallenge, params: Params, wavelength_chunk: int = 0
) -> Any:
    """Return the response, optionally simulating a few wavelengths at a time.

    With a nonzero `wavelength_chunk`, chunks are simulated in sequence and recomputed
    in the backward pass, so memory scales with the chunk size rather than with the
    number of wavelengths, at the cost of roughly one extra forward simulation.
    """
    wavelengths = challenge.component.sim_params.wavelength
    if wavelength_chunk in (0, wavelengths.size):
        return challenge.component.response(params)[0]
    if wavelengths.size % wavelength_chunk:
        raise ValueError(
            f"Got {wavelengths.size} wavelengths, not divisible into chunks of "
            f"{wavelength_chunk}."
        )

    @jax.checkpoint
    def simulate_chunk(params: Params, chunk: jax.Array) -> Any:
        return challenge.component.response(params, wavelength=chunk)[0]

    chunks = wavelengths.reshape(-1, wavelength_chunk)
    stacked = jax.lax.map(lambda chunk: simulate_chunk(params, chunk), chunks)

    def join(name: str) -> jax.Array:
        """Merge the chunk axis into the wavelength axis."""
        array = getattr(stacked, name)
        if name == "wavelength":
            return array.reshape(-1)
        moved = jnp.moveaxis(array, 0, 1)  # (atom, chunk, wavelength, polarization)
        return moved.reshape(moved.shape[0], -1, moved.shape[-1])

    names = [field.name for field in dataclasses.fields(stacked)]
    return type(stacked)(**{name: join(name) for name in names})


def relative_efficiency_loss(challenge: library.LibraryChallenge) -> LossFn:
    """Return a loss that targets the worst-case relative efficiency directly.

    A p-norm over wavelength and polarization approximates the minimum used by the
    eval metric; a small term retains pressure on the absolute efficiency.
    """
    spec = challenge.component.spec

    def loss_fn(response: Any) -> jax.Array:
        rotated = library.response_with_optimal_rotation(response, spec)
        efficiency, relative = library.metagrating_efficiency(rotated, spec)
        shortfall = 1 - jnp.stack(relative)
        worst = jnp.mean(shortfall**RELATIVE_LOSS_NORM) ** (1 / RELATIVE_LOSS_NORM)
        absolute = jnp.mean(1 - jnp.stack(efficiency))
        return worst + RELATIVE_LOSS_EFFICIENCY_WEIGHT * absolute

    return loss_fn


def build_loss(name: str, challenge: library.LibraryChallenge) -> LossFn:
    """Return the named loss function, one of `LOSS_NAMES`."""
    if name == "gym":
        return challenge.loss
    if name == "relative":
        return relative_efficiency_loss(challenge)
    raise ValueError(f"Unknown loss {name!r}, expected one of {LOSS_NAMES}.")


def peak_memory_gb() -> float | None:
    """Return the peak memory used on the default device, or `None` if unknown."""
    stats = jax.local_devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    return None if peak is None else round(peak / 1e9, 2)


def save_params(params: Params, path: pathlib.Path) -> None:
    """Serialize `params` to json, in the format used by the invrs-io leaderboard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_utils.json_from_pytree(params))


def load_params(path: pathlib.Path) -> Params:
    """Load params serialized by `save_params`, or a leaderboard solution."""
    return json_utils.pytree_from_json(path.read_text())
