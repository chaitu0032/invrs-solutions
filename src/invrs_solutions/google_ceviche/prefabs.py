"""The google/ceviche-challenges prefabs, as invrs-gym challenge objects.

`ceviche_challenges` defines devices but no targets, minimum feature size or solution
criterion. The transmission windows used here are those of the matching invrs-gym ceviche
challenge, and the feature sizes are our choice of 100-120 nm.
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import ceviche_challenges as cc
import ceviche_challenges.beam_splitter.prefabs as splitter_prefabs
import ceviche_challenges.mode_converter.prefabs as converter_prefabs
import ceviche_challenges.waveguide_bend.prefabs as bend_prefabs
import ceviche_challenges.wdm.model as wdm_model
import ceviche_challenges.wdm.prefabs as wdm_prefabs
from invrs_gym.challenges.ceviche import challenge as gym_ceviche
from invrs_gym.challenges.ceviche import defaults

PREFIX = "google_"


@dataclasses.dataclass(frozen=True)
class Prefab:
    """A device prefab with the target window and feature size applied to it.

    Attributes:
        model: The `ceviche_challenges` model class.
        spec: Function returning the device specification.
        sim_params: Function returning the simulation parameters.
        lower_bound: Lower bound on the power into each port.
        upper_bound: Upper bound on the power into each port.
        minimum_pixels: Minimum width and spacing, in pixels of the simulation grid.
        symmetries: Symmetries imposed on the design.
    """

    model: Any
    spec: Callable[[], Any]
    sim_params: Callable[[], Any]
    lower_bound: Any
    upper_bound: Any
    minimum_pixels: int
    symmetries: tuple[str, ...] = ()


def _bend(spec: Callable[[], Any]) -> Prefab:
    return Prefab(
        model=cc.waveguide_bend.model.WaveguideBendModel,
        spec=spec,
        sim_params=bend_prefabs.waveguide_bend_sim_params,
        lower_bound=defaults.WAVEGUIDE_BEND_TRANSMISSION_LOWER_BOUND,
        upper_bound=defaults.WAVEGUIDE_BEND_TRANSMISSION_UPPER_BOUND,
        minimum_pixels=2,
        symmetries=defaults.WAVEGUIDE_BEND_SYMMETRIES,
    )


def _converter(spec: Callable[[], Any]) -> Prefab:
    return Prefab(
        model=cc.mode_converter.model.ModeConverterModel,
        spec=spec,
        sim_params=converter_prefabs.mode_converter_sim_params,
        lower_bound=defaults.MODE_CONVERTER_TRANSMISSION_LOWER_BOUND,
        upper_bound=defaults.MODE_CONVERTER_TRANSMISSION_UPPER_BOUND,
        minimum_pixels=2,
    )


PREFABS = {
    "google_waveguide_bend_1um": _bend(bend_prefabs.waveguide_bend_1umx1um_spec),
    "google_waveguide_bend_2um": _bend(bend_prefabs.waveguide_bend_2umx2um_spec),
    "google_waveguide_bend_3um": _bend(bend_prefabs.waveguide_bend_3umx3um_spec),
    "google_beam_splitter_pico": Prefab(
        model=cc.beam_splitter.model.BeamSplitterModel,
        spec=splitter_prefabs.pico_splitter_spec,
        sim_params=splitter_prefabs.pico_splitter_sim_params,
        lower_bound=defaults.BEAM_SPLITTER_TRANSMISSION_LOWER_BOUND,
        upper_bound=defaults.BEAM_SPLITTER_TRANSMISSION_UPPER_BOUND,
        minimum_pixels=3,
        symmetries=defaults.BEAM_SPLITTER_SYMMETRIES,
    ),
    "google_mode_converter_12": _converter(converter_prefabs.mode_converter_spec_12),
    "google_mode_converter_13": _converter(converter_prefabs.mode_converter_spec_13),
    "google_mode_converter_23": _converter(converter_prefabs.mode_converter_spec_23),
    "google_wdm": Prefab(
        model=wdm_model.WdmModel,
        spec=wdm_prefabs.wdm_spec,
        sim_params=wdm_prefabs.wdm_sim_params,
        lower_bound=defaults.WDM_TRANSMISSION_LOWER_BOUND,
        upper_bound=defaults.WDM_TRANSMISSION_UPPER_BOUND,
        minimum_pixels=3,
    ),
}


def make(name: str) -> gym_ceviche.CevicheChallenge:
    """Return the challenge for a prefab."""
    if name not in PREFABS:
        raise ValueError(f"Unknown prefab {name!r}; expected one of {sorted(PREFABS)}.")
    prefab = PREFABS[name]
    return gym_ceviche.CevicheChallenge(
        component=gym_ceviche.CevicheComponent(
            ceviche_model=prefab.model(params=prefab.sim_params(), spec=prefab.spec()),
            density_initializer=gym_ceviche.density_initializer,
            minimum_width=prefab.minimum_pixels,
            minimum_spacing=prefab.minimum_pixels,
            symmetries=prefab.symmetries,
        ),
        transmission_lower_bound=prefab.lower_bound,
        transmission_upper_bound=prefab.upper_bound,
    )
