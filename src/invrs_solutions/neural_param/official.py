"""Official scores: the unmodified challenge, its own eval metric, default settings, 64-bit.

This module must not import `fdfd` or `problems`, so that ceviche keeps its own solver.
Feature sizes are measured with `imageruler`, as the leaderboard does.

python -m invrs_solutions.neural_param.official results/runs metagrating --out scores
"""

import argparse
import dataclasses
import json
import pathlib
import time
from typing import Any

import jax
import numpy as np
from invrs_gym import challenges
from invrs_gym.challenges.diffract import metagrating_challenge, splitter_challenge

from invrs_solutions.neural_param import measure

OFFICIAL = "official"
METAGRATING = "metagrating"
# Other numbers of Fourier terms; their scores are cross-checks. The leaderboard scores the
# splitter with 1000 terms, not the gym's default of 800. For the metagrating, designs can
# exploit the solver's error at the default of 300 terms.
CROSS_CHECKS = {
    "diffractive_splitter": (
        "leaderboard_1000_terms",
        splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
        1000,
    ),
    METAGRATING: ("cross_check_600_terms", metagrating_challenge.METAGRATING_SIM_PARAMS, 600),
}


def power_balance(response: Any, excitation: int) -> float:
    """Return the transmitted and reflected power over the incident power.

    The last axis of the efficiencies is the polarisation of the incident light, and the
    gym gives reflected power as a negative number.
    """
    transmitted = response.transmission_efficiency[..., excitation].sum()
    return float(transmitted - response.reflection_efficiency[..., excitation].sum())


class Scorer:
    """Scores designs of one challenge."""

    def __init__(self, name: str) -> None:
        """Make the challenge with its default settings."""
        if not jax.config.jax_enable_x64:
            raise RuntimeError("Official scores need 64-bit JAX.")
        self.challenges = {OFFICIAL: challenges.BY_NAME[name]()}
        if name in CROSS_CHECKS:
            key, defaults, terms = CROSS_CHECKS[name]
            sim_params = dataclasses.replace(defaults, approximate_num_terms=terms)
            larger = challenges.BY_NAME[name](sim_params=sim_params)
            self.challenges = {**self.challenges, key: larger}
        self.excitation = int(name == METAGRATING)  # TM for the metagrating, TE otherwise.
        self._params = self.challenges[OFFICIAL].component.init(jax.random.PRNGKey(0))

    @property
    def density(self) -> Any:
        """Return the density of the challenge, for its shape, bounds and limits."""
        return self._params["density"] if isinstance(self._params, dict) else self._params

    def params(self, solid: np.ndarray, thickness: float) -> Any:
        """Return the challenge's parameters for a binary design."""
        density = self.density
        array = np.where(solid, density.upper_bound, density.lower_bound).astype(float)
        density = dataclasses.replace(density, array=jax.numpy.asarray(array))
        if not isinstance(self._params, dict):
            return density
        name = "thickness_grating"
        value = dataclasses.replace(self._params[name], array=jax.numpy.asarray(thickness))
        return {**self._params, "density": density, name: value}

    def score(self, solid: np.ndarray, thickness: float) -> dict[str, float]:
        """Return the eval metric for each setting; only `official` is an official score.

        For gratings, `<setting>_power_balance` is the transmitted and reflected power over
        the incident power. It differs from 1 by the solver's error and weak absorption.
        """
        params = self.params(solid, thickness)
        found = {}
        for key, challenge in self.challenges.items():
            response = challenge.component.response(params)[0]
            found[key] = float(challenge.eval_metric(response))
            if hasattr(response, "transmission_efficiency"):
                found[f"{key}_power_balance"] = power_balance(response, self.excitation)
        return found

    def check(self, solid: np.ndarray) -> dict[str, Any]:
        """Return the measured feature sizes and islands."""
        d = self.density
        limit = max(d.minimum_width, d.minimum_spacing)
        found = measure.measure(solid, limit, d.periodic, d.fixed_solid)
        return {**dataclasses.asdict(found), "legal": found.legal}


def score_run(scorer: Scorer, path: pathlib.Path) -> dict[str, Any]:
    """Score the legal design of a run, and its last grey design after thresholding."""
    design = np.load(path)
    middle = (scorer.density.lower_bound + scorer.density.upper_bound) / 2
    variants = {
        "legal": (design["legal"], float(design["legal_extra"])),
        "thresholded": (design["grey"] > middle, float(design["grey_extra"])),
    }
    return {
        name: {**scorer.score(solid, extra), **scorer.check(solid)}
        for name, (solid, extra) in variants.items()
    }


def main() -> None:
    """Score all runs of one challenge; `--shard i/n` takes every n-th run from i."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=pathlib.Path)
    parser.add_argument("problem")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    index, count = map(int, args.shard.split("/"))
    scorer = Scorer(args.problem)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.runs / args.problem / "compare").glob("*.npz"))
    for path in paths[index::count]:
        target = args.out / f"{args.problem}-{path.stem}.json"
        if target.exists():
            continue
        start = time.perf_counter()
        scores = score_run(scorer, path)
        target.write_text(json.dumps({"problem": args.problem, "run": path.stem, **scores}))
        seconds = time.perf_counter() - start
        print(target.stem, scores["legal"]["official"], f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
