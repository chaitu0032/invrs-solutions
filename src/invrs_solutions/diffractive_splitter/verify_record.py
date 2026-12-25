"""Check whether designs beat the published record, under the challenge's own rules.

Every design is scored by the unmodified challenge and its own `eval_metric`, in 64-bit,
with both the challenge's default number of Fourier terms and the leaderboard's. The
published best design is scored in the same way. A record needs a higher metric than the
published design at both settings, and must also exceed the published value itself.
"""

import argparse
import dataclasses
import hashlib
import json
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
from invrs_gym.challenges.diffract import splitter_challenge
from totypes import types

from invrs_solutions.diffractive_splitter import core

PUBLISHED_EVAL_METRIC = 0.5963981419901039
SETTINGS = {
    "default": splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
    "leaderboard": dataclasses.replace(
        splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
        approximate_num_terms=core.LEADERBOARD_NUM_TERMS,
    ),
}


def constraint_violations(params: core.Params) -> list[str]:
    """Return a description of every violated constraint of the challenge."""
    violations = []
    seed = splitter_challenge.diffractive_splitter().component.init(
        jax.random.PRNGKey(0)
    )
    if set(params) != set(seed):
        return [f"unexpected parameters {sorted(params)}"]
    density = params[core.DENSITY]
    if density.shape != seed[core.DENSITY].shape:
        return [f"density has shape {density.shape}"]
    if not bool(jnp.all((density.array == 0) | (density.array == 1))):
        violations.append("density is not binary")
    for name, value in params.items():
        reference = seed[name]
        if isinstance(value, types.BoundedArray) and not (
            reference.lower_bound <= float(value.array) <= reference.upper_bound
        ):
            violations.append(f"{name} is out of bounds")
    width, spacing = core.length_scale(params)
    if width < seed[core.DENSITY].minimum_width:
        violations.append(f"minimum width is {width} px")
    if spacing < seed[core.DENSITY].minimum_spacing:
        violations.append(f"minimum spacing is {spacing} px")
    return violations


def score(params: core.Params) -> dict[str, dict[str, float]]:
    """Return the challenge's metrics for each of the settings."""
    results = {}
    for name, sim_params in SETTINGS.items():
        challenge = splitter_challenge.diffractive_splitter(sim_params=sim_params)
        response, aux = challenge.component.response(params)
        metrics = challenge.metrics(response, params, aux)
        results[name] = {
            "eval_metric": float(challenge.eval_metric(response)),
            **{key: float(value) for key, value in metrics.items()},
        }
    return results


def verify(path: pathlib.Path, reference: dict[str, dict[str, float]]) -> dict:
    """Return the scores of one design, and whether they are a record."""
    params = core.binarize(core.load_params(path))
    violations = constraint_violations(params)
    scores = score(params)
    beats_reference = all(
        scores[name]["eval_metric"] > reference[name]["eval_metric"]
        for name in SETTINGS
    )
    beats_published = scores["leaderboard"]["eval_metric"] > PUBLISHED_EVAL_METRIC
    return {
        "design": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "length_scale_px": core.length_scale(params),
        "violations": violations,
        "scores": scores,
        "is_record": beats_reference and beats_published and not violations,
    }


def main() -> None:
    """Verifies all given designs and saves the results after each one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=pathlib.Path, nargs="+")
    parser.add_argument("--reference", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    reference = score(core.load_params(args.reference))
    results: dict[str, Any] = {
        "platform": jax.devices()[0].device_kind,
        "published_eval_metric": PUBLISHED_EVAL_METRIC,
        "reference": reference,
        "designs": [],
    }
    print("reference", {k: v["eval_metric"] for k, v in reference.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path in args.designs:
        result = verify(path, reference)
        results = {**results, "designs": [*results["designs"], result]}
        args.out.write_text(json.dumps(results, indent=2))
        metrics = {k: round(v["eval_metric"], 5) for k, v in result["scores"].items()}
        print(path, metrics, result["violations"], result["is_record"], flush=True)


if __name__ == "__main__":
    main()
