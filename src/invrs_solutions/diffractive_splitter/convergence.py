"""Score designs beyond the leaderboard's accuracy, to test whether a lead is physical.

A design might exploit the error of a truncated Fourier expansion. If its lead over the
published best design is real, it remains with more Fourier terms and with other
formulations of the same method. These scores are never used to claim a record.
"""

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import fmmax
import jax
from invrs_gym.challenges.diffract import splitter_challenge

from invrs_solutions.diffractive_splitter import core

DEFAULT_FORMULATION = (
    splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS.formulation.name
)


def make_score_fn(num_terms: int, formulation: str) -> Any:
    """Return a compiled function which gives the challenge's metrics for a design.

    Without compilation, all intermediate matrices stay in memory for too long: 23 GB
    were not enough for 1600 terms.
    """
    sim_params = dataclasses.replace(
        splitter_challenge.DIFFRACTIVE_SPLITTER_SIM_PARAMS,
        approximate_num_terms=num_terms,
        formulation=fmmax.Formulation[formulation],
    )
    challenge = splitter_challenge.diffractive_splitter(sim_params=sim_params)

    def score_fn(params: core.Params) -> dict[str, jax.Array]:
        response, aux = challenge.component.response(params)
        metrics = challenge.metrics(response, params, aux)
        return {
            "eval_metric": challenge.eval_metric(response),
            "total_efficiency": metrics["total_efficiency"],
            "uniformity_error": metrics["uniformity_error"],
        }

    return jax.jit(score_fn)


def main() -> None:
    """Scores all designs with all settings, and saves the results after each one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=pathlib.Path, nargs="+")
    parser.add_argument("--num-terms", type=int, nargs="+", required=True)
    parser.add_argument("--formulations", nargs="+", default=[DEFAULT_FORMULATION])
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    scores: list[dict[str, Any]] = []
    for formulation in args.formulations:
        for num_terms in args.num_terms:
            score_fn = make_score_fn(num_terms, formulation)
            setting = {"formulation": formulation, "num_terms": num_terms}
            for path in args.designs:
                params = core.binarize(core.load_params(path))
                values = {key: float(value) for key, value in score_fn(params).items()}
                scores = [*scores, {"design": path.name, **setting, **values}]
                args.out.write_text(json.dumps(scores, indent=2))
                print(scores[-1], flush=True)


if __name__ == "__main__":
    main()
