"""Generate and rank initial designs with the thin-element model."""

import argparse
import dataclasses
import json
import pathlib

import jax
import jax.numpy as jnp

from invrs_solutions.diffractive_splitter import core, optimise, thin_element

SCHEDULE = optimise.Schedule(betas=(2.0, 4.0, 8.0, 16.0), steps=(60, 60, 60, 60))


def screen_seed(seed: int, thickness_um: float, exponent: float) -> core.Params:
    """Return the binary design optimised from one random initialisation."""
    params = core.make_challenge(num_terms=100).component.init(jax.random.PRNGKey(seed))
    thickness = params[core.THICKNESS_GRATING]
    params = {
        **params,
        core.THICKNESS_GRATING: dataclasses.replace(
            thickness, array=jnp.asarray(thickness_um, thickness.array.dtype)
        ),
    }
    value_and_grad_fn = thin_element.make_value_and_grad(exponent)
    return optimise.run(params, value_and_grad_fn, SCHEDULE).best_params


def main() -> None:
    """Screens a range of seeds and saves every design with a ranking."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=8)
    parser.add_argument("--thickness-um", type=float, default=0.692)
    parser.add_argument("--exponent", type=float, default=8.0)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    ranking = []
    for seed in range(args.first_seed, args.first_seed + args.num_seeds):
        params = screen_seed(seed, args.thickness_um, args.exponent)
        binary = core.binarize(params)
        efficiency = thin_element.order_efficiencies(binary)
        entry = {
            "seed": seed,
            "thin_element_eval_metric": float(thin_element.eval_metric(efficiency)),
            "thin_element_total_efficiency": float(jnp.sum(efficiency)),
            "length_scale_px": core.length_scale(binary),
        }
        ranking.append(entry)
        core.save_params(args.out / f"seed{seed}.json", params)
        print(json.dumps(entry), flush=True)
    ranking.sort(key=lambda entry: -entry["thin_element_eval_metric"])
    name = f"ranking_{args.first_seed}.json"
    (args.out / name).write_text(json.dumps(ranking, indent=2))


if __name__ == "__main__":
    main()
