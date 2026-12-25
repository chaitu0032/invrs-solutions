"""Full-wave optimisation from a random or saved initial design."""

import argparse
import dataclasses
import json
import pathlib

import jax

from invrs_solutions.diffractive_splitter import core, optimise


def main() -> None:
    """Runs one optimisation, checkpointing after every step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=pathlib.Path, help="Design json; else random.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-terms", type=int, default=400)
    parser.add_argument("--loss", choices=("gym", "log"), default="log")
    parser.add_argument("--exponent", type=float, default=8.0)
    parser.add_argument("--optimizer", default="density_lbfgsb")
    parser.add_argument("--betas", type=float, nargs="+", default=[8.0, 16.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[20, 20])
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    schedule = optimise.Schedule(
        optimizer=args.optimizer,
        betas=tuple(args.betas),
        steps=tuple(args.steps),
        learning_rate=args.learning_rate,
        penalty=args.penalty,
    )
    challenge = core.make_challenge(args.num_terms)
    params = (
        core.load_params(args.init)
        if args.init
        else challenge.component.init(jax.random.PRNGKey(args.seed))
    )

    def callback(step: int, params: core.Params, loss: float, metric: float) -> None:
        core.save_params(args.out / "latest.json", params)
        thickness = float(params[core.THICKNESS_GRATING].array)
        print(f"{step=} {loss=:.4f} {metric=:.4f} {thickness=:.4f}", flush=True)

    result = optimise.run(
        params=params,
        value_and_grad_fn=core.make_value_and_grad(challenge, args.loss, args.exponent),
        schedule=schedule,
        max_seconds=args.max_seconds,
        callback=callback,
    )
    core.save_params(args.out / "best.json", result.best_params)
    log = {
        "schedule": dataclasses.asdict(schedule),
        "num_terms": args.num_terms,
        "loss": args.loss,
        "init": str(args.init) if args.init else f"random seed {args.seed}",
        "history": result.history,
    }
    (args.out / "log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
