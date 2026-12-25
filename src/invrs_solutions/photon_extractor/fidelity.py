"""Scores saved or published designs at chosen fidelities, one after another."""

import argparse
import json
import pathlib
import time

from invrs_solutions.photon_extractor import guard, problem


def design_name(path: pathlib.Path) -> str:
    """Name a run by its folder, a published design by its hash, others by file."""
    if path.suffix != ".npz":
        return path.stem.split("_")[-1][:8]
    return path.parent.name if path.stem in ("design", "legal") else path.stem


def main() -> None:
    """Score every design at every term count, saving after each evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", nargs="+", type=pathlib.Path)
    parser.add_argument("--terms", type=int, nargs="+", default=[200, 300, 400])
    parser.add_argument("--grid", type=float, default=0.01)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    designs = {design_name(path): problem.load_array(path) for path in args.designs}
    rows: tuple[dict, ...] = ()
    for terms in args.terms:
        for name, array in designs.items():
            with guard.simulation_slot():
                start = time.time()
                challenge = problem.make_challenge(terms, args.grid)
                design = problem.binarize(problem.place(array, challenge))
                metrics = problem.evaluate(design, challenge)
                seconds = round(time.time() - start, 1)
            rss = round(guard.peak_rss_gb(), 2)
            rows = (
                *rows,
                {"design": name, "seconds": seconds, "rss_gb": rss, **metrics},
            )
            args.out.write_text(json.dumps(rows, indent=1))
            print(
                name, terms, round(metrics["eval_metric"], 3), seconds, rss, flush=True
            )
            if guard.memory_exceeded():
                print("memory limit reached; stopping")
                return


if __name__ == "__main__":
    main()
