"""Shrinks fine-tuned designs a little and keeps the copy that leads in two solvers.

    python -m invrs_solutions.photon_extractor.shrink CAMPAIGN_DIR --reference RECORD.json

The gym's default settings place a resonance about 16 nm away from where Meep and the
gym's plain formulation place it. A slightly smaller design scores well in all of them.
The chosen copy has the largest worst-case lead over the reference design, and becomes
a run folder of its own, ready for `record` and `report`.
"""

import argparse
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import numpy as np

from invrs_solutions.photon_extractor import fabrication, models, problem
from invrs_solutions.photon_extractor.rescale import rescaled

FACTORS = (1.0, 0.99, 0.985, 0.98, 0.975)
FORMULATIONS = (models.DEFAULT_FORMULATION, "FFT")  # Official, then plain.


def worst_lead(scores: Sequence[float], reference: Sequence[float]) -> float:
    """Return the smallest ratio of a design's scores to the reference's."""
    return min(ours / theirs for ours, theirs in zip(scores, reference, strict=True))


def choose(
    scores: Mapping[str, Sequence[float]], reference: Sequence[float]
) -> tuple[str, float]:
    """Return the design with the largest worst-case lead, and that lead."""
    if not scores:
        raise ValueError("No legal fine-tuned design to choose from.")
    best = max(scores, key=lambda name: worst_lead(scores[name], reference))
    return best, worst_lead(scores[best], reference)


def copies(
    folders: Sequence[pathlib.Path], factors: Sequence[float], seed: Any
) -> dict[str, tuple[pathlib.Path, float, np.ndarray]]:
    """Return the legal scaled copies of each run's design: source, factor, pattern."""
    limits = (seed.minimum_width, seed.minimum_spacing, seed.periodic)
    made: dict[str, tuple[pathlib.Path, float, np.ndarray]] = {}
    for folder in folders:
        design = problem.load_array(folder / "legal.npz")
        for factor in factors:
            density = design if factor == 1 else rescaled(design, factor)
            result = fabrication.legalize(density, np.asarray(seed.fixed_void), *limits)
            if result.binary is None:
                print(f"{folder.name} x{factor:g}: {result.method}", flush=True)
                continue
            name = f"{folder.name}_x{factor:g}"
            made = {**made, name: (folder, factor, result.binary)}
    return made


def save_copy(
    out: pathlib.Path, source: pathlib.Path, factor: float, design: np.ndarray
) -> None:
    """Write a copy as a run folder that names the run it came from."""
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "legal.npz", binary=design)
    run = {
        "settings": {"finished_from": source.name, "scaled_by": factor},
        "steps": 0,
        "seconds": 0.0,
        "stop_reason": "completed",
        "devices": [str(device) for device in jax.devices()],
        "history": [],
    }
    (out / "run.json").write_text(json.dumps(run, indent=1))


def main() -> None:
    """Score all copies in both formulations and save the most convincing one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=pathlib.Path)
    parser.add_argument("--reference", type=pathlib.Path, required=True)
    parser.add_argument("--factors", type=float, nargs="+", default=FACTORS)
    parser.add_argument("--terms", type=int, default=1200, help="lower only in tests")
    args = parser.parse_args()
    built = tuple(models.build(models.Case(args.terms, name)) for name in FORMULATIONS)
    challenge = built[0]
    metrics = tuple(
        jax.jit(lambda p, m=model: m.eval_metric(m.component.response(p)[0]))
        for model in built
    )

    def score(design: np.ndarray) -> list[float]:
        params = problem.place(design.astype(np.float32), challenge)
        return [float(metric(params)) for metric in metrics]

    folders = sorted(
        path.parent
        for path in args.campaign.glob("finished_*/legal.npz")
        if (path.parent / "design.npz").exists()  # Not a copy from an earlier run.
    )
    made = copies(folders, args.factors, challenge.component.seed_density)
    reference = score(problem.load_array(args.reference))
    print("reference", [round(value, 2) for value in reference], flush=True)
    scores: dict[str, list[float]] = {}
    for name, (_, _, design) in made.items():
        scores = {**scores, name: score(design)}
        print(name, [round(value, 2) for value in scores[name]], flush=True)
    best, lead = choose(scores, reference)
    save_copy(args.campaign / best, *made[best])
    summary = {
        "formulations": FORMULATIONS,
        "reference": reference,
        "scores_32bit": scores,
        "chosen": best,
        "worst_case_lead": lead,
    }
    (args.campaign / "shrink.json").write_text(json.dumps(summary, indent=1))
    print("CHOSEN", best, f"{100 * (lead - 1):+.1f}% in the worse formulation")


if __name__ == "__main__":
    main()
