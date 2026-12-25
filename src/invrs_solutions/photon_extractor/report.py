"""Writes the summary, design file and figure for a scored campaign design.

    python -m invrs_solutions.photon_extractor.report CAMPAIGN_DIR DESIGN --out RESULTS

`CAMPAIGN_DIR` is a job's `results/campaign` folder and `DESIGN` one of its runs.
Scores come from the job's `record.json`: 64-bit, unmodified challenge.
"""

import argparse
import json
import pathlib
from collections.abc import Mapping
from typing import Any

import numpy as np

from invrs_solutions.photon_extractor import plot, record

HISTORY_FIELDS = ("settings", "steps", "seconds", "stop_reason", "devices")


def find_score(report: Mapping[str, Any], sha256: str) -> dict[str, Any]:
    """Return the 64-bit score of the design with this hash."""
    if report["precision"] != "float64":
        raise ValueError("Results must be reported from 64-bit scores.")
    for row in report["designs"]:
        if row["sha256"] == sha256:
            return dict(row)
    raise ValueError(f"No score for design {sha256[:8]} in record.json.")


def load_runs(folder: pathlib.Path) -> tuple[dict[str, Any], ...]:
    """Return a run's record, preceded by the search it was fine-tuned from."""
    run = json.loads((folder / "run.json").read_text())
    parent = run["settings"].get("finished_from")
    earlier = load_runs(folder.with_name(parent)) if parent else ()
    return (*earlier, run)


def summarize(
    name: str,
    score: Mapping[str, Any],
    report: Mapping[str, Any],
    runs: tuple[dict[str, Any], ...],
    confirmed: bool,
) -> dict[str, Any]:
    """Collect the figures of a result, with how it was made and scored."""
    reference = report["reference"]
    return {
        "design": name,
        "sha256": score["sha256"],
        "eval_metric": score["eval_metric"],
        "published_record_eval_metric": report["record"],
        "published_record_rescored": reference["eval_metric"],
        "beats_record_on_official_metric": score["beats_record"],
        "ranking_confirmed_by_meep": confirmed,
        "record_claimed": bool(score["beats_record"] and confirmed),
        "solved": None,
        "solved_note": "The challenge defines no pass/fail criterion.",
        "minimum_width_nm": score["minimum_width_px"] * 5,
        "minimum_spacing_nm": score["minimum_spacing_px"] * 5,
        "metrics": {
            key: value for key, value in score.items() if key not in ("path", "sha256")
        },
        "scoring": {
            "precision": report["precision"],
            "device": report["device"],
            "versions": report["versions"],
        },
        "simulator_steps": sum(run["steps"] for run in runs),
        "optimisation_seconds": round(sum(run["seconds"] for run in runs), 1),
        "stages": [{key: run[key] for key in HISTORY_FIELDS} for run in runs],
    }


def main() -> None:
    """Write `summary.json`, `best_design.npz` and `design_and_response.png`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=pathlib.Path)
    parser.add_argument("design")
    parser.add_argument(
        "--confirmed",
        action="store_true",
        help="Meep also ranks this design above the published record",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    folder = args.campaign / args.design
    with np.load(folder / "legal.npz") as data:
        binary = data["binary"].astype(bool)
    report = json.loads((args.campaign / "record.json").read_text())
    score = find_score(report, record.design_hash(binary))
    if not score["legal"]:
        raise ValueError(f"{args.design} breaks the 50 nm limits.")
    runs = load_runs(folder)
    summary = summarize(args.design, score, report, runs, args.confirmed)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(args.out / "best_design.npz", binary=binary)
    history = [row for run in runs for row in run["history"]]
    plot.save_figure(
        args.out / "design_and_response.png",
        binary,
        history,
        score["num_terms"],
        score,
        report["reference"],
    )
    print(args.design, round(score["eval_metric"], 3), "beats:", score["beats_record"])


if __name__ == "__main__":
    main()
