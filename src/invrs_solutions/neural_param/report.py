"""Collect runs and official scores into `summary.json`, a table and figures.

python -m invrs_solutions.neural_param.report --runs <runs> --scores <scores> \
    --out results/neural_param
"""

import argparse
import json
import pathlib
from typing import Any

import numpy as np

from invrs_solutions.neural_param import statistics, sweep
from invrs_solutions.neural_param.parametrisations import METHODS, PIXEL
from invrs_solutions.neural_param.problems import NAMES, SPLITTER

REFERENCES = pathlib.Path(__file__).parent / "references.json"
TARGET_MARGIN = 0.1
CROSS_CHECK_KEYS = ("cross_check_600_terms", "leaderboard_1000_terms")
START, END = "<!-- table:start -->", "<!-- table:end -->"


def grey_losses(run: dict[str, Any]) -> list[float]:
    """Return the log of the loss at each step of the grey stage."""
    return [s["log_loss"] for s in run["history"] if s["stage"] == "grey"]


def load_runs(runs: pathlib.Path, scores: pathlib.Path, problem: str) -> list[dict[str, Any]]:
    """Return the comparison runs of a problem, each with its official scores."""
    rates = json.loads((runs / problem / sweep.RATES_FILE).read_text())
    found = []
    for record in sweep.load(runs, problem, sweep.COMPARE):
        task = sweep.Task(**record["task"])
        if task.learning_rate != rates[task.method]:
            continue  # From an earlier sweep, before the range of rates was extended.
        name = task.path(runs).name
        path = scores / f"{problem}-{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"There is no official score of {problem} {name}.")
        found.append({**record, "name": name, "scores": json.loads(path.read_text())})
    return found


def convergence_target(runs: list[dict[str, Any]]) -> float:
    """Return the loss that the pixel baseline typically reaches in the grey stage.

    It is 10% above the median of the lowest losses of the pixel runs. The margin matters
    where all methods approach the same lowest possible loss. A method that often fails
    cannot loosen this target.
    """
    lowest = [min(grey_losses(r)) for r in runs if r["task"]["method"] == PIXEL]
    # The upper of the two middle values, so that a majority of the pixel runs reach it.
    median = np.quantile(lowest, 0.5, method="higher")
    return float(median + np.log(1 + TARGET_MARGIN))


def summarise_method(runs: list[dict[str, Any]], target: float) -> dict[str, Any]:
    """Return the statistics of one method on one problem."""
    legal = [r["scores"]["legal"] for r in runs]
    thresholded = [r["scores"]["thresholded"] for r in runs]
    steps = [statistics.steps_to_reach(grey_losses(r), target) for r in runs]
    # Runs that never reach the target count as slower than all others.
    median_steps = float(np.median([np.inf if s is None else s for s in steps]))
    official = [s["official"] for s in legal]
    best = int(np.argmax(official))
    summary = {
        "learning_rate": runs[0]["task"]["learning_rate"],
        "steps": runs[0]["task"]["steps"],
        "num_variables": runs[0]["num_variables"],
        "num_runs": len(runs),
        "all_legal": all(s["legal"] for s in legal),
        "official": statistics.summarise(official),
        "official_scores": official,
        "best_run": runs[best]["name"],
        "best_design": legal[best],
        "median_steps_to_target": median_steps if np.isfinite(median_steps) else None,
        "runs_reaching_target": sum(s is not None for s in steps),
        "median_grey_loss": float(np.median([min(grey_losses(r)) for r in runs])),
        "mean_solid_islands": float(np.mean([s["solid_islands"] for s in legal])),
        "mean_void_regions": float(np.mean([s["void_regions"] for s in legal])),
        "median_seconds": float(np.median([r["seconds"] for r in runs])),
        "thresholded": {
            "official": statistics.summarise([s["official"] for s in thresholded]),
            "num_legal": sum(s["legal"] for s in thresholded),
            "mean_minimum_width": float(np.mean([s["minimum_width"] for s in thresholded])),
            "mean_minimum_spacing": float(np.mean([s["minimum_spacing"] for s in thresholded])),
            "mean_solid_islands": float(np.mean([s["solid_islands"] for s in thresholded])),
            "mean_void_regions": float(np.mean([s["void_regions"] for s in thresholded])),
        },
    }
    for key in CROSS_CHECK_KEYS:
        if key in legal[0]:
            scores = [s[key] for s in legal]
            default = [abs(s["official_power_balance"] - 1) for s in legal]
            larger = [abs(s[f"{key}_power_balance"] - 1) for s in legal]
            check = {
                "setting": key,
                **statistics.summarise(scores),
                "scores": scores,
                "best_official_design": scores[best],
                "largest_power_error_default": max(default),
                "largest_power_error": max(larger),
            }
            summary = {**summary, "cross_check": check}
    return summary


def summarise_problem(runs: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    """Return the statistics of all methods on one problem, and compare them."""
    target = convergence_target(runs)
    by_method = {m: [r for r in runs if r["task"]["method"] == m] for m in METHODS}
    counts = {len(group) for group in by_method.values()}
    if len(counts) != 1:
        raise ValueError(f"The methods have different numbers of runs: {counts}.")
    methods = {m: summarise_method(group, target) for m, group in by_method.items()}
    p_values = {
        m: statistics.rank_test(methods[m]["official_scores"], methods[PIXEL]["official_scores"])
        for m in METHODS
        if m != PIXEL
    }
    neural = max(methods[m]["official"]["best"] for m in METHODS if m != PIXEL)
    return {
        "required_length_px": runs[0]["scores"]["legal"]["required_length"],
        "target_log_loss": target,
        "methods": methods,
        "p_value_against_pixel": p_values,
        "reference": reference,
        "best_neural": neural,
        "neural_beats_our_record": neural > reference["our_record"],
    }


def format_p(p: float | None) -> str:
    """Return a p-value with three decimals, or `-` for the baseline itself."""
    if p is None:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def save_best_designs(summary: dict[str, Any], runs: pathlib.Path, path: pathlib.Path) -> None:
    """Save the best design of each problem and method, as `<problem>.<method>`.

    `<problem>.<method>.thickness` is the thickness of the grating, for the splitter only.
    """
    arrays: dict[str, np.ndarray] = {}
    for name, problem in summary["problems"].items():
        for method, m in problem["methods"].items():
            saved = np.load(runs / name / sweep.COMPARE / f"{m['best_run']}.npz")
            arrays = {**arrays, f"{name}.{method}": saved["legal"]}
            if name == SPLITTER:
                arrays = {**arrays, f"{name}.{method}.thickness": saved["legal_extra"]}
    np.savez_compressed(path, **arrays)


def table(summary: dict[str, Any]) -> str:
    """Return the table of all problems and methods, in Markdown."""
    lines = [
        "| Challenge | Method | Mean | Median | Best | SD | p vs pixel "
        "| Steps to pixel loss (runs) | Islands | Thresholded: mean score | Thresholded: legal "
        "| Thresholded: width/space (px) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, problem in summary["problems"].items():
        for method, m in problem["methods"].items():
            p = problem["p_value_against_pixel"].get(method)
            steps, raw, score = m["median_steps_to_target"], m["thresholded"], m["official"]
            cells = [
                f"`{name}` (min. {problem['required_length_px']} px)" if method == PIXEL else "",
                method,
                *(f"{score[key]:.4f}" for key in ("mean", "median", "best", "std")),
                format_p(p),
                f"{'-' if steps is None else f'{steps:.0f}'} ({m['runs_reaching_target']})",
                f"{m['mean_solid_islands']:.1f}",
                f"{raw['official']['mean']:.3f}",
                f"{raw['num_legal']}/{m['num_runs']}",
                f"{raw['mean_minimum_width']:.1f}/{raw['mean_minimum_spacing']:.1f}",
            ]
            lines = [*lines, "| " + " | ".join(cells) + " |"]
    return "\n".join(lines)


def cross_check_table(summary: dict[str, Any]) -> str:
    """Return the scores with more Fourier terms, which are not the gym's default setting."""
    lines = [
        "| Challenge | Setting | Method | Mean | Median | Best | SD | p vs pixel "
        "| Best official design | Largest power error: default | this setting |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, problem in summary["problems"].items():
        for method, m in problem["methods"].items():
            if "cross_check" not in m:
                continue
            check = m["cross_check"]
            pixel = problem["methods"][PIXEL]["cross_check"]["scores"]
            p = statistics.rank_test(check["scores"], pixel)
            cells = [
                f"`{name}`",
                check["setting"].replace("_", " "),
                method,
                *(f"{check[key]:.4f}" for key in ("mean", "median", "best", "std")),
                format_p(None if method == PIXEL else p),
                f"{check['best_official_design']:.4f}",
                f"{check['largest_power_error_default']:.4f}",
                f"{check['largest_power_error']:.4f}",
            ]
            lines = [*lines, "| " + " | ".join(cells) + " |"]
    return "\n".join(lines) if len(lines) > 2 else ""


def insert_table(readme: pathlib.Path, text: str) -> None:
    """Replace the part of the README between the two markers."""
    content = readme.read_text()
    if START not in content or END not in content:
        raise ValueError(f"{readme} has no markers for the table.")
    before, rest = content.split(START, 1)
    after = rest.split(END, 1)[1]
    readme.write_text(f"{before}{START}\n{text}\n{END}{after}")


def main() -> None:
    """Write the summary, the table and the figures, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=pathlib.Path, required=True)
    parser.add_argument("--scores", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    references = json.loads(REFERENCES.read_text())
    runs = {
        name: load_runs(args.runs, args.scores, name)
        for name in NAMES
        if (args.runs / name / sweep.COMPARE).exists()
    }
    problems = {
        name: {
            **summarise_problem(group, references[name]),
            "tuning": sweep.summarise_tuning(sweep.load(args.runs, name, sweep.TUNE)),
        }
        for name, group in runs.items()
    }
    summary = {"problems": problems}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    save_best_designs(summary, args.runs, args.out / "best_designs.npz")
    checks = cross_check_table(summary)
    text = table(summary) + (
        f"\n\nCross-checks, not official scores:\n\n{checks}" if checks else ""
    )
    print(text)
    readme = args.out / "README.md"
    if readme.exists():
        insert_table(readme, text)
    from invrs_solutions.neural_param import figures

    figures.write_all(runs, summary, args.runs, args.out)


if __name__ == "__main__":
    main()
