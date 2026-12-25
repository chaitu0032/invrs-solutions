"""Plot a design with its broadband response, and rank it on the leaderboard."""

import argparse
import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from invrs_solutions.meta_atom_library import evaluate, problem  # noqa: E402

BEST_PUBLISHED = 0.9513925529655229
RHCP_COLOR = "#2a6fbb"
LHCP_COLOR = "#d1602b"


def leaderboard_rank(metric: float, leaderboard: pathlib.Path) -> tuple[int, int]:
    """Return the rank `metric` would take, and the number of published entries."""
    lines = leaderboard.read_text().splitlines()
    entries = [dict(kv.split("=", 1) for kv in line.split(", ")) for line in lines]
    published = [float(entry["eval_metric"]) for entry in entries]
    return 1 + sum(value > metric for value in published), len(published)


def _plot_response(ax: Any, metrics: dict[str, Any], kind: str, title: str) -> None:
    """Plot per-wavelength efficiency for both circular polarizations."""
    wavelengths_nm = 1000 * np.asarray(metrics["wavelengths_um"])
    for handedness, color, style in (
        ("rhcp", RHCP_COLOR, "o-"),
        ("lhcp", LHCP_COLOR, "s--"),
    ):
        values = metrics[f"metagrating_{kind}_{handedness}"]
        ax.plot(wavelengths_nm, values, style, color=color, label=handedness.upper())
    ax.set(xlabel="Wavelength (nm)", ylabel=title, ylim=(0, 1))
    ax.grid(alpha=0.25)


def plot_design(
    params: problem.Params, metrics: dict[str, Any], path: pathlib.Path
) -> None:
    """Save a figure of the binarized meta-atoms and the metagrating response."""
    atoms = np.asarray(evaluate.binarize(params)["density"].array)
    figure = plt.figure(figsize=(11, 5.2), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=(1, 2))
    for i, (ax, atom) in enumerate(zip(top.subplots(1, len(atoms)), atoms, strict=True)):
        ax.imshow(atom, cmap="Greys", vmin=0, vmax=1.4)
        ax.set(xticks=[], yticks=[], title=f"atom {i}")
    left, right = bottom.subplots(1, 2)
    _plot_response(left, metrics, "relative_efficiency", "Relative efficiency")
    left.axhline(
        BEST_PUBLISHED, color="0.4", lw=1, ls=":", label="best published minimum"
    )
    left.legend(loc="lower left")
    _plot_response(right, metrics, "efficiency", "Absolute efficiency")
    figure.suptitle(
        f"Meta-atom library: minimum relative efficiency {metrics['eval_metric']:.4f}"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main() -> None:
    """Plot a design from the command line, optionally printing its rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("metrics", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--leaderboard", type=pathlib.Path)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    plot_design(problem.load_params(args.design), metrics, args.output)
    if args.leaderboard:
        rank, total = leaderboard_rank(metrics["eval_metric"], args.leaderboard)
        print(f"rank {rank} against {total} published entries")


if __name__ == "__main__":
    main()
