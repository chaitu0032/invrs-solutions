"""Static figures: official scores of all runs, convergence, and the best designs."""

import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from invrs_solutions.neural_param import sweep  # noqa: E402
from invrs_solutions.neural_param.parametrisations import CNN, METHODS, MLP, PIXEL  # noqa: E402

COLOURS = {PIXEL: "#257de0", MLP: "#f47230", CNN: "#00b894"}
NAMES = {PIXEL: "pixel", MLP: "coordinate MLP", CNN: "CNN decoder"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLUMNS = 4


def _title(problem: str) -> str:
    return problem.replace("ceviche_", "").replace("_", " ")


def _axes(count: int, height: float) -> tuple[Any, list[Any]]:
    columns = min(COLUMNS, count)
    rows = -(-count // columns)
    size = (3.2 * columns, height * rows)
    figure, grid = plt.subplots(rows, columns, figsize=size, squeeze=False, layout="constrained")
    for axis in grid.flat[count:]:
        axis.set_visible(False)
    return figure, list(grid.flat[:count])


def _style(axis: Any, title: str) -> None:
    axis.set_title(title, fontsize=9, color=INK, loc="left")
    axis.tick_params(labelsize=8, colors=MUTED, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    for name, spine in axis.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(GRID)


def scores_figure(summary: dict[str, Any], path: pathlib.Path) -> None:
    """Show the official score of every run, with the median of each method."""
    figure, axes = _axes(len(summary["problems"]), 2.6)
    for axis, (name, problem) in zip(axes, summary["problems"].items(), strict=True):
        _style(axis, _title(name))
        for x, method in enumerate(METHODS):
            values = problem["methods"][method]["official_scores"]
            offsets = np.linspace(-0.18, 0.18, len(values))
            axis.scatter(
                x + offsets, values, s=36, color=COLOURS[method], edgecolor="white", linewidth=1
            )
            middle = np.median(values)
            axis.plot([x - 0.3, x + 0.3], [middle, middle], color=INK, linewidth=1.5)
        record = problem["reference"]["our_record"]
        axis.axhline(record, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        axis.annotate(
            "our record",
            (1, record),
            (0, 3),
            xycoords=("axes fraction", "data"),
            textcoords="offset points",
            fontsize=7,
            color=MUTED,
            ha="right",
        )
        lowest = min(min(m["official_scores"]) for m in problem["methods"].values())
        if lowest < -2:
            axis.set_yscale("symlog", linthresh=1)
            ticks = [t for t in (-100, -10, -1, 0, 1) if lowest * 1.5 < t]
            axis.set_yticks(ticks, [str(t) for t in ticks])
            axis.set_ylim(lowest * 1.5, 1.1)
            axis.minorticks_off()
        else:
            bottom = axis.get_ylim()[0]
            axis.set_ylim(bottom, record + 0.08 * (record - bottom))  # Room for the label.
        axis.set_xticks(range(len(METHODS)), [NAMES[m].replace(" ", "\n") for m in METHODS])
        axis.set_xlim(-0.6, len(METHODS) - 0.4)
    figure.suptitle("Official eval metric of each legal design (bar: median)", fontsize=10)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def convergence_figure(
    runs: dict[str, list[dict[str, Any]]], summary: dict[str, Any], path: pathlib.Path
) -> None:
    """Show the median log of the loss at each step, with the quartiles."""
    figure, axes = _axes(len(runs), 2.4)
    for axis, (name, group) in zip(axes, runs.items(), strict=True):
        _style(axis, _title(name))
        for method in METHODS:
            curves = np.asarray(
                [
                    [s["log_loss"] for s in r["history"]]
                    for r in group
                    if r["task"]["method"] == method
                ]
            )
            low, middle, high = np.quantile(curves, (0.25, 0.5, 0.75), axis=0)
            steps = np.arange(1, curves.shape[1] + 1)
            axis.fill_between(steps, low, high, color=COLOURS[method], alpha=0.15, linewidth=0)
            axis.plot(steps, middle, color=COLOURS[method], linewidth=1.6, label=NAMES[method])
        legal = sum(s["stage"] == "grey" for s in group[0]["history"])
        axis.axvline(legal + 0.5, color=MUTED, linewidth=0.8)
        axis.set_xlabel("step (legal designs right of the line)", fontsize=8, color=MUTED)
    axes[0].set_ylabel("log of the training loss", fontsize=8, color=MUTED)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=3 if len(runs) > 1 else 1,
        fontsize=9,
        frameon=False,
    )
    figure.savefig(path, dpi=130)
    plt.close(figure)


def designs_figure(summary: dict[str, Any], runs: pathlib.Path, path: pathlib.Path) -> None:
    """Show the best legal design of each method."""
    problems = summary["problems"]
    size = (2.1 * len(problems), 2.3 * len(METHODS))
    figure, grid = plt.subplots(
        len(METHODS), len(problems), figsize=size, squeeze=False, layout="constrained"
    )
    for column, (name, problem) in enumerate(problems.items()):
        for row, method in enumerate(METHODS):
            axis, found = grid[row, column], problem["methods"][method]
            design = np.load(runs / name / sweep.COMPARE / f"{found['best_run']}.npz")["legal"]
            axis.imshow(design, cmap="gray_r", interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            axis.set_xlabel(f"{found['official']['best']:.4f}", fontsize=8, color=INK)
            if row == 0:
                axis.set_title(_title(name).replace(" ", "\n", 1), fontsize=8, color=INK)
            if column == 0:
                axis.set_ylabel(NAMES[method], fontsize=9, color=INK)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_all(
    runs: dict[str, list[dict[str, Any]]],
    summary: dict[str, Any],
    folder: pathlib.Path,
    out: pathlib.Path,
) -> None:
    """Write the three figures."""
    scores_figure(summary, out / "scores.png")
    convergence_figure(runs, summary, out / "convergence.png")
    designs_figure(summary, folder, out / "designs.png")
