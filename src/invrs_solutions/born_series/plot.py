"""Draw the summary figure from the saved results.

Example:
    python -m invrs_solutions.born_series.plot results/born_series
"""

import json
import pathlib
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# Enhancement of our metalens at 450, 550 and 650 nm, from results/metalens/README.md.
FEM_METALENS = (27.38, 28.82, 27.04)


def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(which="both", colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(LINE)


def _line(ax: Any, x: list, y: list, color: str, label: str) -> None:
    ax.plot(x, y, "-o", color=color, lw=2, ms=6, mec="white", mew=1, label=label)


def _legend(ax: Any, **options: Any) -> None:
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, **options)


def _plot_mie(ax: Any, rows: list[dict]) -> None:
    def pick(in_plane: bool) -> list[dict]:
        return [r for r in rows if r["index"] == "2.4" and r["in_plane"] == in_plane
                and r["radius"] == 0.5 and r["absorber"] == 2.5 and r["method"] == "gmres"]

    whole, away = "relative_error", "relative_error_away_from_interface"
    for in_plane, key, color, label in (
        (False, whole, BLUE, "field along the cylinder"),
        (True, whole, ORANGE, "field across it"),
        (True, away, AQUA, "field across it, 0.1 µm or more from the edge"),
    ):
        chosen = pick(in_plane)
        _line(ax, [1e3 * r["spacing"] for r in chosen], [100 * r[key] for r in chosen],
              color, label)
    ax.set(xscale="log", yscale="log", xticks=[5, 10, 20, 40], yticks=[0.03, 0.1, 0.3, 1, 3])
    ax.set_xticklabels(["5", "10", "20", "40"])
    ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    _style(ax, "Error against the exact field of a cylinder", "grid spacing (nm)", "error (%)")
    _legend(ax, loc="lower right")


def _plot_cost(ax: Any, rows: list[dict], largest: dict) -> None:
    for chosen, color, label in ((rows, BLUE, "GMRES"), ([largest], ORANGE, "COCR")):
        _line(ax, [r["points"] / 1e6 for r in chosen], [r["seconds"] for r in chosen],
              color, label)
    for row, offset in ((rows[0], (8, -4)), (rows[-1], (-8, 8)), (largest, (-8, -14))):
        width = row["width_um"]
        text = f"{width / 1e3:g} mm" if width >= 1e3 else f"{width:g} µm"
        ax.annotate(f"{text} lens", (row["points"] / 1e6, row["seconds"]), xytext=offset,
                    textcoords="offset points", ha="left" if offset[0] > 0 else "right",
                    fontsize=8, color=INK)
    ax.set(xscale="log", yscale="log", xticks=[1, 10, 100], yticks=[1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_yticklabels(["1", "10", "100"])
    ax.minorticks_off()
    _style(ax, "Time to solve a whole lens, RTX 2080 Ti", "grid points (millions)", "seconds")
    _legend(ax, loc="upper left")


def _plot_coupling(ax: Any, rows: list[dict]) -> None:
    x = [r["f_number"] for r in rows]
    for key, color, label in (("efficiency_unit_cells", ORANGE, "unit-cell model"),
                              ("efficiency_full_wave", BLUE, "whole lens solved")):
        _line(ax, x, [100 * r[key] for r in rows], color, label)
    ax.set(xscale="log", xticks=x, ylim=(0, 100))
    ax.set_xticklabels([f"f/{value:g}" for value in x])
    ax.minorticks_off()
    _style(ax, "Light focused by a 100 µm lens", "focal length over width", "efficiency (%)")
    _legend(ax, loc="lower right")


def _plot_metalens(ax: Any, rows: list[dict]) -> None:
    chosen = [r for r in rows if r["sampling"] == "centres"]
    for i, (color, name) in enumerate(((BLUE, "450 nm"), (ORANGE, "550 nm"), (AQUA, "650 nm"))):
        _line(ax, [20 / r["oversample"] for r in chosen], [r["enhancement"][i] for r in chosen],
              color, name)
        ax.plot([4.2], [FEM_METALENS[i]], "D", color=color, ms=6, mec="white", mew=1)
    ax.annotate("finite\nelements", (4.2, 29.05), ha="center", fontsize=8, color=INK)
    ax.set(xscale="log", xticks=[5, 6.67, 10, 20], ylim=(25.5, 29.6), xlim=(3.7, 23))
    ax.set_xticklabels(["5", "6.7", "10", "20"])
    ax.minorticks_off()
    _style(ax, "Our metalens (not an official score)", "grid spacing (nm)", "enhancement")
    _legend(ax, loc="lower center")


def draw(folder: pathlib.Path) -> None:
    """Read `folder/data` and write `folder/born_series.png`."""
    def load(name: str) -> list[dict]:
        return json.loads((folder / "data" / f"{name}.json").read_text())

    figure, axes = plt.subplots(2, 2, figsize=(10, 7.4), dpi=150, layout="constrained")
    _plot_mie(axes[0, 0], load("mie"))
    _plot_metalens(axes[0, 1], load("metalens_ours"))
    _plot_cost(axes[1, 0], load("large"), load("large_cocr")[0])
    _plot_coupling(axes[1, 1], load("large_f_numbers"))
    figure.savefig(folder / "born_series.png")


if __name__ == "__main__":
    draw(pathlib.Path(sys.argv[1]))
