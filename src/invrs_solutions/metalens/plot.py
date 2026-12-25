"""Static figure of a metalens design, its response and its leaderboard standing."""

import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

INK, MUTED, GRID, LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OURS, OTHERS = "#257de0", "#c2c2c2"
GRID_SPACING_UM = 0.02

# (minimum length scale in nm, eval metric), rounded from
# github.com/invrs-io/leaderboard challenges/metalens/leaderboard.txt
LEADERBOARD: tuple[tuple[int, float], ...] = (
    (60, 19.95), (100, 14.48), (200, 10.60), (240, 7.87),
    (80, 14.52), (100, 12.40), (140, 12.08), (180, 10.12),
    (140, 13.24), (100, 18.80), (140, 15.25), (220, 10.40), (100, 17.28),
    (140, 13.87), (140, 14.50), (100, 18.17), (180, 12.16), (100, 18.38),
    (220, 11.42), (220, 14.59), (180, 12.44),
)  # fmt: skip


def _style(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(LINE)


def _plot_design(ax: Any, density: onp.ndarray) -> None:
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ink", ["#ffffff", INK])
    width, height = (n * GRID_SPACING_UM for n in density.shape)
    extent = (-width / 2, width / 2, 0, height)
    ax.imshow(density.T, cmap=cmap, extent=extent, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlim(-5.2, 5.2)
    _style(ax, "Final design (black: n = 2.4, white: air)", "x (µm)", "height (µm)")
    ax.grid(False)


def _plot_spectrum(ax: Any, spectrum: onp.ndarray, targets: dict[float, float]) -> None:
    ax.plot(spectrum[0] * 1000, spectrum[1], color=OURS, lw=2)
    for wavelength, value in targets.items():
        ax.plot(wavelength * 1000, value, "o", ms=8, color=OURS, mec="white", mew=2)
        ax.annotate(
            f"{value:.1f}", (wavelength * 1000, value), xytext=(0, 8),
            textcoords="offset points", ha="center", color=INK, fontsize=9,
        )  # fmt: skip
    ax.set_ylim(0, 1.2 * max(max(targets.values()), spectrum[1].max()))
    _style(
        ax,
        "Focal enhancement (line: reduced solver, dots: official)",
        "wavelength (nm)",
        "|E|² enhancement",
    )


def _plot_leaderboard(ax: Any, length_scale_nm: int, eval_metric: float) -> None:
    ax.scatter(*zip(*LEADERBOARD), s=50, color=OTHERS, ec="white", label="Leaderboard")
    ax.scatter([length_scale_nm], [eval_metric], s=90, color=OURS, ec="white", label="Ours")
    ax.annotate(
        f"{eval_metric:.2f}", (length_scale_nm, eval_metric), xytext=(9, 0),
        textcoords="offset points", va="center", color=INK, fontsize=9,
    )  # fmt: skip
    ax.set_ylim(0, 1.2 * max(eval_metric, 20))
    ax.legend(frameon=False, fontsize=8, labelcolor=MUTED, loc="lower left")
    _style(ax, "Against the leaderboard", "minimum length scale (nm)", "eval metric")


def save_figure(
    path: pathlib.Path,
    density: onp.ndarray,
    spectrum: onp.ndarray,
    targets: dict[float, float],
    length_scale_nm: int,
    eval_metric: float,
) -> None:
    """Save the summary figure.

    Args:
        path: Output PNG path.
        density: Binary design, shape `(nx, nz)`.
        spectrum: Array of shape `(2, n)`, wavelength in um and enhancement.
        targets: Official enhancement for each target wavelength in um.
        length_scale_nm: Smaller of the minimum width and spacing.
        eval_metric: Official eval metric.
    """
    fig = plt.figure(figsize=(10, 5.6), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 2.2))
    _plot_design(fig.add_subplot(grid[0, :]), density)
    _plot_spectrum(fig.add_subplot(grid[1, 0]), spectrum, targets)
    _plot_leaderboard(fig.add_subplot(grid[1, 1]), length_scale_nm, eval_metric)
    fig.savefig(path, dpi=150)
    plt.close(fig)
