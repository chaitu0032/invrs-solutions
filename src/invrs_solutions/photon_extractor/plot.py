"""Draws a run's design, optimisation history and per-dipole response."""

import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, RULE = "#191919", "#666666", "#e4e4e4"
OURS, REFERENCE = "#257de0", "#f47230"
DIPOLES = ("x", "y", "z")


def _style(ax: plt.Axes, title: str) -> None:
    """Apply recessive axes and a left-aligned title."""
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def _draw_design(ax: plt.Axes, binary: np.ndarray, grid_um: float) -> None:
    """Show GaP in dark ink, with the 1.5 um design region outlined."""
    half = binary.shape[0] * grid_um / 2
    ax.imshow(
        1 - 0.8 * binary.T.astype(float),
        cmap="gray",
        vmin=0,
        vmax=1,
        origin="lower",
        extent=(-half, half, -half, half),
    )
    ax.add_patch(plt.Rectangle((-0.75, -0.75), 1.5, 1.5, fill=False, ec=MUTED, lw=0.8))
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_xlabel("x (µm)", color=MUTED, fontsize=8)
    ax.set_ylabel("y (µm)", color=MUTED, fontsize=8)
    _style(ax, "Final binary design (dark = GaP)")


def _draw_history(
    ax: plt.Axes, history: Sequence[Mapping[str, Any]], num_terms: int
) -> None:
    """Plot the eval metric per step, marking where each stage begins."""
    ax.plot([row["eval_metric"] for row in history], color=OURS, lw=2)
    names = [row["stage"] for row in history]
    starts = [i for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
    for i in starts[1:]:
        ax.axvline(i, color=RULE, lw=1, zorder=0)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_xlabel("evaluation (vertical rules: new stage)", color=MUTED, fontsize=8)
    _style(ax, f"Eval metric before binarising, {num_terms} terms")


def _draw_dipoles(
    ax: plt.Axes, ours: Mapping[str, Any], reference: Mapping[str, Any] | None
) -> None:
    """Compare flux enhancement per dipole on a log scale."""
    series = [("this design", ours, OURS, 0.12)]
    if reference is not None:
        series.append(("published design", reference, REFERENCE, -0.12))
    for label, metrics, color, offset in series:
        values = np.ravel(metrics["enhancement_flux_per_dipole"])
        rows = np.arange(3) + offset
        ax.scatter(values, rows, s=64, color=color, label=label, zorder=3)
        for value, row in zip(values, rows):
            ax.annotate(
                f"{value:.3g}",
                (value, row),
                xytext=(8, -3),
                textcoords="offset points",
                fontsize=8,
                color=INK,
            )
    ax.set_xscale("log")
    ax.margins(x=0.25)
    ax.set_yticks(range(3), [f"{d} dipole" for d in DIPOLES])
    ax.set_ylim(2.6, -0.6)
    ax.grid(axis="x", color=RULE, lw=0.6)
    if reference is not None:
        ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
    _style(ax, f"Flux enhancement over bare diamond, {ours['num_terms']} terms")


def save_figure(
    path: pathlib.Path,
    binary: np.ndarray,
    history: Sequence[Mapping[str, Any]],
    history_terms: int,
    ours: Mapping[str, Any],
    reference: Mapping[str, Any] | None = None,
) -> None:
    """Write the three-panel summary; `reference` must share `ours`' settings."""
    if reference is not None and reference["num_terms"] != ours["num_terms"]:
        raise ValueError("Reference and design were scored at different term counts.")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    _draw_design(axes[0], binary, ours["grid_um"])
    _draw_history(axes[1], history, history_terms)
    _draw_dipoles(axes[2], ours, reference)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
