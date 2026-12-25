"""Score a design as on the leaderboard, and plot the design and its response."""

import argparse
import json
import pathlib
from typing import Any

import jax
import matplotlib
import numpy as onp
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from invrs_solutions.diffractive_splitter import core

matplotlib.use("Agg")

PUBLISHED_BEST_EVAL_METRIC = 0.5963981419901039
PERIOD_UM = 7.2
PLOT_SPLITTING = (9, 9)
INK, MUTED = "#0b0b0b", "#52514e"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f3f8fe", "#86b6ef", "#2a78d6", "#0d366b"]
)


def plot(
    params: core.Params,
    metrics: dict[str, Any],
    efficiency: onp.ndarray,
    path: pathlib.Path,
) -> None:
    """Plot the binary pattern beside the efficiency of the central 9 x 9 orders."""
    fig, (ax_design, ax_orders) = plt.subplots(1, 2, figsize=(11, 5.2))
    extent = (0, PERIOD_UM, 0, PERIOD_UM)
    density = onp.asarray(core.binarize(params)[core.DENSITY].array)
    ax_design.imshow(density.T, cmap="Greys", vmax=1.6, extent=extent, origin="lower")
    ax_design.set(xlabel="x (µm)", ylabel="y (µm)")
    height = metrics["thickness_grating_um"]
    ax_design.set_title(f"Pattern (dark = silica, {height:.3f} µm thick)", color=INK)

    percent = 100 * efficiency
    half = PLOT_SPLITTING[0] // 2
    lim = (-half - 0.5, half + 0.5)
    ax_orders.imshow(percent.T, cmap=SEQUENTIAL, vmin=0, extent=lim * 2, origin="lower")
    for (i, j), value in onp.ndenumerate(percent):
        color = "white" if value > 0.55 * percent.max() else INK
        label = f"{value:.2f}"
        ax_orders.text(
            i - half, j - half, label, ha="center", va="center", fontsize=7, color=color
        )
    ax_orders.add_patch(patches.Rectangle((-3.5, -3.5), 7, 7, fill=False, ec=INK))
    ax_orders.set(xlabel="x order", ylabel="y order")
    ax_orders.set_xticks(range(-half, half + 1))
    ax_orders.set_yticks(range(-half, half + 1))
    ax_orders.set_title("Transmitted efficiency (%), targets outlined", color=INK)
    for ax in (ax_design, ax_orders):
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle(
        f"eval metric {metrics['eval_metric']:.4f}, "
        f"total efficiency {metrics['total_efficiency']:.3f}, "
        f"uniformity error {metrics['uniformity_error']:.3f} "
        f"({metrics['num_terms']} Fourier terms)",
        color=INK,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Evaluates a saved design and writes its metrics and figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("--num-terms", type=int, default=core.LEADERBOARD_NUM_TERMS)
    parser.add_argument("--x64", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", args.x64)

    params = core.load_params(args.design)
    metrics = core.evaluate(params, args.num_terms, splitting=PLOT_SPLITTING)
    metrics["published_best_eval_metric"] = PUBLISHED_BEST_EVAL_METRIC
    efficiency = onp.asarray(metrics["order_efficiencies"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(params, metrics, efficiency, args.out / "design.png")
    summary = {k: v for k, v in metrics.items() if k != "order_efficiencies"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
