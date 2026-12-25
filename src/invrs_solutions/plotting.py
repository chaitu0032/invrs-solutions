"""Figures showing a design, its response, and the optimisation history."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from invrs_solutions import challenges, designs  # noqa: E402

DPI = 110
MIN_TRANSMISSION_DB = -45


def save_figure(
    path: Path, challenge_name: str, challenge: Any, evaluation: Any, history: list[Any]
) -> None:
    """Save a summary figure for the binary design in `evaluation`."""
    is_ceviche = challenges.is_ceviche(challenge_name)
    fig, axes = plt.subplots(1, 4 if is_ceviche else 2, figsize=(16 if is_ceviche else 8, 3.8))
    _plot_design(axes[0], evaluation.params)
    _plot_history(axes[1], history)
    if is_ceviche:
        _plot_transmission(axes[2], challenge, evaluation.response)
        _plot_field(axes[3], challenge, evaluation)
    fig.suptitle(f"{challenge_name}: binary design, eval metric {evaluation.eval_metric:+.4f}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _plot_design(ax: Any, params: Any) -> None:
    mask = designs.solid_mask(designs.densities(params)[0])
    layers = mask.reshape((-1,) + mask.shape[-2:])
    ax.imshow(np.concatenate(layers, axis=1), cmap="gray_r", vmin=0, vmax=1)
    ax.set_title("design (black: solid)")
    ax.axis("off")


def _plot_history(ax: Any, history: list[Any]) -> None:
    ax.plot([s.step for s in history], [s.loss for s in history], color="C0")
    ax.set(xlabel="step", ylabel="loss", title="optimisation (before binarising)")
    if history and min(s.loss for s in history) > 0:
        ax.set_yscale("log")


def _plot_transmission(ax: Any, challenge: Any, response: Any) -> None:
    wavelengths = np.asarray(response.wavelengths_nm)
    power = np.abs(np.asarray(response.s_parameters)[:, 0, :]) ** 2
    lower = _per_wavelength(challenge.transmission_lower_bound, power.shape)
    upper = _per_wavelength(challenge.transmission_upper_bound, power.shape)
    for i in range(power.shape[1]):
        color = f"C{i}"
        ax.plot(
            wavelengths, _decibels(power[:, i]), "o-", color=color, label=f"$|S_{{{i + 1}1}}|^2$"
        )
        for bound, marker in ((lower, "^"), (upper, "v")):
            active = (bound[:, i] > 0) & (bound[:, i] < 1)
            ax.plot(
                wavelengths[active], _decibels(bound[active, i]), marker, color=color, mfc="none"
            )
    ax.set(xlabel="wavelength (nm)", ylabel="power (dB)", title="response (open: bounds)")
    ax.legend(fontsize=8)


def _plot_field(ax: Any, challenge: Any, evaluation: Any) -> None:
    field = np.real(np.asarray(evaluation.aux["fields"])[0, 0])
    limit = np.abs(field).max()
    ax.imshow(field, cmap="RdBu", vmin=-limit, vmax=limit)
    array = np.asarray(designs.densities(evaluation.params)[0].array)
    ax.contour(challenge.component.ceviche_model.density(array), [0.5], colors="k", linewidths=0.6)
    ax.set_title(f"Re(E) at {float(evaluation.response.wavelengths_nm[0]):.0f} nm")
    ax.axis("off")


def _per_wavelength(bound: Any, shape: tuple[int, int]) -> np.ndarray:
    bands = np.asarray(bound).reshape(-1, shape[1])
    return np.repeat(bands, shape[0] // bands.shape[0], axis=0)


def _decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 10 ** (MIN_TRANSMISSION_DB / 10)))
