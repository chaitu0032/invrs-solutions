"""Richardson extrapolation of the efficiencies to zero grid spacing."""

import itertools
import math
from typing import Any

import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck import orders

ORDER_OF_ACCURACY = 2.0
FALLBACK_FRACTION = 0.5


def richardson(
    coarse: np.ndarray, fine: np.ndarray, resolutions: tuple[int, int]
) -> np.ndarray:
    """Return the limit of values whose error is proportional to `h^2`."""
    ratio = (resolutions[1] / resolutions[0]) ** ORDER_OF_ACCURACY
    return fine + (fine - coarse) / (ratio - 1)


def observed_order(values: list[float], resolutions: list[int]) -> float | None:
    """Return the convergence order of three values, or None if not monotonic."""
    first, second = values[0] - values[1], values[1] - values[2]
    if first * second <= 0:
        return None
    h1, h2, h3 = (1 / resolution for resolution in resolutions)

    def mismatch(p: float) -> float:
        return (h1**p - h2**p) / (h2**p - h3**p) - first / second

    low, high = 0.1, 10.0
    if mismatch(low) * mismatch(high) > 0:
        return None
    for _ in range(60):
        middle = (low + high) / 2
        if mismatch(low) * mismatch(middle) <= 0:
            high = middle
        else:
            low = middle
    return low


def _discretisation_errors(
    finest: dict[str, float], pairs: list[dict[str, float]]
) -> dict[str, float]:
    """Return the error of the extrapolation, from the scatter of its estimates.

    With two resolutions only there is no scatter, and half of the correction is used.
    """
    best = pairs[-1]
    if len(pairs) < 2:
        return {key: FALLBACK_FRACTION * abs(best[key] - finest[key]) for key in finest}
    return {key: abs(best[key] - pairs[-2][key]) for key in finest}


def extrapolate(
    runs: list[dict[str, Any]], padding_check: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Extrapolate the runs of one polarisation, or return None if there is only one.

    The metrics are computed from the extrapolated efficiencies. The error estimate adds
    in quadrature the scatter between extrapolations, the change in the last half of the
    finest run (stopping criterion), and the effect of thicker absorbers and padding.
    """
    runs = sorted(runs, key=lambda run: run["resolution"])
    if len(runs) < 2:
        return None
    resolutions = [run["resolution"] for run in runs]
    arrays = [np.asarray(run["order_efficiencies"]) for run in runs]
    limits = [
        richardson(a, b, pair)
        for (a, b), pair in zip(
            itertools.pairwise(arrays), itertools.pairwise(resolutions), strict=True
        )
    ]
    pairs = [orders.metrics(limit) for limit in limits]
    series = [orders.metrics(array) for array in arrays]
    discretisation = _discretisation_errors(series[-1], pairs)
    truncation = runs[-1]["late_change"]
    padding = padding_check["differences"] if padding_check else {}
    errors = {
        key: math.hypot(discretisation[key], truncation[key], padding.get(key, 0.0))
        for key in discretisation
    }
    result: dict[str, Any] = {
        "resolutions": resolutions,
        "order_efficiencies": limits[-1].tolist(),
        **pairs[-1],
        "error_estimates": errors,
        "error_contributions": {
            "discretisation": discretisation,
            "truncation": truncation,
            "padding": padding or "not checked",
        },
        "all_runs_converged": all(run["converged"] for run in runs),
    }
    if len(runs) >= 3:
        result["observed_orders"] = {
            key: observed_order([s[key] for s in series[-3:]], resolutions[-3:])
            for key in series[-1]
        }
    return result
