"""Summaries of the runs, and a comparison of two methods."""

import collections
from collections.abc import Sequence

import numpy as np


def summarise(values: Sequence[float]) -> dict[str, float]:
    """Return the mean, median, best, worst and sample standard deviation."""
    array = np.asarray(values, float)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "best": float(array.max()),
        "worst": float(array.min()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def rank_test(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the exact two-sided p-value of the Wilcoxon rank-sum test.

    Ranks are used, because the ceviche metric has rare and very low outliers.
    """
    pooled = np.concatenate([first, second])
    ranks = np.asarray([(np.sum(pooled < x) + np.sum(pooled <= x) + 1) / 2 for x in pooled])
    doubled = [round(2 * rank) for rank in ranks]  # Whole numbers, also with ties.
    size, total = len(first), sum(doubled)
    # Count the choices of `size` ranks by their sum, one rank at a time.
    counts: list[collections.Counter[int]] = [collections.Counter({0: 1})]
    counts += [collections.Counter() for _ in range(size)]
    for rank in doubled:
        for chosen in range(size, 0, -1):
            for subtotal, number in list(counts[chosen - 1].items()):
                counts[chosen][subtotal + rank] += number
    # Distances from the expected sum, multiplied by the number of runs.
    observed = abs(sum(doubled[:size]) * len(doubled) - size * total)
    extreme = sum(
        number
        for subtotal, number in counts[size].items()
        if abs(subtotal * len(doubled) - size * total) >= observed
    )
    return extreme / sum(counts[size].values())


def steps_to_reach(losses: Sequence[float], target: float) -> int | None:
    """Return the number of steps until the loss first is at most `target`, if ever."""
    reached = np.flatnonzero(np.asarray(losses) <= target)
    return int(reached[0]) + 1 if reached.size else None
