"""Repairs the designs of finished runs to the 50 nm limits and ranks them."""

import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np

from invrs_solutions.photon_extractor import fabrication, problem
from invrs_solutions.photon_extractor.sweeps import adam, density, levelset

FAMILIES = {
    "density": density.configurations,
    "levelset": levelset.configurations,
    "adam": adam.configurations,
}
MAX_REPAIRS = 12  # Repaired versions of one design to simulate.


def legal_designs(folder: pathlib.Path, challenge: Any) -> tuple[np.ndarray, ...]:
    """Return a run's design repaired to the 50 nm limits in several ways.

    Repairs start from the soft density, so different thresholds give different
    designs. The ones that change fewest pixels come first; the result is empty if
    every repair fails. `challenge` must use the 5 nm grid.
    """
    placed = problem.place(_load_density(folder / "design.npz"), challenge)
    seed = challenge.component.seed_density
    candidates = fabrication.legal_candidates(
        np.clip(np.asarray(placed.array, np.float64), 0.0, 1.0),
        np.asarray(seed.fixed_void),
        seed.minimum_width,
        seed.minimum_spacing,
        seed.periodic,
    )
    return tuple(c.binary for c in candidates[:MAX_REPAIRS] if c.binary is not None)


def rank(
    folders: Sequence[pathlib.Path],
    challenge: Any,
    models: Sequence[Any] = (),
) -> tuple[tuple[float, pathlib.Path], ...]:
    """Score each run's best legal design on `challenge`, best first.

    The score is the eval metric on `challenge`, or its mean over `models` if given.

    The nearest repair is often not the best device, so every candidate is simulated.
    The winner is saved as `legal.npz`; runs without a legal design are dropped.
    """

    def metric_fn(model: Any) -> Callable[..., jax.Array]:
        return jax.jit(lambda p: model.eval_metric(model.component.response(p)[0]))

    metrics = tuple(metric_fn(model) for model in models or (challenge,))

    def score(design: np.ndarray) -> list[float]:
        params = problem.place(design.astype(np.float32), challenge)
        return [float(metric(params)) for metric in metrics]

    scored: tuple[tuple[float, pathlib.Path], ...] = ()
    for folder in folders:
        designs = legal_designs(folder, challenge)
        if not designs:
            print(f"{folder.name}: no legal design found", flush=True)
            continue
        by_model = [score(design) for design in designs]
        scores = [float(np.mean(values)) for values in by_model]
        print(folder.name, "repairs", [round(s, 2) for s in scores], flush=True)
        best = max(range(len(scores)), key=scores.__getitem__)
        print(
            folder.name, "by model", [round(s, 2) for s in by_model[best]], flush=True
        )
        np.savez_compressed(folder / "legal.npz", binary=designs[best])
        scored = (*scored, (scores[best], folder))
    return tuple(sorted(scored, key=lambda pair: -pair[0]))


def _load_density(path: pathlib.Path) -> np.ndarray:
    """Read a run's design before it was thresholded."""
    with np.load(path) as data:
        return data["density"].astype(np.float32)
