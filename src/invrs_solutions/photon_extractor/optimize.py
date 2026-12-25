"""Runs staged optimisations and saves each run's design, history and metrics."""

import dataclasses
import json
import math
import pathlib
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import numpy as np
from invrs_opt.optimizers import lbfgsb
from totypes import types

from invrs_solutions.photon_extractor import guard, problem
from invrs_solutions.photon_extractor.stages import Stage, latent_density


@dataclasses.dataclass(frozen=True)
class RunResult:
    """Outcome of a run; `params` is the last stage's best design, not binarised."""

    params: types.Density2DArray
    history: tuple[dict[str, Any], ...]
    seconds: float
    stop_reason: str


def _converged(state: Any) -> bool:
    """Return whether an L-BFGS-B stage has nothing left to do."""
    return isinstance(state, lbfgsb.LbfgsbState) and bool(lbfgsb.is_converged(state))


def run_stages(
    challenge: Any,
    params: types.Density2DArray,
    stages: Sequence[Stage],
    time_budget_s: float = math.inf,
    log: Callable[[str], None] = print,
    value_and_grad: Callable[..., Any] | None = None,
) -> RunResult:
    """Optimise `params` through `stages`, stopping early on time or memory.

    `value_and_grad` may be a cheaper search-only simulator; `save_run` always scores
    with the unmodified challenge.
    """
    value_and_grad = value_and_grad or problem.value_and_grad_fn(challenge)
    start = time.time()
    history: list[dict[str, Any]] = []
    best, latents = params, None
    for stage in stages:
        resuming = stage.resume is not None and latents is not None
        optimizer = stage.resume if resuming else stage.optimizer
        state = optimizer.init(latents if resuming else best)
        best_loss = math.inf
        for step in range(stage.steps):
            current = optimizer.params(state)
            (loss, metric), grad = value_and_grad(current)
            if not math.isfinite(float(loss)):
                return RunResult(best, tuple(history), time.time() - start, "nan")
            if float(loss) < best_loss:
                best, best_loss = current, float(loss)
                latents = latent_density(state)
            row = {
                "stage": stage.name,
                "step": step,
                "loss": float(loss),
                "eval_metric": float(metric),
                "elapsed_s": round(time.time() - start, 1),
            }
            history.append(row)
            log(json.dumps(row))
            if time.time() - start > time_budget_s:
                return RunResult(best, tuple(history), time.time() - start, "time")
            if guard.memory_exceeded():
                return RunResult(best, tuple(history), time.time() - start, "memory")
            state = optimizer.update(grad=grad, value=loss, params=current, state=state)
            if _converged(state):
                break
    return RunResult(best, tuple(history), time.time() - start, "completed")


def save_run(
    result: RunResult,
    challenge: Any,
    settings: dict[str, Any],
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    """Score the design before and after binarising, then write it to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = problem.binarize(result.params)
    record = {
        "settings": settings,
        "steps": len(result.history),
        "seconds": round(result.seconds, 1),
        "stop_reason": result.stop_reason,
        "peak_rss_gb": round(guard.peak_rss_gb(), 2),
        "devices": [str(d) for d in jax.devices()],
        "continuous": problem.evaluate(result.params, challenge),
        "binary": problem.evaluate(binary, challenge),
        "history": list(result.history),
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    np.savez_compressed(
        out_dir / "design.npz",
        density=np.asarray(result.params.array, np.float16),
        binary=np.asarray(binary.array, bool),
    )
    return record
