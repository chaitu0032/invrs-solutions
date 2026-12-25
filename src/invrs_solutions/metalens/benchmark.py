"""Measure the cost of the solver and of its reverse-mode (adjoint) gradient.

Prints seconds per design for a forward solve and for a loss with its gradient, by device,
solver option and batch size. Used to choose between CPU and GPU machines.

Example:
    python -m invrs_solutions.metalens.benchmark --batches 1 4 16 --output bench.json
"""

import argparse
import dataclasses
import json
import pathlib
import resource
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.metalens import fast_solver, geometry

REPEATS = 3


def sample_designs(batch: int) -> jnp.ndarray:
    """Return gray random designs with 200 nm features."""
    blocks = onp.random.default_rng(0).uniform(size=(batch, 80, 5))
    designs = [geometry.binarize(onp.kron(b, onp.ones((10, 10)))) for b in blocks]
    return jnp.asarray(0.1 + 0.8 * onp.stack(designs))


def _seconds(fn: Callable[[jnp.ndarray], Any], x: jnp.ndarray) -> float:
    """Return the mean run time of a compiled function, without compilation."""
    jax.block_until_ready(fn(x))
    start = time.perf_counter()
    for _ in range(REPEATS):
        jax.block_until_ready(fn(x))
    return (time.perf_counter() - start) / REPEATS


def measure(sim: fast_solver.FastSimParams, batch: int, device: Any) -> dict[str, Any]:
    """Return timings and peak memory for one setting."""

    def loss(density: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.logsumexp(-fast_solver.enhancement_ex(density, sim))

    x = jax.device_put(sample_designs(batch), device)
    forward = _seconds(jax.jit(jax.vmap(loss)), x)
    gradient = _seconds(jax.jit(jax.vmap(jax.value_and_grad(loss))), x)
    stats = device.memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    # On Linux `ru_maxrss` is in KiB; both peaks cover the process so far.
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {
        "device": device.device_kind,
        "solver": sim.solver,
        "vectorized": sim.vectorized,
        "batch": batch,
        "forward_s_per_design": forward / batch,
        "loss_and_gradient_s_per_design": gradient / batch,
        "gradient_to_forward_ratio": gradient / forward,
        "peak_gb": (peak if peak is not None else host) / 1e9,
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1])
    parser.add_argument("--solvers", nargs="+", default=["symmetric"])
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = jax.devices()[0]
    rows: list[dict[str, Any]] = []
    for solver in args.solvers:
        for batch in args.batches:
            vectorized = batch > 1 or device.platform == "gpu"
            sim = fast_solver.FastSimParams(solver=solver, vectorized=vectorized)
            try:
                row = measure(sim, batch, device)
            except Exception as error:  # Out of memory must not lose earlier rows.
                row = {**dataclasses.asdict(sim), "batch": batch, "error": str(error)[:300]}
            rows = [*rows, row]
            print(json.dumps(row), flush=True)
            args.output.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
