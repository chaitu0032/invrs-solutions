"""Check `parallel_adjoint` against plain autodiff, and compare their speed."""

import argparse
import resource
import time

import jax
import jax.numpy as jnp

from invrs_solutions.meta_atom_library import parallel_adjoint, problem


def relative_error(value: jax.Array, reference: jax.Array) -> float:
    """Return the largest error relative to the largest reference value."""
    return float(jnp.max(jnp.abs(value - reference)) / jnp.max(jnp.abs(reference)))


def main() -> None:
    """Compare values and gradients on a random design, failing if they disagree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-terms", type=int, default=16)
    parser.add_argument("--wavelengths", type=float, nargs="+", default=[0.45, 0.65])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wavelength-chunk", type=int, default=0)
    parser.add_argument("--methods", nargs="+", default=["autodiff", "adjoint"])
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    challenge = problem.build_challenge(args.num_terms, args.wavelengths)
    loss_fn = problem.build_loss("relative", challenge)
    params = challenge.component.init(jax.random.PRNGKey(0))
    params = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64), params)

    def objective(params: problem.Params) -> tuple[jax.Array, jax.Array]:
        response = problem.simulate(challenge, params, args.wavelength_chunk)
        return loss_fn(response), challenge.eval_metric(response)

    autodiff = jax.jit(jax.value_and_grad(objective, has_aux=True))
    workers = args.workers if "adjoint" in args.methods else 0
    pool = parallel_adjoint.WorkerPool(workers)
    adjoint = parallel_adjoint.ParallelAdjoint(challenge, loss_fn, pool)
    results = {}
    functions = {"autodiff": autodiff, "adjoint": adjoint.value_and_grad}
    for name in args.methods:
        function = functions[name]
        for run in ("compile and run", "run"):
            start = time.monotonic()
            results = {**results, name: jax.block_until_ready(function(params))}
            print(f"{name} {run}: {time.monotonic() - start:.2f} s", flush=True)
    # Linux reports the peak in kB. It is only specific to a method that runs alone.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print("the peak memory below excludes worker processes")
    print(f"peak memory after {args.methods}: {peak:.2f} GB", flush=True)
    if len(results) < 2:
        return
    (value, grad), (other_value, other_grad) = results["autodiff"], results["adjoint"]
    errors = {
        "loss": relative_error(other_value[0], value[0]),
        "metric": relative_error(other_value[1], value[1]),
        "density": relative_error(other_grad["density"].array, grad["density"].array),
        "thickness": relative_error(
            other_grad["thickness"].array, grad["thickness"].array
        ),
    }
    print("relative errors", errors)
    if not max(errors.values()) < args.tolerance:
        raise SystemExit("The adjoint gradient disagrees with autodiff.")


if __name__ == "__main__":
    main()
