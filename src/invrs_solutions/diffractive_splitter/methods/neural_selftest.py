"""Quick self-test of the neural optimiser, using 100 Fourier terms.

Prints a PASS or FAIL line for each check, and exits with 1 if any of them fails:
`python -m invrs_solutions.diffractive_splitter.methods.neural_selftest`.
"""

import json
import math
import pathlib
import sys
import tempfile
import time
import traceback
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.diffractive_splitter import core
from invrs_solutions.diffractive_splitter.methods import neural

NUM_TERMS = 100
PRETRAIN_STEPS = 60
STAGES = ("100:12:4:8", "100:3:8:16")
THICKNESS_UM = 0.73


def check(condition: bool, message: str) -> None:
    """Raise an `AssertionError` with `message` unless `condition` holds."""
    if not condition:
        raise AssertionError(message)


def random_vector(seed: int = 0) -> jnp.ndarray:
    """Return the flat weights of a random generator."""
    weights = neural.init_weights(jax.random.PRNGKey(seed), THICKNESS_UM)
    return neural.ravel_pytree(weights)[0]


def test_generator_periodicity(model: neural.Model) -> None:
    """Shifting the coarse features by whole cells must shift the logits."""
    weights = model.unravel(random_vector())
    shape = (neural.BASE_SIZE, neural.BASE_SIZE, neural.DENSE_CHANNELS)
    features = jax.random.normal(jax.random.PRNGKey(1), shape)
    logits = neural.decode(features, weights)
    check(logits.shape == (180, 180), f"logits have shape {logits.shape}")
    cell = 180 // neural.BASE_SIZE
    shifted = neural.decode(jnp.roll(features, (4, -7), (0, 1)), weights)
    error = jnp.max(jnp.abs(shifted - jnp.roll(logits, (4 * cell, -7 * cell), (0, 1))))
    check(float(jnp.std(logits)) > 0.01, "logits are constant")
    check(float(error) < 1e-3, f"logits are not periodic, error {float(error):.2e}")


def test_projection(model: neural.Model) -> None:
    """The filter must be periodic, and the density must stay within its bounds."""
    seed = model.template[core.DENSITY]
    logits = 3 * jax.random.normal(jax.random.PRNGKey(2), (180, 180))
    density = neural.project(seed, logits, 8.0).array
    shifted = neural.project(seed, jnp.roll(logits, (5, 77), (0, 1)), 8.0).array
    error = float(jnp.max(jnp.abs(shifted - jnp.roll(density, (5, 77), (0, 1)))))
    check(error < 1e-3, f"density is not periodic, error {error:.2e}")
    low, high = float(jnp.min(density)), float(jnp.max(density))
    check(-1e-5 <= low < high <= 1 + 1e-5, f"density range is [{low}, {high}]")


def test_params(model: neural.Model) -> None:
    """The params must have the challenge's structure and the requested thickness."""
    params = model.params(random_vector(), 4.0)
    structure = jax.tree_util.tree_structure(params)
    expected = jax.tree_util.tree_structure(model.template)
    check(structure == expected, f"{structure} differs from {expected}")
    thickness = float(params[core.THICKNESS_GRATING].array)
    check(abs(thickness - THICKNESS_UM) < 1e-4, f"thickness is {thickness}")
    for name in ("thickness_cap", "thickness_spacer"):
        check(float(params[name].array) == 0, f"{name} is not zero")


def test_pretraining(model: neural.Model) -> None:
    """The thin-element loss must decrease, although `beta` increases."""
    stage = neural.Stage.parse(STAGES[0])
    pretrain = neural.make_pretrain(model, stage, PRETRAIN_STEPS, 2e-3)
    vector, losses, metric = pretrain(jax.random.PRNGKey(0), THICKNESS_UM)
    first, last = float(losses[0]), float(jnp.mean(losses[-5:]))
    print(f"  loss {first:.4f} -> {last:.4f}, binary metric {float(metric):.4f}")
    check(bool(jnp.all(jnp.isfinite(vector))), "weights are not finite")
    check(last < first - 0.1, "loss did not decrease by 0.1")
    start = time.time()
    jax.block_until_ready(pretrain(jax.random.PRNGKey(1), THICKNESS_UM))
    print(f"  {1000 * (time.time() - start) / PRETRAIN_STEPS:.1f} ms per step")


def test_full_wave_gradient(model: neural.Model) -> None:
    """The gradient must be finite, and agree with a central finite difference."""
    value_and_grad = model.compiled(NUM_TERMS)[0]
    vector = random_vector()
    (loss, _), grad = value_and_grad(vector, 4.0, 8.0)
    check(math.isfinite(float(loss)), f"loss is {float(loss)}")
    check(bool(jnp.all(jnp.isfinite(grad))), "gradient is not finite")
    thickness_grad = float(model.unravel(grad)["thickness"])
    check(thickness_grad != 0, "gradient by the thickness is zero")
    norm = float(jnp.linalg.norm(grad))
    check(norm > 0, "gradient is zero")
    # A step along the gradient that should change the loss by 0.01 in each direction.
    delta = 0.01 / norm**2 * grad
    upper = float(value_and_grad(vector + delta, 4.0, 8.0)[0][0])
    lower = float(value_and_grad(vector - delta, 4.0, 8.0)[0][0])
    ratio = (upper - lower) / 0.02
    print(f"  gradient norm {norm:.3g}, finite difference ratio {ratio:.3f}")
    check(abs(ratio - 1) < 0.2, "gradient disagrees with the finite difference")


def run_optimiser(model: neural.Model, optimizer: str) -> None:
    """A short run must write valid files, and reduce the loss in its first stage."""
    with tempfile.TemporaryDirectory() as directory:
        out = pathlib.Path(directory) / "run"
        options = f"--out {out} --optimizer {optimizer} --eval-terms {NUM_TERMS}"
        options += f" --pretrain-seeds 3 --pretrain-steps {PRETRAIN_STEPS}"
        options += " --shortlist 2 --candidates 2 --stages"
        neural.optimise(neural.parse_args([*options.split(), *STAGES]), model)
        log = json.loads((out / "log.json").read_text())
        params = core.load_params(out / "best.json")
        num_designs = len(list(out.glob("stage*_candidate*.json")))
    check(num_designs == len(log["stages"]) == 3, f"{num_designs} stage designs")
    check(len(log["pretraining"]) == 3, "pre-training log is incomplete")
    check(params[core.DENSITY].shape == (180, 180), "wrong density shape")
    best = max(stage["binary_metric"] for stage in log["stages"])
    check(math.isclose(best, log["best"]["binary_metric"]), "wrong best design")
    metric = core.evaluate(params, NUM_TERMS)["eval_metric"]
    print(f"  best binary metric {best:.4f}, reloaded {metric:.4f}")
    check(abs(metric - best) < 5e-3, "reloaded design has a different metric")
    name = log["stages"][0]["candidate"]
    losses = [row[3] for row in log["history"] if row[:2] == [0, name]]
    check(bool(onp.min(losses[1:]) < losses[0]), "full-wave loss did not decrease")


def test_adam(model: neural.Model) -> None:
    """Runs the optimiser with Adam."""
    run_optimiser(model, "adam")


def test_lbfgs(model: neural.Model) -> None:
    """Runs the optimiser with L-BFGS."""
    run_optimiser(model, "lbfgs")


TESTS: tuple[Callable[[neural.Model], None], ...] = (
    test_generator_periodicity,
    test_projection,
    test_params,
    test_pretraining,
    test_full_wave_gradient,
    test_adam,
    test_lbfgs,
)


def main() -> None:
    """Runs all tests, continuing after failures."""
    print("Devices:", jax.devices(), flush=True)
    model = neural.Model()
    print(f"The generator has {random_vector().size} weights", flush=True)
    failures = 0
    for test in TESTS:
        start = time.time()
        try:
            test(model)
            outcome = "PASS"
        except Exception:  # noqa: BLE001 - reported as a failed check
            traceback.print_exc(file=sys.stdout)
            outcome, failures = "FAIL", failures + 1
        print(f"{outcome} {test.__name__} ({time.time() - start:.1f} s)", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
