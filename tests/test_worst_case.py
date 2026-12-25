"""Tests of the worst-case objective. They simulate the lightweight waveguide bend."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from invrs_solutions import challenges, fdfd_solver, objective, worst_case

NAME = "ceviche_lightweight_waveguide_bend"


def test_smooth_maximum_approaches_the_eval_metric():
    lower, upper = jnp.asarray([0.0, 0.8]), jnp.asarray([0.01, 1.0])
    transmission = jnp.asarray([0.003, 0.95])
    worst = worst_case.smooth_worst_distance(transmission, lower, upper, 1e-3)
    assert float(worst) == pytest.approx(-0.7, abs=1e-3)


def test_unknown_objectives_are_rejected():
    with pytest.raises(ValueError, match="Unknown objective"):
        worst_case.make_value_and_grad(None, "nope")


def test_values_match_the_challenge_and_the_gradient_is_a_derivative():
    fdfd_solver.install()
    challenge = challenges.make(NAME)
    params = challenge.component.init(jax.random.PRNGKey(0))
    (loss0, metric0), loss_grad = objective.make_value_and_grad(challenge, lambda p: p)(params)
    (loss, metric), auto_grad = worst_case.make_value_and_grad(challenge, "auto")(params)
    assert float(loss) == pytest.approx(float(loss0), rel=1e-4)
    assert float(metric) == pytest.approx(float(metric0), rel=1e-4)
    # The specification is not met, so `auto` gives the direction of the loss gradient.
    assert float(metric) < 0
    expected = np.asarray(loss_grad.array / jnp.sqrt(jnp.mean(loss_grad.array**2)))
    np.testing.assert_allclose(auto_grad.array, expected, atol=1e-2)

    # A small step along the worst-case gradient must lower the eval metric.
    _, grad = worst_case.make_value_and_grad(challenge, "worst", 1e-3)(params)
    moved = dataclasses.replace(params, array=params.array + 1e-3 * grad.array)
    response, _ = challenge.component.response(moved)
    assert float(challenge.eval_metric(response)) < float(metric)
