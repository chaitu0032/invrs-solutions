"""The wavelength-by-wavelength objective must equal the challenge's joint objective."""

import jax
import numpy as np
import pytest

from invrs_solutions import challenges, designs, fdfd_solver, objective, optimizers


@pytest.mark.parametrize("name", ["ceviche_lightweight_wdm", "ceviche_lightweight_power_splitter"])
def test_matches_joint_calculation(name):
    fdfd_solver.install()
    challenge = challenges.make(name)
    to_params = optimizers.project(8.0)
    latents = challenge.component.init(jax.random.PRNGKey(0))

    def joint(v):
        response, _ = challenge.component.response(to_params(v))
        return challenge.loss(response), challenge.eval_metric(response)

    (loss, metric), grad = objective.make_value_and_grad(challenge, to_params)(latents)
    (loss0, metric0), grad0 = jax.jit(jax.value_and_grad(joint, has_aux=True))(latents)
    assert float(loss) == pytest.approx(float(loss0), rel=1e-5)
    assert float(metric) == pytest.approx(float(metric0), rel=1e-5)
    scale = np.abs(np.asarray(grad0.array)).max()
    np.testing.assert_allclose(grad.array, grad0.array, atol=1e-4 * scale, rtol=0)


def test_adjoint_gradient_matches_finite_differences_with_one_factorization_per_wavelength():
    """The adjoint solve reuses the forward factorisation, whatever the number of pixels."""
    cache = fdfd_solver.install()
    challenge = challenges.make("ceviche_lightweight_power_splitter")
    value_and_grad = objective.make_value_and_grad(challenge, lambda params: params)
    params = challenge.component.init(jax.random.PRNGKey(0))
    params = designs.with_array(params, 0.3 + 0.4 * np.asarray(params.array))
    direction = np.random.default_rng(0).normal(size=params.array.shape)

    before = cache.num_factorizations
    (_, _), grad = value_and_grad(params)
    num_wavelengths = len(challenge.component.ceviche_model.output_wavelengths)
    assert cache.num_factorizations - before == num_wavelengths

    def loss(step):
        shifted = designs.with_array(params, np.asarray(params.array) + step * direction)
        return float(value_and_grad(shifted)[0][0])

    step = 1e-3
    expected = (loss(step) - loss(-step)) / (2 * step)
    assert float(np.sum(np.asarray(grad.array) * direction)) == pytest.approx(expected, rel=1e-2)
