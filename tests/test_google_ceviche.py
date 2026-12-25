"""Tests that the prefab challenges match `ceviche_challenges` used directly."""

import ceviche_challenges.wdm.model as wdm_model
import ceviche_challenges.wdm.prefabs as wdm_prefabs
import jax
import numpy as np
import pytest

from invrs_solutions import challenges
from invrs_solutions.google_ceviche import prefabs


@pytest.mark.parametrize("name", list(prefabs.PREFABS))
def test_prefab_builds_with_matching_design_grid(name):
    challenge = challenges.make(name)
    params = challenge.component.init(jax.random.PRNGKey(0))
    assert params.shape == challenge.component.ceviche_model.design_variable_shape
    assert params.fixed_solid.any() and params.fixed_void.any()


def test_response_equals_direct_simulation():
    challenge = challenges.make("google_wdm")
    params = challenge.component.init(jax.random.PRNGKey(0))
    response, _ = challenge.component.response(params)
    model = wdm_model.WdmModel(wdm_prefabs.wdm_sim_params(), wdm_prefabs.wdm_spec())
    direct, _ = model.simulate(np.asarray(params.array, float), max_parallelizm=1)
    np.testing.assert_allclose(response.s_parameters, direct, atol=1e-5)
