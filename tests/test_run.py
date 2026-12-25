"""Fast tests of the harness, on a lightweight ceviche challenge."""

import csv
import os

import jax
import numpy as np
import pytest

from invrs_solutions import challenges, designs, optimizers, run

NAME = "ceviche_lightweight_waveguide_bend"


HEAVY = pytest.mark.skipif("INVRS_HEAVY_TESTS" not in os.environ, reason="needs much memory")


@pytest.mark.parametrize(
    "optimizer",
    [
        optimizers.DENSITY_LBFGSB,
        optimizers.DENSITY_ADAM,
        pytest.param(optimizers.LEVELSET_LBFGSB, marks=HEAVY),
    ],
)
def test_two_steps_write_all_outputs(tmp_path, optimizer):
    record = run.run(NAME, optimizer, steps=2, results_dir=tmp_path)
    run_dir = tmp_path / NAME / record.run_id
    names = {p.name for p in run_dir.iterdir()}
    assert names == {"params.npz", "params_binary.npz", "history.csv", "power.csv", "design.png"}
    with (tmp_path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["challenge"] == NAME and rows[0]["steps"] == "2"
    assert record.solved == (record.eval_metric > 0)

    challenge = challenges.make(NAME)
    like = challenge.component.init(jax.random.PRNGKey(0))
    saved = designs.load(run_dir / "params_binary.npz", like)
    assert set(np.unique(np.asarray(saved.array))) <= {0.0, 1.0}
    assert run.evaluate(challenge, saved).eval_metric == pytest.approx(record.eval_metric, rel=1e-4)


def test_binarize_respects_fixed_pixels_and_symmetry():
    params = challenges.make(NAME).component.init(jax.random.PRNGKey(1))
    solid = designs.solid_mask(params)
    assert solid[params.fixed_solid].all() and not solid[params.fixed_void].any()
    np.testing.assert_array_equal(solid, solid.T)


def test_stage_steps_sum_to_total():
    for steps in (1, 2, 7, 100):
        stages = optimizers.make_stages(optimizers.DENSITY_LBFGSB, steps)
        assert sum(stage.steps for stage in stages) == steps


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError, match="Unknown challenge"):
        challenges.make("nope")
    with pytest.raises(ValueError, match="grid_nm"):
        challenges.make(NAME, grid_nm=20)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        optimizers.make_stages("nope", 1)


def test_solution_criterion_exists_only_for_ceviche():
    assert challenges.is_solved(NAME, 0.1) is True
    assert challenges.is_solved(NAME, -0.1) is False
    assert challenges.is_solved("metagrating", 0.9) is None
