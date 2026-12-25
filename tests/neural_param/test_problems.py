"""Tests of the real problems that are cheap enough to simulate."""

import json
import subprocess
import sys
import types

import ceviche.primitives
import jax
import numpy as np
import pytest

from invrs_solutions.neural_param import fdfd, official, optimise, problems, sweep

BEND = "ceviche_lightweight_waveguide_bend"


@pytest.fixture(scope="module")
def original_solver():
    return ceviche.primitives.solve_linear


def test_fast_solver_agrees_with_the_official_score_and_its_gradient(original_solver):
    problem = problems.make(BEND)
    solver = ceviche.primitives.solve_linear
    assert isinstance(solver, fdfd.CachedSolver)
    array = np.clip(0.5 + 0.3 * np.random.default_rng(0).normal(size=(40, 40)), 0, 1)
    outcome = problem.simulate(array, 0.0, False)
    assert solver.num_factorisations == 2  # One for each wavelength; the adjoint reuses it.

    direction = np.random.default_rng(1).normal(size=array.shape)
    step = 1e-5
    high, low = (
        problem.simulate(array + sign * step * direction, 0.0, False).log_loss for sign in (1, -1)
    )
    expected = float(np.sum(outcome.array_grad * direction))
    assert (high - low) / (2 * step) == pytest.approx(expected, rel=1e-3)

    solid = array > 0.5
    fast = problem.simulate(solid.astype(float), 0.0, False).eval_metric
    ceviche.primitives.solve_linear = original_solver
    assert official.Scorer(BEND).score(solid, 0.0)["official"] == pytest.approx(fast, abs=1e-6)


def test_a_short_run_is_saved_and_scored(tmp_path, original_solver):
    task = sweep.Task(BEND, sweep.COMPARE, "mlp", 0, 0.003, 5)
    sweep.execute(task, tmp_path)
    assert "skipped" in sweep.execute(task, tmp_path)
    (record,) = sweep.load(tmp_path, BEND, sweep.COMPARE)
    assert [s["stage"] for s in record["history"]] == ["grey"] * 3 + ["legal"] * 2
    ceviche.primitives.solve_linear = original_solver
    scores = official.score_run(official.Scorer(BEND), task.path(tmp_path).with_suffix(".npz"))
    assert scores["legal"]["legal"]
    assert scores["legal"]["official"] == pytest.approx(record["search_legal_metric"], abs=1e-6)
    json.dumps(scores)


def test_official_scorer_does_not_import_the_fast_solver():
    code = (
        "import sys, invrs_solutions.neural_param.official;"
        "names = ('neural_param.fdfd', 'neural_param.problems');"
        "sys.exit(any(m.endswith(names) for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=False).returncode == 0


def test_splitter_loss_bounds_and_approaches_the_log_of_the_metric(monkeypatch):
    efficiency = 0.015 + 0.002 * np.random.default_rng(0).random((7, 7, 1))
    monkeypatch.setattr(
        problems.splitter_challenge, "extract_orders_for_splitting", lambda *a, **k: efficiency
    )
    response = types.SimpleNamespace(transmission_efficiency=None, expansion=None)
    error = (efficiency.max() - efficiency.min()) / (efficiency.max() + efficiency.min())
    exact = -np.log(efficiency.sum() * (1 - error))
    # Smooth means lie between the extrema, so they underestimate the uniformity error.
    assert float(problems._splitter_loss(response)) < exact
    monkeypatch.setattr(problems, "SPLITTER_EXPONENT", 1e4)
    assert float(problems._splitter_loss(response)) == pytest.approx(exact, abs=2e-3)


def test_unknown_problem_is_rejected():
    with pytest.raises(ValueError, match="Unknown problem"):
        problems.make("photon")
    assert optimise.GREY != optimise.LEGAL and jax.config.jax_enable_x64


def test_scorer_reports_cross_checks_and_power_balance_of_gratings(monkeypatch):
    key, defaults, _ = official.CROSS_CHECKS["metagrating"]
    monkeypatch.setitem(official.CROSS_CHECKS, "metagrating", (key, defaults, 40))
    scorer = official.Scorer("metagrating")
    assert scorer.challenges["official"].component.sim_params.approximate_num_terms == 300
    # Few terms are enough to check the power, and much faster on a CPU.
    scorer.challenges = {"official": scorer.challenges[key], key: scorer.challenges[key]}
    solid = np.zeros((118, 45), bool)
    solid[:50] = True
    found = scorer.score(solid, 0.0)
    assert set(found) == {"official", key, "official_power_balance", f"{key}_power_balance"}
    assert 0 <= found["official"] <= 1
    assert found["official_power_balance"] == pytest.approx(1, abs=0.01)
