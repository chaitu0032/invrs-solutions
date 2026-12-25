"""Tests of the optimisation loop, on a problem that needs no simulation."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from totypes import types

from invrs_solutions.neural_param import measure, optimise, parametrisations, problems, sweep

SHAPE = (24, 20)


def stripes_problem(calls: list[bool]) -> problems.Problem:
    """Return a problem whose best design has solid rows 6 to 17, and thickness 0.8."""
    template = types.Density2DArray(
        array=jnp.full(SHAPE, 0.5),
        lower_bound=0.0,
        upper_bound=1.0,
        minimum_width=3,
        minimum_spacing=3,
        periodic=(True, True),
    )
    target = np.zeros(SHAPE)
    target[6:18] = 1.0

    @jax.value_and_grad
    def error(values):
        return jnp.mean((values[0] - target) ** 2) + (values[1] - 0.8) ** 2 + 1e-3

    def simulate(array, extra, coarse):
        calls.append(coarse)
        value, grads = error((jnp.asarray(array), jnp.asarray(extra)))
        return problems.Outcome(
            float(jnp.log(value)), 1 - float(value), np.asarray(grads[0]), float(grads[1])
        )

    return problems.Problem("stripes", template, simulate, (0.5, 1.5), 0.7)


@pytest.mark.parametrize("method", parametrisations.METHODS)
def test_every_method_finds_the_target_with_the_same_number_of_simulations(method):
    calls: list[bool] = []
    rate = 0.1 if method == parametrisations.PIXEL else 0.003
    settings = optimise.Settings(method, 0, rate, steps=40, extra_rate=0.05)
    result = optimise.run(stripes_problem(calls), settings)
    assert len(calls) == len(result.history) == 40
    assert sum(calls) == 12  # The first 30% are coarse.
    assert result.legal_metric == max(
        s.eval_metric for s in result.history if s.stage == optimise.LEGAL
    )
    assert result.legal_metric > 0.95
    assert abs(result.legal_extra - 0.8) < 0.1
    assert measure.measure(result.legal, 3, (True, True)).legal
    assert result.history[23].beta == pytest.approx(settings.beta_end)


def test_invalid_settings_are_rejected():
    valid = {"method": "pixel", "seed": 0, "learning_rate": 0.1}
    for change in ({"method": "x"}, {"learning_rate": 0.0}, {"legal_fraction": 1.0}):
        with pytest.raises(ValueError):
            optimise.Settings(**{**valid, **change})


def test_learning_rates_are_chosen_by_the_mean_loss_of_legal_designs():
    def record(method, rate, seed, loss):
        task = dataclasses.asdict(sweep.Task("p", sweep.TUNE, method, seed, rate, 2))
        history = [{"stage": "grey", "log_loss": -99.0}, {"stage": "legal", "log_loss": loss}]
        return {"task": task, "history": history}

    records = [
        record(method, rate, seed, loss)
        for method in parametrisations.METHODS
        for rate, losses in ((0.1, (0.0, 5.0)), (0.2, (2.0, 2.0)))
        for seed, loss in enumerate(losses)
    ]
    assert set(sweep.choose_rates(records).values()) == {0.2}
    assert sweep.rates_at_an_end(records) == list(parametrisations.METHODS)
    with pytest.raises(ValueError, match="no tuning runs"):
        sweep.choose_rates(records[:4])


def test_methods_get_equal_budgets():
    tasks = sweep.tuning_tasks("metagrating", 200, 4)
    counts = {m: sum(t.method == m for t in tasks) for m in parametrisations.METHODS}
    assert len(set(counts.values())) == 1
    assert min(t.seed for t in tasks) >= 100  # Not used in the comparison.
    extra = sweep.extra_tasks("metagrating", 200, 2, ["cnn=1e-05"])
    assert [(t.method, t.learning_rate, t.seed) for t in extra] == [
        ("cnn", 1e-05, 1000),
        ("cnn", 1e-05, 1001),
    ]


def test_every_run_has_its_own_files(tmp_path):
    tasks = sweep.tuning_tasks("metagrating", 200, 4)
    rates = dict.fromkeys(parametrisations.METHODS, 0.01)
    tasks += sweep.comparison_tasks("metagrating", 200, [0, 1], rates)
    assert len({task.path(tmp_path).with_suffix(".json") for task in tasks}) == len(tasks)
