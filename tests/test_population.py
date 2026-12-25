"""Tests of runs with checkpoints and of successive halving."""

import csv
import dataclasses
import types
import uuid

import jax
import numpy as np
import pytest
from test_latent import make_density, make_target, matching

from invrs_solutions import challenges, designs, feasible_run, latent, population

FULL = "ceviche_waveguide_bend"
LIGHTWEIGHT = "ceviche_lightweight_waveguide_bend"
SETTINGS = latent.Settings(brush_size=6)


def _toy_problem(name, grid_nm, objective):
    """Stand in for a challenge whose default grid has 48 pixels, or 24 at 20 nm."""
    size = 48 if grid_nm is None else 48 * 10 // grid_nm
    shape = (size, size)
    target = make_target(shape, size=6 if grid_nm is None else 3)
    return feasible_run.Problem(types.SimpleNamespace(), make_density(shape), matching(target))


@pytest.fixture
def recorded(monkeypatch):
    """Replace evaluation and recording, and return the list of recorded calls."""
    calls = []

    def write(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(run_id=uuid.uuid4().hex)

    monkeypatch.setattr(feasible_run.harness, "evaluate", lambda challenge, params: params)
    monkeypatch.setattr(feasible_run.records, "write", write)
    return calls


def _runner(tmp_path, config, **kwargs):
    return feasible_run.Runner(
        config,
        results_dir=tmp_path / "results",
        checkpoint=tmp_path / "state.npz",
        make_problem=_toy_problem,
        log=lambda line: None,
        **kwargs,
    )


def test_plans_are_parsed_and_checked():
    plan = feasible_run.parse_plan(["100@20", "50@10", "30"])
    config = feasible_run.Config(FULL, SETTINGS, plan)
    assert [(s.steps, s.grid_nm) for s in config.plan] == [(100, 20), (50, None), (30, None)]
    assert feasible_run.Config.from_json(config.to_json()) == config
    with pytest.raises(ValueError, match="Invalid plan"):
        feasible_run.parse_plan(["x@20"])
    start = feasible_run.Segment(5, 40)
    started = dataclasses.replace(config, density_start=start)
    assert feasible_run.Config.from_json(started.to_json()) == started
    with pytest.raises(ValueError, match="not both"):
        dataclasses.replace(started, init_from="params.npz")
    with pytest.raises(ValueError, match="Grids"):
        feasible_run.Config(LIGHTWEIGHT, SETTINGS, plan)


def test_a_run_continues_from_its_checkpoint_across_grids(tmp_path, recorded):
    plan = feasible_run.parse_plan(["12@20", "10@10"])
    config = feasible_run.Config(FULL, dataclasses.replace(SETTINGS, patience=4), plan)
    whole = _runner(tmp_path / "a", config).run()
    first = _runner(tmp_path / "b", config).run(max_segments=1)
    assert first.grid_nm == 20 and len(first.scores) == 1 and not first.run_id
    second = _runner(tmp_path / "b", config).run()
    assert [s.loss for s in second.state.history] == [s.loss for s in whole.state.history]
    assert second.scores == whole.scores and len(second.scores) == 2
    assert len(recorded) == 2 and recorded[0]["params"].shape == (48, 48)
    assert [s.stage for s in whole.state.history[11:13]] == ["20nm beta=4", "beta=4"]
    _runner(tmp_path / "b", config).run()
    assert len(recorded) == 2  # A finished run is not recorded again.
    with pytest.raises(ValueError, match="other settings"):
        _runner(tmp_path / "b", dataclasses.replace(config, settings=SETTINGS)).run()


def test_a_run_out_of_time_can_be_finished_early(tmp_path, recorded):
    config = feasible_run.Config(FULL, SETTINGS, feasible_run.parse_plan(["12@20", "10@10"]))
    _runner(tmp_path, config).run(max_segments=1)
    late = _runner(tmp_path, config, stop_at=0.0)
    progress = late.run()
    assert len(progress.scores) == 1 and progress.state.step == 12 and not recorded
    assert late.finish(progress).run_id
    assert recorded[0]["params"].shape == (48, 48)  # Made again on the default grid.
    assert _runner(tmp_path, config).run().run_id  # Continued later, so recorded again.
    assert len(recorded) == 2 and len(recorded[1]["history"]) == 22


def test_a_run_on_a_coarse_grid_also_saves_its_exact_design(tmp_path, recorded):
    config = feasible_run.Config(FULL, SETTINGS, feasible_run.parse_plan(["6@20"]))
    runner = _runner(tmp_path, config)
    progress = runner.run()
    exact = feasible_run.Runner(config, make_problem=_toy_problem)._optimizer(20)
    expected = exact.design(progress.state)
    saved = designs.load(
        tmp_path / "results" / FULL / progress.run_id / "params_20nm.npz",
        like=make_density((24, 24)),
    )
    np.testing.assert_array_equal(saved.array, expected.array)


def test_scheduling_prefers_promotion_then_new_members():
    def choose(scores, started, busy=()):
        return population.next_member(scores, set(started), set(busy), 3, 0.5)

    assert choose([(), (), ()], []) == 0
    assert choose([(1.0,), (), ()], [0]) == 1  # One result is too few to promote from.
    assert choose([(1.0,), (2.0,), ()], [0, 1]) == 1
    assert choose([(1.0,), (2.0,), ()], [0, 1], busy=[1]) == 2
    assert choose([(1.0,), (2.0, 2.5), ()], [0, 1]) == 2
    assert choose([(1.0, 9.0), (2.0, 2.5), (0.0,), (0.5,)], [0, 1, 2, 3]) == 0
    assert choose([(1.0,), (), ()], [0, 1]) == 1  # Interrupted in the first rung.
    assert choose([(1.0, 9.0, 9.0), (2.0, 2.5)], [0, 1]) is None


def _toy_execute(task):
    runner = feasible_run.Runner(
        task.config,
        results_dir=task.results_dir,
        checkpoint=task.checkpoint,
        stop_at=task.stop_at,
        make_problem=_toy_problem,
        log=lambda line: None,
    )
    if task.finish:
        runner.finish()
    else:
        runner.run(max_segments=task.num_segments)
    return True


def _halve(tmp_path, execute=_toy_execute, **kwargs):
    plan = feasible_run.parse_plan(["4@20", "4@20", "4@10"])
    base = feasible_run.Config(FULL, SETTINGS, plan)
    configs = population.make_configs(base, 8, {"betas": [(4.0,), (8.0,)]})
    options = {"keep": 0.5, "workers": 1, "num_recorded": 1, **kwargs}
    return population.run_population(
        configs,
        directory=tmp_path / "population",
        results_dir=tmp_path,
        execute=execute,
        **options,
    )


def test_successive_halving_continues_the_best_members(tmp_path, recorded):
    statuses = _halve(tmp_path)
    rungs = [sum(len(s.scores) > r for s in statuses) for r in range(3)]
    assert rungs[0] == 8 and 4 <= rungs[1] <= 6 and 2 <= rungs[2] <= 4
    finished = [s for s in statuses if len(s.scores) == 3]
    assert all(s.run_id for s in finished)
    best = max(range(8), key=lambda m: statuses[m].scores[0])
    assert len(statuses[best].scores) > 1
    with (tmp_path / "population" / "population.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and {row["betas"] for row in rows} == {"(4.0,)", "(8.0,)"}
    count = len(recorded)
    assert _halve(tmp_path) == statuses and len(recorded) == count  # Nothing is repeated.


def test_a_failed_member_does_not_stop_the_others(tmp_path, recorded):
    def execute(task):
        return False if task.config.settings.seed == 2 else _toy_execute(task)

    statuses = _halve(tmp_path, execute, workers=2)
    assert statuses[2].step == 0
    assert all(status.scores for i, status in enumerate(statuses) if i != 2)


def test_the_best_member_is_recorded_when_time_runs_out(tmp_path, recorded):
    _halve(tmp_path, num_recorded=0)
    recorded.clear()
    population_dir = tmp_path / "population"
    for path in population_dir.glob("member*.npz"):  # Forget members on the final grid.
        if feasible_run.read_summary(path)["run_id"]:
            path.unlink()
    statuses = _halve(tmp_path, deadline=0.0)
    assert len(recorded) == 1 and sum(bool(s.run_id) for s in statuses) == 1


def test_variations_are_parsed():
    parsed = population.parse_variations(["brush_size=8,9", "betas=4,8", "brush=circle"])
    assert parsed == {"brush_size": [8, 9], "betas": [(4.0,), (8.0,)], "brush": ["circle"]}
    with pytest.raises(ValueError, match="Invalid variation"):
        population.parse_variations(["nope=1"])


def test_simulated_run_is_recorded_and_can_start_another(tmp_path):
    """Simulates the lightweight waveguide bend, for four steps in all."""
    feasible_run.fdfd_solver.install()
    settings = latent.Settings(brush_size=3)
    config = feasible_run.Config(LIGHTWEIGHT, settings, feasible_run.parse_plan(["2"]))
    first = feasible_run.Runner(config, results_dir=tmp_path).run()
    run_dir = tmp_path / LIGHTWEIGHT / first.run_id
    second_config = dataclasses.replace(config, init_from=str(run_dir / "params.npz"))
    second = feasible_run.Runner(second_config, results_dir=tmp_path).run()
    with (tmp_path / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [row["run_id"] for row in rows] == [first.run_id, second.run_id]
    for row in rows:
        assert int(row["minimum_width"]) >= 3 and int(row["minimum_spacing"]) >= 3
        assert float(row["eval_metric"]) == pytest.approx(
            float(row["eval_metric_continuous"]), abs=1e-3
        )
    third_config = dataclasses.replace(config, density_start=feasible_run.Segment(6))
    third = feasible_run.Runner(third_config, results_dir=tmp_path).run()
    assert [s.step for s in third.state.history] == [-6, -5, -4, -3, -2, -1, 0, 1]
    like = challenges.make(LIGHTWEIGHT).component.init(jax.random.PRNGKey(0))
    saved = designs.load(run_dir / "params_binary.npz", like)
    assert set(np.unique(np.asarray(saved.array))) <= {0.0, 1.0}


def test_members_simulated_in_their_own_processes_are_recorded(tmp_path):
    """Simulates the lightweight waveguide bend, one process at a time."""
    config = feasible_run.Config(
        LIGHTWEIGHT, latent.Settings(brush_size=3), feasible_run.parse_plan(["1", "1"])
    )
    statuses = population.run_population(
        population.make_configs(config, 2, {}),
        keep=0.5,
        workers=1,
        directory=tmp_path / "population",
        results_dir=tmp_path,
        execute=population.execute_in_process,
        num_recorded=0,
    )
    logs = [path.read_text() for path in sorted((tmp_path / "population").glob("*.log"))]
    assert sorted(len(status.scores) for status in statuses) == [1, 2], logs
    with (tmp_path / "results.csv").open() as f:
        assert [row["run_id"] for row in csv.DictReader(f)] == [
            s.run_id for s in statuses if s.run_id
        ]
