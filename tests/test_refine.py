"""Tests of the discrete refinement, mostly on a small synthetic wave problem."""

import dataclasses
import types

import jax
import numpy as np
import pytest
import scipy.sparse as sp
from test_refine_masks import assert_meets_constraints, make_density
from totypes import types as totypes_types

from invrs_solutions import (
    challenges,
    designs,
    fdfd_solver,
    refine,
    refine_masks,
    refine_search,
    refine_waves,
    run,
)

PADDING = 4
OPTIONS = refine.Options(steps=40, pool=300, max_changed=16)
MODES = ("all pixels", "boundaries", "part of boundaries", "first order")


def select_mode(monkeypatch: pytest.MonkeyPatch, mode: str) -> refine.Options:
    """Return the options for `mode`, and lower the size limit so that it applies."""
    if mode == "all pixels":
        return OPTIONS
    monkeypatch.setattr(refine_search, "MAX_FREE_PIXELS", 0)
    if mode == "first order":
        return dataclasses.replace(OPTIONS, first_order=True)
    return dataclasses.replace(OPTIONS, green_pixels=40 if mode == "part of boundaries" else 1000)


def make_problem(density: totypes_types.Density2DArray) -> refine_waves.Problem:
    """Return a damped scalar wave problem with two frequencies and three outputs."""
    size = density.shape[0] + 2 * PADDING
    line = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(size, size))
    laplacian = sp.kron(line, sp.eye(size)) + sp.kron(sp.eye(size), line)
    index = np.arange(size**2).reshape(size, size)
    source = np.zeros(size**2, dtype=complex)
    source[index[size // 2, 1]] = 1.0
    outputs = np.zeros((3, size**2), dtype=complex)
    outputs[[0, 1, 2], index[[4, size // 2, size - 5], -2]] = 1.0
    systems = tuple(
        refine_waves.LinearSystem(
            void_matrix=sp.csc_matrix(-laplacian - (0.2 + 0.05j) * k * sp.eye(size**2)),
            weight=-0.5 * k,
            pixels=index[PADDING:-PADDING, PADDING:-PADDING].ravel(),
            source=source,
            outputs=sp.csr_matrix(outputs),
        )
        for k in (1.0, 1.1)
    )

    def margins(amplitudes: np.ndarray) -> np.ndarray:
        power = 100 * np.abs(amplitudes) ** 2
        return np.concatenate([power[..., 1] - 1, 1 - power[..., 0]], axis=-1)

    grid = refine_masks.make_grid(density)
    return refine_waves.Problem(grid, systems, margins, fdfd_solver.FactorizationCache())


@pytest.fixture(name="density")
def fixture_density() -> totypes_types.Density2DArray:
    return make_density()


@pytest.fixture(name="problem")
def fixture_problem(density) -> refine_waves.Problem:
    return make_problem(density)


def test_predictions_are_exact(problem, density):
    rng = np.random.default_rng(0)
    mask = designs.solid_mask(density).ravel()
    state = refine_waves.simulate(problem, mask, np.flatnonzero(problem.grid.free))
    for _ in range(5):
        moves = refine_masks.random_moves(problem.grid, state.mask, rng, 6)
        predicted = refine_waves.predict(state, moves)
        for move, amplitudes in zip(moves, predicted, strict=True):
            simulated = refine_waves.simulate(problem, refine_masks.flipped(state.mask, move))
            np.testing.assert_allclose(amplitudes, simulated.amplitudes, rtol=1e-4)
        state = refine_waves.apply_move(problem, state, moves[0])


def test_boundary_predictions_are_exact(monkeypatch, problem, density):
    monkeypatch.setattr(refine_waves, "MAX_UPDATES", 3)
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(problem.grid, designs.solid_mask(density).ravel(), rng)[0]
    pixels = refine_masks.pixels_to_move(problem.grid, mask, np.zeros_like(mask), 1000, rng)
    state = base = refine_waves.simulate(problem, mask, pixels)
    orbits = np.unique(problem.grid.partners[pixels], axis=0)
    for _ in range(12):
        move = np.unique(rng.choice(orbits, 3))
        state = refine_waves.apply_move(problem, state, move)
        simulated = refine_waves.simulate(problem, state.mask)
        np.testing.assert_allclose(state.amplitudes, simulated.amplitudes, rtol=1e-4)
        assert state.waves[0].green is base.waves[0].green
    outside = np.setdiff1d(np.arange(mask.size), pixels)[:1]
    with pytest.raises(ValueError, match="does not cover"):
        refine_waves.predict(state, [outside])


def test_green_matrix_uses_symmetry_only_when_it_holds(problem, density):
    mask = designs.solid_mask(density).ravel()
    pixels = np.flatnonzero(problem.grid.free)
    alone = np.arange(mask.size)[:, np.newaxis]
    plain = dataclasses.replace(problem, grid=dataclasses.replace(problem.grid, partners=alone))
    lopsided = refine_masks.flipped(mask, pixels[:3])
    for design in (mask, lopsided):
        expected = refine_waves.simulate(plain, design, pixels).waves[0].green
        found = refine_waves.simulate(problem, design, pixels).waves[0].green
        np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())


def test_first_order_prediction_is_the_gradient(problem, density):
    mask = designs.solid_mask(density).ravel()
    state = refine_waves.simulate(problem, mask)
    move = np.flatnonzero(problem.grid.free)[:2]
    step = 1e-6
    nearby = mask + step * np.where(np.isin(np.arange(mask.size), move), 1 - 2.0 * mask, 0)
    slopes = refine_waves.predict(state, [move])[0] - state.amplitudes
    changes = [
        refine_waves._solve(problem, system, nearby, None).amplitudes for system in problem.systems
    ] - state.amplitudes
    np.testing.assert_allclose(changes, step * slopes, rtol=1e-3)


@pytest.mark.parametrize("mode", MODES)
def test_optimize_improves_on_every_feasible_start(monkeypatch, problem, density, mode):
    options = select_mode(monkeypatch, mode)
    mask = designs.solid_mask(density).ravel()
    rounds = []
    best = refine_search.optimize(
        problem, mask, 8, 1, options, lambda result, state: rounds.append((result, state))
    )
    assert len(rounds) <= 8
    assert_meets_constraints(density, best.mask)
    starts = refine_masks.feasible_masks(problem.grid, mask, np.random.default_rng(1))
    assert best.metric > max(refine_waves.simulate(problem, m).metric for m in starts)
    assert best.metric == pytest.approx(refine_waves.simulate(problem, best.mask).metric)
    saved = [state.metric for result, state in rounds if result.is_best]
    assert saved == sorted(saved) and saved[-1] == best.metric
    assert rounds[0][0].stage == "input" and rounds[0][0].violations > 0


@pytest.mark.parametrize("mode", MODES)
def test_optimize_accepts_a_feasible_start(monkeypatch, problem, density, mode):
    options = select_mode(monkeypatch, mode)
    rng = np.random.default_rng(0)
    start = refine_masks.feasible_masks(problem.grid, designs.solid_mask(density).ravel(), rng)[0]
    best = refine_search.optimize(problem, start, 4, 0, options)
    assert_meets_constraints(density, best.mask)
    assert best.metric > refine_waves.simulate(problem, start).metric


@pytest.mark.parametrize("limit", [4, 20])
def test_selection_respects_the_trust_region(problem, density, limit):
    rng = np.random.default_rng(0)
    mask = refine_masks.feasible_masks(problem.grid, designs.solid_mask(density).ravel(), rng)[0]
    state = refine_waves.simulate(problem, mask)
    found = refine_search.select_moves(problem, state, rng, limit, 200, 0.003)
    changed = np.flatnonzero(found.mask != mask)
    assert 0 < changed.size <= limit and found.is_feasible
    assert found.metric > state.metric
    predicted = refine_waves.predict(state, [changed])[0]
    np.testing.assert_allclose(found.amplitudes, predicted)


def test_soft_minimum_is_close_to_the_worst_margin():
    margins = np.random.default_rng(0).normal(size=(50, 18))
    for softness in (0.05, 0.003):
        soft = refine_search.soft_minimum(margins, softness)
        worst = margins.min(axis=1)
        assert (soft <= worst).all() and (soft >= worst - softness * np.log(18)).all()


def test_drifted_predictions_are_recomputed(problem, density):
    mask = designs.solid_mask(density).ravel()
    exact = refine_waves.simulate(problem, mask, np.flatnonzero(problem.grid.free))
    drifted = dataclasses.replace(exact, margins=exact.margins + 1.0)
    stages = []
    simulator = refine_search.Simulator(
        problem, 2, float("inf"), lambda result, state: stages.append(result.stage)
    )
    verified = refine_search._verify(simulator, drifted, "exact", np.random.default_rng(0), OPTIONS)
    assert len(stages) == 2 and not simulator.can_run
    assert verified.metric == pytest.approx(exact.metric)
    np.testing.assert_allclose(verified.waves[0].green, exact.waves[0].green)


def test_too_few_simulations_are_rejected(problem, density):
    with pytest.raises(ValueError, match="max_simulations"):
        refine_search.optimize(problem, designs.solid_mask(density).ravel(), 1)


def test_ceviche_problem_matches_the_gym():
    challenge = challenges.make("ceviche_lightweight_waveguide_bend")
    params = challenge.component.init(jax.random.PRNGKey(0))
    problem = refine_waves.make_problem(challenge, params, fdfd_solver.install())
    evaluation = run.evaluate(challenge, params)
    state = refine_waves.simulate(problem, designs.solid_mask(params).ravel())
    assert state.metric == pytest.approx(evaluation.eval_metric, rel=1e-3)
    assert refine_waves.loss(challenge, state) == pytest.approx(evaluation.loss, rel=1e-3)


def test_every_improvement_is_saved(monkeypatch):
    options = select_mode(monkeypatch, "part of boundaries")
    challenge = challenges.make("ceviche_lightweight_waveguide_bend")
    params = challenge.component.init(jax.random.PRNGKey(0))
    saved = []
    result = refine.refine_with_history(challenge, params, 6, options=options, save=saved.append)
    assert len(saved) == sum(r.is_best for r in result.rounds) >= 1
    np.testing.assert_array_equal(saved[-1].array, result.params.array)
    assert run.evaluate(challenge, saved[-1]).eval_metric == pytest.approx(
        result.eval_metric, abs=1e-3
    )


@pytest.mark.parametrize("changes", [{"grid_nm": 20}, {"shift_nm": 2.0}])
def test_other_versions_are_recorded_on_the_default_challenge(monkeypatch, tmp_path, changes):
    name = "ceviche_mode_converter"
    coarse, default = challenges.make(name, **changes), challenges.make(name)
    key = jax.random.PRNGKey(0)
    start = designs.binarize(coarse.component.init(key))
    designs.save(tmp_path / "start" / "params.npz", start)
    evaluated = []

    def refine_nothing(challenge, params, *_, save):
        save(params)
        return refine.Refinement(params, 0.5, (), ())

    def evaluate(challenge, params):
        wavelengths = challenge.component.ceviche_model.output_wavelengths
        evaluated.append((params.shape, len(wavelengths)))
        return run.Evaluation(params, None, None, 0.1, 0.5, 8, 8)

    monkeypatch.setattr(refine, "refine_with_history", refine_nothing)
    monkeypatch.setattr(run, "evaluate", evaluate)
    written = {}

    def write(**values):
        written.update(values)
        return types.SimpleNamespace(run_id="run")

    monkeypatch.setattr(refine.records, "write", write)
    monkeypatch.setattr(refine, "_finish", lambda *args: None)
    refine.run_refinement(
        name, tmp_path / "start" / "params.npz", 1, results_dir=tmp_path, **changes
    )

    shape = default.component.init(key).shape
    count, default_count = (
        len(c.component.ceviche_model.output_wavelengths) for c in (coarse, default)
    )
    assert evaluated == [(start.shape, count), (shape, default_count)]
    assert written["grid_nm"] == changes.get("grid_nm")
    assert written["params"].shape == shape
    assert set(np.unique(written["params"].array)) <= {0.0, 1.0}
