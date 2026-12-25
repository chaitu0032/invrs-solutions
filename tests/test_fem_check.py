"""Tests of the finite-element cross-check that need no solve.

The NGSolve tests put the exact guided mode through the mesh, matrix, source and monitors.
They are skipped without NGSolve, which only `scripts/fem/requirements.txt` installs.
"""

import dataclasses
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "fem"))

import fem_check  # noqa: E402
import outlines  # noqa: E402
import problem as problems  # noqa: E402
import slab  # noqa: E402
import verdicts  # noqa: E402

BEND = "ceviche_waveguide_bend", 0.9385
SPLITTER = "ceviche_power_splitter", 0.0942
WAVELENGTH_NM = 1280.0
K0 = 2 * np.pi * 1e3 / WAVELENGTH_NM


@pytest.fixture(scope="module", params=[BEND, SPLITTER], ids=["bend", "splitter"])
def case(request):
    challenge, metric = request.param
    folder = ROOT / "results" / "ceviche" / challenge
    return problems.load(challenge, folder / "params_binary.npz"), folder, metric


def _guide(axis: int = 0) -> problems.Problem:
    """Return a short straight waveguide along `axis`, with one port at each end."""
    solid = np.zeros((130, 200), dtype=bool)
    solid[:, 80:120] = True
    port = problems.Port(axis, 1, 30.5, 36.0, (30.0, 170.0), (80.0, 120.0), 1)
    end = dataclasses.replace(port, sign=-1, source=99.5, monitor=94.0)
    return problems.Problem(
        "synthetic",
        None,
        solid if axis == 0 else solid.T,
        (port, end),
        20,
        0.01,
        2.25,
        12.25,
        (WAVELENGTH_NM,),
    )


def test_problem_matches_the_challenge(case):
    problem, _, _ = case
    model = problem.challenge.component.ceviche_model
    assert problem.pixel_um == pytest.approx(0.01)
    assert (problem.eps_clad, problem.eps_core) == (2.25, 12.25)
    assert problem.solid.shape == tuple(model.shape)
    assert problem.wavelengths_nm == (1265.0, 1270.0, 1275.0, 1285.0, 1290.0, 1295.0)
    for port, original in zip(problem.ports, model.ports, strict=True):
        assert port.core[1] - port.core[0] == 40
        assert port.aperture[1] - port.aperture[0] == original.width
        assert sum(port.core) == sum(port.aperture)  # The guide is centred on the port.
        assert (port.monitor - port.source) * port.sign > 0  # The monitor faces the device.


def test_port_planes_are_where_the_official_solver_samples(case):
    problem, _, _ = case
    first = problem.ports[0]
    assert (first.axis, first.sign, first.source) == (0, 1, 24.5)
    if "bend" in problem.challenge_name:
        assert (first.monitor, first.core) == (28.0, (152.0, 192.0))
        second = problem.ports[1]
        assert (second.axis, second.sign, second.monitor) == (1, 1, 28.0)
    else:  # The splitter's model always puts monitors 5 pixels from the source.
        assert first.monitor == 29.0
        assert [(p.axis, p.sign, p.monitor) for p in problem.ports[1:]] == [(0, -1, 315.0)] * 2


@pytest.mark.parametrize("name", ["ceviche_mode_converter", "ceviche_beam_splitter", "ceviche_wdm"])
def test_other_challenges_can_be_drawn(name, tmp_path):
    from invrs_solutions import challenges

    shape = challenges.make(name).component.ceviche_model.design_variable_shape
    np.savez(tmp_path / "p.npz", leaf_0=np.zeros(shape))
    problem = problems.load(name, tmp_path / "p.npz")
    drawing = outlines.draw(problem, outlines.STAIRCASE, 60)
    assert {"interface", "pml", "outer", "source", "unlit"} == set(drawing.names)
    assert problem.ports[-1].order == (2 if "converter" in name else 1)


def test_official_powers_reproduce_the_official_metric(case):
    problem, folder, metric = case
    powers = problems.official_powers(folder / "power.csv", problem)
    assert problems.window_metric(problem, powers) == pytest.approx(metric, abs=1e-4)


def test_staircase_is_the_exact_pixel_outline(case):
    problem, _, _ = case
    mask = problem.solid.astype(int)
    segments, _ = outlines.staircase(problem.solid)
    length = np.abs(segments[:, 1] - segments[:, 0]).sum()
    assert length == sum(np.abs(np.diff(mask, axis=axis)).sum() for axis in (0, 1))
    inner = mask[20:-20, 20:-20]
    drawing = outlines.draw(problem, outlines.STAIRCASE, 60)
    assert outlines.solid_area(drawing) == pytest.approx(inner.sum())


def test_smooth_outline_stays_within_a_pixel_and_keeps_the_waveguides(case):
    problem, _, _ = case
    exact = outlines.draw(problem, outlines.STAIRCASE, 60)
    smooth = outlines.draw(problem, outlines.SMOOTH, 60)
    assert outlines.solid_area(smooth) == pytest.approx(outlines.solid_area(exact), rel=0.01)
    ends = smooth.points[smooth.edges[[n == "interface" for n in smooth.names]].ravel()]
    corners = exact.points[exact.edges[[n == "interface" for n in exact.names]]]
    assert max(_distance(p, corners) for p in ends) < 1.0
    port = problem.ports[0]
    at_port = ends[np.isclose(ends[:, port.axis], port.source), 1 - port.axis]
    np.testing.assert_allclose(np.sort(at_port)[[0, -1]], port.core, atol=outlines.SIMPLIFY_PX)
    assert np.ptp(at_port) == pytest.approx(np.ptp(port.core), abs=outlines.SIMPLIFY_PX)


def test_touching_corners_and_islands_are_drawn():
    solid = _guide().solid.copy()
    solid[50:54, 30:34] = solid[54:58, 34:38] = True  # Two islands joined at one corner.
    solid[60:66, 95:101] = False  # A hole in the guide.
    problem = dataclasses.replace(_guide(), solid=solid)
    drawing = outlines.draw(problem, outlines.STAIRCASE, 30)
    assert outlines.solid_area(drawing) == pytest.approx(solid[20:-20, 20:-20].sum())


def _distance(point, segments):
    start, step = segments[:, 0], segments[:, 1] - segments[:, 0]
    t = np.clip(np.sum((point - start) * step, 1) / np.sum(step**2, 1), 0, 1)
    return np.min(np.linalg.norm(start + t[:, None] * step - point, axis=1))


@pytest.mark.parametrize("order", [1, 2])
def test_slab_mode_agrees_with_the_official_mode_solver(order):
    from ceviche.constants import C_0
    from ceviche_challenges import modes

    pixels = np.arange(144)
    eps = np.where((pixels >= 52) & (pixels < 92), 12.25, 2.25)
    _, _, beta = modes.solve_modes(eps, K0 * 1e6 * C_0, 1e-8, order)
    mode = slab.solve((0.52, 0.92), 12.25, 2.25, K0, order)
    assert mode.beta == pytest.approx(beta * 1e-6, rel=2e-3)
    inside, outside = mode(np.array([0.92 - 1e-9, 0.92 + 1e-9]))
    assert inside == pytest.approx(outside, abs=1e-6)


def test_verdicts_report_disagreement():
    official = np.array([[4e-4, 0.988]])
    common = dict(official=official, numerical_error=1e-5, trusted=True, record=0.6548)
    assert verdicts.judge(fem=official + 1e-4, fem_metric=0.88, **common)[0] == "agrees"
    assert verdicts.judge(fem=official - [0, 0.01], fem_metric=0.8, **common)[0] == "mixed"
    assert verdicts.judge(fem=official - [0, 0.02], fem_metric=0.7, **common)[0] == "undermines"
    assert verdicts.judge(fem=official, fem_metric=0.65, **common)[0] == "undermines"
    common["trusted"] = False
    assert verdicts.judge(fem=official, fem_metric=0.88, **common)[0] == "untrusted"
    common.update(trusted=True, numerical_error=float("nan"))
    assert verdicts.judge(fem=official, fem_metric=0.88, **common)[0] == "untrusted"


def _fake_case(task, wavelengths, powers):
    """A solved case with the given powers, for testing the report."""
    solutions = tuple(
        SimpleNamespace(
            wavelength_nm=wavelength,
            waves=tuple(
                SimpleNamespace(entering=2.0 * (p == 0), leaving=2 * np.sqrt(power), unit_power=3.0)
                for p, power in enumerate(row)
            ),
            net_outflow=1e-5,
            launch_ratio=1.0,
            residual=1e-12,
            unknowns=10,
        )
        for wavelength, row in zip(wavelengths, powers, strict=True)
    )
    return fem_check.Case(task, solutions, 1.0, 1.0)


@pytest.mark.parametrize("loss, verdict", [(0.0, "agrees"), (0.05, "undermines")])
def test_report_from_solved_cases(case, tmp_path, loss, verdict):
    problem, folder, metric = case
    design = fem_check.Design(problem.challenge_name, folder)
    official = problems.official_powers(folder / "power.csv", problem)
    device = official * (1 - loss)
    straight = np.tile([1e-9, 1.0], (len(official), 1))
    cases = {
        task: _fake_case(
            task, problem.wavelengths_nm, straight if task.geometry == "reference" else device
        )
        for task in fem_check.tasks_for(design)
    }
    tables = fem_check.summarise(design, cases, record=metric / 2)
    assert [row["verdict"] for row in tables["metric"]] == [verdict, verdict]
    assert all(row["passed"] for row in tables["trust"])
    assert len(tables["power"]) == 2 * official.size
    if not loss:
        distance = tables["metric"][0]["distance_from_fem_powers"]
        assert distance == pytest.approx(metric, abs=1e-4)
    raw = [row for item in cases.values() for row in fem_check._raw_rows(item)]
    for name, rows in {**tables, "raw": raw}.items():
        fem_check.write_csv(tmp_path / f"{name}.csv", rows)
        assert len((tmp_path / f"{name}.csv").read_text().splitlines()) == len(rows) + 1


@pytest.fixture(scope="module")
def solver():
    if os.environ.get("FEM_REQUIRED"):
        import ngsolve  # noqa: F401
    else:
        pytest.importorskip("ngsolve")
    import solver

    return solver


def _exact_mode(solver, grid, reflected=0.0):
    """Interpolate the wave launched by the mode source, stretched in the absorbing layer."""
    ngs = solver.ngs
    problem, port = grid.problem, grid.problem.ports[0]
    mode = grid.mode(port, K0)
    along, across = (ngs.x, ngs.y) if port.axis == 0 else (ngs.y, ngs.x)
    thickness = grid.absorber.thickness_nm / 1e3

    def added_depth(coordinate, axis):  # The imaginary part of the stretched coordinate.
        low, high = (edge * problem.pixel_um for edge in grid.drawing.box[axis])
        depth = ngs.IfPos(
            low - coordinate, low - coordinate, ngs.IfPos(coordinate - high, coordinate - high, 0.0)
        )
        return grid.absorber.strength * thickness / 3 * (depth / thickness) ** 3

    offset = along - port.source * problem.pixel_um
    distance = ngs.IfPos(offset, offset, -offset)
    decay = ngs.exp(-mode.beta * added_depth(along, port.axis))
    profile = mode.coefficient(across) * ngs.exp(
        -1j * mode.gamma * added_depth(across, 1 - port.axis)
    )
    wave = ngs.exp(1j * mode.beta * distance) + reflected * ngs.exp(-1j * mode.beta * distance)
    field = ngs.GridFunction(grid.space)
    field.Set(1j / (2 * mode.beta) * profile * wave * decay)
    return field, mode


def _grid(solver, axis=0, order=4):
    level = solver.Level(50.0, 25.0, order)
    return solver.Discretisation(
        _guide(axis), outlines.STAIRCASE, level, solver.Absorber(thickness_nm=300.0)
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_exact_mode_satisfies_the_discrete_equations(solver, axis):
    errors = []
    for order in (2, 4):
        grid = _grid(solver, axis, order)
        matrix, load = grid.assemble(K0)
        field, _ = _exact_mode(solver, grid)
        remainder = load.vec.CreateVector()
        remainder.data = load.vec - matrix.mat * field.vec
        errors.append(solver.ngs.Norm(remainder) / solver.ngs.Norm(load.vec))
    print("relative residual of the exact mode at orders 2 and 4:", errors)
    assert errors[1] < 0.02
    assert errors[1] < errors[0] / 3


@pytest.mark.parametrize("axis", [0, 1])
def test_monitors_separate_directions_and_conserve_power(solver, axis):
    grid = _grid(solver, axis)
    field, mode = _exact_mode(solver, grid)
    near, far = (grid.port_waves(field, port, K0) for port in grid.problem.ports)
    exact = 1 / (2 * mode.beta)
    assert abs(near.entering) == pytest.approx(exact, rel=1e-3)
    assert abs(far.leaving) == pytest.approx(exact, rel=1e-3)
    assert abs(near.leaving) < 2e-3 * exact and abs(far.entering) < 2e-3 * exact
    power = exact**2 * near.unit_power
    assert abs(grid.net_outflow(field)) < 2e-3 * power
    mixed, _ = _exact_mode(solver, grid, reflected=0.3)
    waves = grid.port_waves(mixed, grid.problem.ports[0], K0)
    assert abs(waves.leaving / waves.entering) == pytest.approx(0.3, abs=2e-3)


@pytest.mark.parametrize("geometry", outlines.GEOMETRIES)
def test_design_mesh_keeps_the_solid_area(solver, case, geometry):
    problem, _, _ = case
    grid = solver.Discretisation(problem, geometry, solver.Level(60.0, 15.0, 3), solver.Absorber())
    ngs = solver.ngs
    area = ngs.Integrate(ngs.CF(1.0), grid.mesh, definedon=grid.mesh.Materials("core|back_core"))
    expected = outlines.solid_area(grid.drawing) * problem.pixel_um**2
    assert area == pytest.approx(expected, rel=1e-6)
