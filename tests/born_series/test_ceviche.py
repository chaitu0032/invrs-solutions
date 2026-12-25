"""Tests of the ceviche cross-check on the lightweight bend, which is small."""

import pathlib

import numpy as onp
import pytest

from invrs_solutions.born_series import ceviche, crosscheck_ceviche, slab, solver

NAME = "ceviche_lightweight_waveguide_bend"


def _design() -> onp.ndarray:
    """Return an L-shaped guide."""
    design = onp.zeros((40, 40))
    design[:25, 15:25] = 1
    design[15:25, :25] = 1
    return design


def test_exact_and_discrete_modes_agree() -> None:
    k0, spacing = 5.0, 0.005
    points = (onp.arange(400) + 0.5) * spacing
    eps = onp.where(onp.abs(points - 1) < 0.2, 12.25, 2.25)
    for order in (1, 2):
        exact = slab.exact(points, (0.8, 1.2), (12.25, 2.25), k0, order)
        discrete = slab.finite_difference(eps, spacing, k0, order)
        overlap = abs(exact.profile @ discrete.profile) / onp.linalg.norm(exact.profile)
        assert exact.beta == pytest.approx(discrete.beta, rel=2e-3)
        assert overlap == pytest.approx(1, abs=1e-4)
    with pytest.raises(ValueError, match="does not guide"):
        slab.exact(points, (0.8, 1.2), (12.25, 2.25), k0, 4)


@pytest.mark.parametrize("grey", [1.0, 0.25])
def test_finite_difference_twin_matches_the_official_solver(grey: float) -> None:
    design = _design()
    design[25:27, 15:25] = grey
    device = ceviche.make_device(NAME, design)
    disc = ceviche.discretise(device, derivative=solver.FINITE_DIFFERENCE)
    solution, powers = ceviche.solve_wavelength(disc, device.wavelengths[0])
    assert solution.residual < 1e-7
    official, _ = device.challenge.component.ceviche_model.simulate(
        design, wavelengths_nm=onp.asarray([device.wavelengths[0] * 1e3]), max_parallelizm=1
    )
    onp.testing.assert_allclose(powers, onp.abs(official[0, 0]) ** 2, atol=3e-3)


@pytest.mark.parametrize("oversample", [1, 2])
@pytest.mark.parametrize("border_um", [0.4, 0.5])
def test_monitor_reads_the_field_and_its_slope(oversample: int, border_um: float) -> None:
    device = ceviche.make_device(NAME, _design())
    disc = ceviche.discretise(device, oversample, border_um=border_um)
    port = device.ports[0]
    size, spacing = disc.grid.shape[port.axis], disc.grid.spacing
    k, points = 2 * onp.pi * 3 / (size * spacing), (onp.arange(size) + 0.5) * spacing
    position = (port.monitor + disc.border[port.axis]) * device.pixel
    value, slope = ceviche._plane_weights(disc, port)
    for offset in (0.0, 1.0):  # A constant field exposes a wrong weight of the mean.
        field = offset + onp.cos(k * points)
        assert value @ field == pytest.approx(offset + onp.cos(k * position), abs=1e-9)
        assert slope @ field == pytest.approx(-k * onp.sin(k * position), abs=1e-6)


def test_crosscheck_agrees_with_official_score() -> None:
    device = ceviche.make_device(NAME, _design())
    official = crosscheck_ceviche.official(device, _design())
    disc = ceviche.discretise(device, derivative=solver.FINITE_DIFFERENCE)
    row = crosscheck_ceviche.crosscheck(disc, solver.COCR, "complex128", 1e-6)
    assert row["converged"]
    assert row["eval_metric"] == pytest.approx(official["eval_metric"], rel=0.05)


def test_rejects_bad_designs(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "bad.csv"
    onp.savetxt(path, onp.full((2, 2), 1.5), delimiter=",")
    with pytest.raises(ValueError, match="outside 0 to 1"):
        ceviche.load_design(path)
    with pytest.raises(ValueError, match="expected"):
        ceviche.make_device(NAME, onp.zeros((3, 3)))
