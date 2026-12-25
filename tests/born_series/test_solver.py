"""Tests of the solver against dense algebra and Mie theory."""

import dataclasses

import jax.numpy as jnp
import numpy as onp
import pytest

from invrs_solutions.born_series import media, mie, solver, validate

COARSE = validate.Case(1.5, 0.4, spacing=0.05, absorber=2.0)


def _dense_scalar(grid: solver.Grid, k2: onp.ndarray) -> onp.ndarray:
    """Return the matrix of `-laplacian - k2` built column by column."""
    kx, ky = grid.wavevectors()
    size = k2.size
    columns = onp.eye(size).reshape(size, *grid.shape)
    laplacian = onp.fft.ifft2((kx**2 + ky**2) * onp.fft.fft2(columns))
    return (laplacian - k2 * columns).reshape(size, size).T


@pytest.mark.parametrize("method", validate.METHODS)
def test_matches_dense_solution(method: str) -> None:
    rng = onp.random.default_rng(0)
    grid, k0 = solver.Grid((12, 10), 0.1), 6.0
    eps = rng.uniform(1, 6, grid.shape) + 0.3j
    source = rng.normal(size=grid.shape) + 1j * rng.normal(size=grid.shape)
    expected = onp.linalg.solve(_dense_scalar(grid, k0**2 * eps), source.ravel())
    system = solver.make_system(grid, k0, jnp.asarray(eps))
    result = solver.solve(system, jnp.asarray(source), method=method, tolerance=1e-12)
    assert result.residual < 1e-12
    onp.testing.assert_allclose(result.field.ravel(), expected, rtol=1e-8)


def test_vector_field_satisfies_maxwell() -> None:
    rng = onp.random.default_rng(1)
    grid, k0 = solver.Grid((15, 11), 0.1), 6.0  # Odd, so no Nyquist.
    eps = rng.uniform(1, 6, grid.shape) + 0.3j
    source = rng.normal(size=(2, *grid.shape)) + 0j
    system = solver.make_system(grid, k0, jnp.asarray(eps), vector=True)
    result = solver.solve(system, jnp.asarray(source), tolerance=1e-12)
    px, py = grid.wavevectors()
    ex, ey = onp.fft.fft2(onp.asarray(result.field))
    curl = px * ey - py * ex
    double_curl = onp.fft.ifft2(onp.stack([-py * curl, px * curl]))
    onp.testing.assert_allclose(
        double_curl - k0**2 * eps * onp.asarray(result.field), source, atol=1e-8
    )


@pytest.mark.parametrize("vector", [False, True])
def test_system_is_complex_symmetric(vector: bool) -> None:
    rng = onp.random.default_rng(2)
    grid = solver.Grid((8, 6), 0.1)
    system = solver.make_system(grid, 6.0, jnp.asarray(rng.uniform(1, 6, (8, 6))), vector=vector)
    shape = (2, 8, 6) if vector else (8, 6)
    a, b = (jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)) for _ in range(2))
    forward = jnp.sum(a * solver.apply_system(system, b))
    onp.testing.assert_allclose(forward, jnp.sum(b * solver.apply_system(system, a)), rtol=1e-12)


@pytest.mark.parametrize("in_plane", [False, True])
def test_mie_field_is_continuous(in_plane: bool) -> None:
    angle, radius = onp.linspace(0.1, 6.2, 9), 0.5
    fields = []
    for rho in (radius - 1e-9, radius + 1e-9):
        x, y = rho * onp.cos(angle), rho * onp.sin(angle)
        wave = onp.exp(6j * x)
        field = mie.scattered_field(x, y, 6.0, radius, 2.4, in_plane=in_plane)
        if in_plane:  # The tangential component is continuous.
            field = -field[0] * onp.sin(angle) + (field[1] + wave) * onp.cos(angle)
        fields.append(field)
    onp.testing.assert_allclose(fields[0], fields[1], atol=1e-6)


@pytest.mark.parametrize("in_plane", [False, True])
@pytest.mark.parametrize("method", validate.METHODS)
def test_agrees_with_mie(method: str, in_plane: bool) -> None:
    row = validate.run(dataclasses.replace(COARSE, in_plane=in_plane), method)
    assert row["residual"] < 1e-8
    assert row["relative_error"] < 0.03


def _interface_transmission(spacing: float) -> float:
    """Return the transmitted amplitude from index 2.4 to vacuum, over the exact one."""
    k0, index, border, length, width = 10.0, 2.4, 2.5, 4.0, 0.04
    size, interface = round((length + 2 * border) / spacing), border + 2.0
    z = (onp.arange(size) + 0.5) * spacing
    loss = media.absorber((1, size), (0, round(border / spacing)), 4.0)
    eps = onp.where(z < interface, index**2, 1.0)[None] + 1j * loss
    sheet = onp.exp(-0.5 * ((z - border - 0.7) / width) ** 2) / (width * onp.sqrt(2 * onp.pi))
    # Unit amplitude each way, after correcting for the thickness of the sheet.
    source = -2j * k0 * index * onp.exp((k0 * index * width) ** 2 / 2) * sheet
    system = solver.make_system(solver.Grid((1, size), spacing), k0, jnp.asarray(eps))
    result = solver.solve(system, jnp.asarray(source[None]), tolerance=1e-9)
    # Averaging over whole periods removes the ripple from what the absorber reflects.
    beyond = (z > interface + 0.5) & (z < interface + 0.5 + 4 * onp.pi / k0)
    return float(onp.abs(onp.asarray(result.field))[0, beyond].mean()) * (index + 1) / (2 * index)


@pytest.mark.parametrize("method", validate.METHODS)
def test_metal_across_the_field_does_not_diverge(method: str) -> None:
    case = validate.Case(0.2 + 3.4j, 0.2, in_plane=True, spacing=0.04, absorber=1.0)
    row = validate.run(case, method, tolerance=1e-3, max_iterations=300)
    assert row["residual"] < 1


def test_interface_error_is_second_order() -> None:
    coarse, medium, fine = (_interface_transmission(h) for h in (0.02, 0.01, 0.005))
    assert fine == pytest.approx(1, abs=5e-4)
    # Differences cancel the small error of the absorber, which does not depend on the grid.
    assert (coarse - medium) / (medium - fine) == pytest.approx(4, abs=0.5)


def test_gmres_residual_never_rises() -> None:
    k0, grid = 10.0, solver.Grid((1, 400), 0.02)
    loss = media.absorber(grid.shape, (0, 125), 4.0)
    eps = onp.where(onp.arange(400) < 200, 5.76, 1.0)[None] + 1j * loss
    source = jnp.zeros(grid.shape).at[0, 150].set(1.0)
    system = solver.make_system(grid, k0, jnp.asarray(eps))
    result = solver.solve(system, source, tolerance=1e-8, max_iterations=1000)
    history = onp.asarray(result.history)
    history = history[onp.isfinite(history)]
    assert result.residual < 1e-8
    assert onp.all(onp.diff(history) <= 0)


def test_rejects_unsupported_requests() -> None:
    grid, eps = solver.Grid((4, 4), 0.1), jnp.ones((4, 4))
    with pytest.raises(ValueError, match="spectral"):
        solver.make_system(grid, 1.0, eps, vector=True, derivative=solver.FINITE_DIFFERENCE)
    with pytest.raises(ValueError, match="Unknown method"):
        solver.solve(solver.make_system(grid, 1.0, eps + 1j), eps, method="other")
    with pytest.raises(ValueError, match="Unknown derivative"):
        solver.make_system(grid, 1.0, eps, derivative="other")
