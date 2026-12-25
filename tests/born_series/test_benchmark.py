"""Tests of the benchmark cases, and of the solver in one and three dimensions."""

import json
import pathlib

import jax.numpy as jnp
import numpy as onp
import pytest

from invrs_solutions.born_series import benchmark, mie, solver


def _error(field: onp.ndarray, exact: onp.ndarray) -> float:
    """Return the relative error after the best complex scaling of `field`."""
    scale = onp.vdot(field, exact) / onp.vdot(field, field)
    return float(onp.linalg.norm(field * scale - exact) / onp.linalg.norm(exact))


@pytest.mark.parametrize("name", ["scalar-2d", "vector-3d"])
def test_free_space_gives_a_plane_wave(name: str) -> None:
    field, row = benchmark.run(benchmark.CASES[name], 6, solver.GMRES)
    x = onp.arange(field.shape[0]) / 6
    wave = onp.exp(2j * onp.pi * x).reshape(-1, *[1] * (field.ndim - 1)) * onp.ones(field.shape)
    # The band-limited source also has a near field, so leave out the first wavelengths.
    assert row["residual"] < 1e-4
    assert _error(field[18:], wave[18:]) < 0.02


def test_cylinder_agrees_with_mie() -> None:
    small = benchmark.Case((8.0, 8.0), (False, False), radius=1.0)
    field, row = benchmark.run(small, 10, solver.GMRES)
    x = (onp.arange(80) + 1) / 10 - 4
    exact = mie.scattered_field(x[:, None] + 1e-9, x[None, :] + 1e-9, 2 * onp.pi, 1.0, 1.2)
    assert row["residual"] < 1e-4
    assert _error(field, exact) < 0.15


def test_vector_form_in_three_dimensions() -> None:
    rng = onp.random.default_rng(3)
    grid, k0 = solver.Grid((7, 9, 5), 0.1), 6.0
    eps = rng.uniform(1, 4, grid.shape) + 0.3j
    source = rng.normal(size=(3, *grid.shape)) + 0j
    system = solver.make_system(grid, k0, jnp.asarray(eps), vector=True)
    field = onp.asarray(solver.solve(system, jnp.asarray(source), tolerance=1e-12).field)
    spectrum, p = onp.fft.fftn(field, axes=(1, 2, 3)), grid.wavevectors()
    along = sum(q * f for q, f in zip(p, spectrum, strict=True))
    square = sum(q**2 for q in p)
    curl = onp.stack([square * f - q * along for q, f in zip(p, spectrum, strict=True)])
    left = onp.fft.ifftn(curl, axes=(1, 2, 3)) - k0**2 * eps * field
    onp.testing.assert_allclose(left, source, atol=1e-8)


def test_command_line_writes_fields(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["benchmark", "--case", "scalar-1d", "--ppw", "5", "--output", str(tmp_path)]
    )
    benchmark.main()
    rows = json.loads((tmp_path / "scalar-1d_complex64.json").read_text())
    assert [row["method"] for row in rows] == [solver.GMRES, solver.BORN]
    assert onp.load(tmp_path / rows[0]["field"]).shape == (250,)
