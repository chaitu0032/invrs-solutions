"""Tests of the whole-lens simulation on a small lens."""

import jax.numpy as jnp
import numpy as onp
import pytest

from invrs_solutions.born_series import large, solver


@pytest.mark.parametrize("f_number", [1.0, 4.0])
def test_ideal_lens_focuses_its_power(f_number: float) -> None:
    lens, step = large.Lens(20.0, f_number=f_number), 0.02
    x = (onp.arange(1000) + 0.5 - 500) * step
    phase = -2j * onp.pi / lens.wavelength * (onp.hypot(x, lens.focal) - lens.focal)
    result = large.focus(lens, onp.exp(phase), None, step, lens.focal)
    assert 0.85 < result["power"] / 20.0 < 1.0
    assert result["peak"] > 15 / f_number


def test_repeated_pillars_transmit_like_one() -> None:
    lens, numerics = large.Lens(4.4), large.Numerics(border=1.5)
    pillar = large._pillar(lens, 4, 1)
    means = []
    for repeats, dtype, tolerance in ((1, jnp.complex128, 1e-8), (3, jnp.complex64, 1e-5)):
        solid = onp.tile(pillar, repeats)
        field, *_ = large._solve(
            lens, numerics, solid, onp.ones(solid.size), 0, dtype, tolerance, solver.GMRES
        )
        means.append(field.mean())
    assert abs(means[0] - means[1]) < 1e-3
    assert 0.5 < abs(means[0]) ** 2 / lens.index < 1.0  # Transmitted power.


def test_small_lens_focuses() -> None:
    row = large.run(large.Lens(2.2), large.Numerics(border=1.0), tolerance=1e-3)
    assert row["pillars"] == 10
    assert row["residual"] <= 1.1e-3
    assert 0.1 < row["efficiency_full_wave"] < 1.0
    assert 0.1 < row["efficiency_unit_cells"] < 1.0
