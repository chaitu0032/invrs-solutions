"""Tests of the metalens cross-check on a bare interface with coarse pixels."""

import json
import pathlib

import numpy as onp
import pytest

from invrs_solutions.born_series import crosscheck_metalens, metalens

COLUMNS = 200  # Pixels of 80 nm, about three points per wavelength in the substrate.


def _bare() -> onp.ndarray:
    density = onp.zeros((COLUMNS, 13))
    density[:, -1] = 1
    return density


def _on_axis_intensity(k0: float, in_plane: bool, air: float, substrate: float) -> float:
    """Return the exact intensity after `substrate` and then `air`, with loss neglected."""
    size, n = metalens.SPEC.grid_shape[0], 2.4
    kx = onp.fft.fftfreq(size, 1 / size) * 2 * onp.pi / metalens.SPEC.width / k0
    q_a, q_s = onp.sqrt(1 - kx**2 + 0j), onp.sqrt(n**2 - kx**2 + 0j)
    # Upward Ex, or Ey, for unit E / n and H at the source, then Fresnel transmission.
    if in_plane:
        upward = (1 + n / q_s) / 2
        amplitude = upward * 2 * q_s / n**2 / (q_a + q_s / n**2) * q_a
    else:
        upward = (1 + n / q_s) / 2 / n
        amplitude = upward * 2 * q_s / (q_a + q_s)
    phase = onp.exp(1j * k0 * (q_a * air + q_s * substrate + kx * metalens.SPEC.width / 2))
    return float(abs(onp.sum(metalens.source_orders() * amplitude * phase)) ** 2)


def test_layout_places_source_and_focus() -> None:
    layout = metalens.make_layout(_bare(), metalens.Settings(oversample=2))
    pixel = metalens.SPEC.width / COLUMNS
    solid_top = layout.solid[0].sum() * pixel  # One solid row belongs to the lens.
    assert layout.grid.shape == tuple(2 * n for n in layout.solid.shape)
    assert layout.source == pytest.approx(solid_top - pixel - metalens.SPEC.thickness_substrate)
    assert layout.focus == pytest.approx(solid_top + 12 * pixel + metalens.SPEC.focus_offset)


def test_edge_sampling_averages_each_component() -> None:
    settings = metalens.Settings(oversample=1)
    layout = metalens.make_layout(_bare(), settings)
    tensor = metalens.permittivity(layout, settings)[:, :, 5]
    solid, void = metalens.SPEC.permittivity_metalens, metalens.SPEC.permittivity_ambient
    edge = int(layout.solid[5].sum())
    onp.testing.assert_allclose(tensor[0, 0, edge], (solid + void) / 2)
    onp.testing.assert_allclose(tensor[1, 1, edge], 2 / (1 / solid + 1 / void))
    onp.testing.assert_allclose(tensor[:, :, edge - 2], solid * onp.eye(2))
    onp.testing.assert_allclose(tensor[:, :, edge + 2], void * onp.eye(2))


def test_grey_pixels_mix_the_refractive_index() -> None:
    density = _bare()
    density[:, 5] = 0.5
    settings = metalens.Settings(oversample=2, sampling=metalens.CENTRES)
    eps = metalens.permittivity(metalens.make_layout(density, settings), settings)
    void, solid = metalens.SPEC.permittivity_ambient, metalens.SPEC.permittivity_metalens
    grey = ((onp.sqrt(void) + onp.sqrt(solid)) / 2) ** 2
    onp.testing.assert_allclose(onp.unique(eps), [void, grey, solid], rtol=1e-6)
    with pytest.raises(ValueError, match="Grey pixels"):
        settings = metalens.Settings(sampling=metalens.EDGES)
        metalens.permittivity(metalens.make_layout(density, settings), settings)


def test_unknown_sampling_is_rejected() -> None:
    settings = metalens.Settings(sampling="other")
    with pytest.raises(ValueError, match="Unknown sampling"):
        metalens.permittivity(metalens.make_layout(_bare(), settings), settings)


@pytest.mark.parametrize("ey", [True, False])
def test_bare_interface_matches_fresnel(
    ey: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    design, output = tmp_path / "bare.csv", tmp_path / "out.json"
    onp.savetxt(design, _bare(), delimiter=",")
    arguments = [str(design), "--output", str(output), "--oversample", "1", "--wavelengths",
                 "0.65", "--tolerance", "1e-4", *(["--ey"] if ey else [])]
    monkeypatch.setattr("sys.argv", ["crosscheck_metalens", *arguments])
    crosscheck_metalens.main()
    (row,) = json.loads(output.read_text())
    assert row["residual"] <= 1e-4
    # The source sits 1 um below the lens, whose only solid row is 80 nm thick. The tolerance is
    # wide because the grid is this coarse; `test_interface_error_is_second_order` is strict.
    k0, pixel = 2 * onp.pi / 0.65, metalens.SPEC.width / COLUMNS
    exact = _on_axis_intensity(k0, not ey, metalens.SPEC.focus_offset + 12 * pixel, 1 + pixel)
    assert row["min"] == pytest.approx(exact / metalens.bare_intensity(k0, not ey), rel=0.15)
