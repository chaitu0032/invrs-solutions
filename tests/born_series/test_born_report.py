"""Tests of the tables built from the saved results."""

import json
import pathlib

import pytest

from invrs_solutions.born_series import report

def test_benchmark_table_joins_and_sorts_the_solvers(tmp_path: pathlib.Path) -> None:
    (tmp_path / "data").mkdir()
    ours = {"case": "cylinder", "ppw": 5, "method": "born", "iterations": [507, 109],
            "relative_error": 0.02, "seconds": 0.06}
    other = {"solver": "WaveSim", "device": "GPU", "iterations": 142, "case": "cylinder", "ppw": 5,
             "relative_error": 0.0157, "seconds": 0.0547}
    first = {**other, "case": "scalar-1d", "ppw": 40}
    (tmp_path / "data" / "benchmark.json").write_text(json.dumps([ours]))
    (tmp_path / "data" / "outside_solvers.json").write_text(json.dumps([other, first]))
    table = report.benchmark_table(tmp_path)
    assert [row["solver"] for row in table] == ["WaveSim", "WaveSim", "ours, plain series"]
    assert table[0] == first and table[1] == other


def test_metalens_table_rejects_a_stalled_solve(tmp_path: pathlib.Path) -> None:
    (tmp_path / "data").mkdir()
    row = {"oversample": 1, "sampling": "edges", "residual": 1e-3}
    (tmp_path / "data" / "metalens_ours.json").write_text(json.dumps([row]))
    for name in ("metalens_published", "metalens_border", "metalens_published_border"):
        (tmp_path / "data" / f"{name}.json").write_text("[]")
    with pytest.raises(ValueError, match="did not converge"):
        report.metalens_table(tmp_path)


@pytest.mark.parametrize(("iterations", "stalled"), [([9, 2, 2], True), ([2, 9, 2], False)])
def test_thick_absorber_rejects_only_a_stalled_score(iterations: list[int], stalled: bool) -> None:
    row = {**report.THICK, "design": "lens", "oversample": 2, "residual": 1e-3, "min": 1.0,
           "enhancement": [1.0, 2.0, 3.0], "iterations": iterations, "seconds": [1.0, 1.0, 1.0]}
    if stalled:
        with pytest.raises(ValueError, match="stalled solve"):
            report._thick_absorber([row])
    else:
        assert report._thick_absorber([row])["stalled_wavelength_index"] == 1
