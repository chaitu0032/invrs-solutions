"""Tests of the log reader."""

import collect


def test_values_are_read_and_an_unfinished_run_gives_none():
    assert collect.read_log("metalens_x_100", "on time step 5\n") == {}
    assert collect.read_log("metalens_x_100", "FOM =  23.5\nminimum_length =  0.1\n") == {
        "fom": 23.5, "minimum_length_um": 0.1}


def test_table_rows_keep_negative_values_and_skip_the_header():
    text = "# Design file.csv, dB\na_w65.csv, (60, 60), -41.95, -0.04\n"
    assert collect.read_table(text) == {"a_w65": ["60", "60", "-41.95", "-0.04"]}


def test_collect_separates_finished_from_unfinished(tmp_path):
    (tmp_path / "metalens_a.log").write_text("FOM =  2.0\n")
    (tmp_path / "metalens_b.log").write_text("")
    (tmp_path / "machine.txt").write_text("x.csv 1\n")
    result = collect.collect([tmp_path])
    assert result["runs"] == {"metalens_a": {"fom": 2.0}}
    assert result["unfinished"] == ["metalens_b"] and not result["tables"]
