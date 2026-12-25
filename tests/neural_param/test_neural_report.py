"""Tests of the statistics and the report, on made-up runs."""

import dataclasses
import json

import numpy as np
import pytest

from invrs_solutions.neural_param import report, statistics, sweep
from invrs_solutions.neural_param.parametrisations import METHODS

PROBLEM = "metagrating"


def test_rank_test_matches_known_exact_values():
    assert statistics.rank_test([1, 2, 3, 4], [5, 6, 7, 8]) == pytest.approx(2 / 70)
    assert statistics.rank_test([1, 4], [2, 3]) == pytest.approx(1.0)
    assert statistics.rank_test([1, 1], [1, 1]) == pytest.approx(1.0)
    # All 16 below all 16 others: two of the C(32, 16) choices are as extreme.
    assert statistics.rank_test(range(16), range(16, 32)) == pytest.approx(2 / 601080390)


def test_steps_to_reach_and_summary():
    assert statistics.steps_to_reach([3, 2, 1, 2], 2) == 2
    assert statistics.steps_to_reach([3, 2], 1) is None
    assert statistics.summarise([1, 2, 6])["mean"] == 3
    assert statistics.summarise([4.0])["std"] == 0


def write_runs(folder, num_seeds):
    """Write runs in which later methods are better, and return their folders."""
    runs, scores = folder / "runs", folder / "scores"
    scores.mkdir(parents=True)
    (runs / PROBLEM).mkdir(parents=True)
    (runs / PROBLEM / sweep.RATES_FILE).write_text(json.dumps(dict.fromkeys(METHODS, 0.01)))
    for rank, method in enumerate(METHODS):
        for seed in range(num_seeds + 1):
            kind = sweep.COMPARE if seed < num_seeds else sweep.TUNE
            task = sweep.Task(PROBLEM, kind, method, seed, 0.01, 4)
            path = task.path(runs)
            path.parent.mkdir(parents=True, exist_ok=True)
            design = np.zeros((20, 10), bool)
            design[:8] = True
            np.savez(path.with_suffix(".npz"), legal=design)
            history = [
                {"stage": "grey" if i < 3 else "legal", "log_loss": -i * (rank + 1.0)}
                for i in range(4)
            ]
            record = {"task": dataclasses.asdict(task), "history": history}
            record |= {"num_variables": 5, "seconds": 1.0}
            path.with_suffix(".json").write_text(json.dumps(record))
            found = {"minimum_width": 8, "minimum_spacing": 12, "required_length": 5}
            found |= {"solid_islands": 1, "void_regions": 1, "legal": True}
            score = {**found, "official": 0.5 + 0.1 * rank + 0.001 * seed}
            score |= {"cross_check_600_terms": 0.4 - 0.1 * rank + 0.001 * seed}
            score |= {"official_power_balance": 1.01, "cross_check_600_terms_power_balance": 1.0}
            text = json.dumps({"legal": score, "thresholded": score})
            (scores / f"{PROBLEM}-{path.name}.json").write_text(text)
    return runs, scores


def test_report_compares_methods_and_writes_all_files(tmp_path, monkeypatch, capsys):
    runs, scores = write_runs(tmp_path, 4)
    out = tmp_path / "out"
    out.mkdir()
    (out / "README.md").write_text(f"before\n{report.START}\nold\n{report.END}\nafter\n")
    monkeypatch.setattr(
        "sys.argv",
        ["report", "--runs", str(runs), "--scores", str(scores), "--out", str(out)],
    )
    report.main()
    problem = json.loads((out / "summary.json").read_text())["problems"][PROBLEM]
    assert problem["p_value_against_pixel"]["mlp"] == pytest.approx(2 / 70)
    assert problem["best_neural"] == pytest.approx(0.703)
    assert not problem["neural_beats_our_record"]
    check = problem["methods"]["cnn"]["cross_check"]
    assert check["best_official_design"] == pytest.approx(0.203)
    assert check["largest_power_error_default"] == pytest.approx(0.01)
    steps = [problem["methods"][m]["median_steps_to_target"] for m in METHODS]
    assert steps == [3, 2, 2]
    text = (out / "README.md").read_text()
    assert "\nold\n" not in text and text.startswith("before") and text.endswith("after\n")
    assert "| pixel |" in capsys.readouterr().out and "Cross-checks, not official" in text
    best = np.load(out / "best_designs.npz")
    assert set(best) == {f"{PROBLEM}.{m}" for m in METHODS} and best[f"{PROBLEM}.cnn"][:8].all()
    assert report.format_p(1e-6) == "<0.001" and report.format_p(None) == "-"
    for name in ("scores.png", "convergence.png", "designs.png"):
        assert (out / name).stat().st_size > 1000


def test_missing_scores_and_unequal_budgets_are_errors(tmp_path):
    runs, scores = write_runs(tmp_path, 2)
    group = report.load_runs(runs, scores, PROBLEM)
    with pytest.raises(ValueError, match="different numbers"):
        report.summarise_problem(group[:-1], {"our_record": 1.0})
    (scores / f"{PROBLEM}-pixel-s0-lr0p01.json").unlink()
    with pytest.raises(FileNotFoundError, match="official score"):
        report.load_runs(runs, scores, PROBLEM)


def test_convergence_target_ignores_a_method_that_fails():
    def runs(method, losses):
        return [
            {"task": {"method": method}, "history": [{"stage": "grey", "log_loss": loss}]}
            for loss in losses
        ]

    pixel = runs("pixel", [-1.0, -2.0, -3.0])
    target = report.convergence_target(pixel + runs("mlp", [6.0] * 3) + runs("cnn", [-9.0] * 3))
    assert target == pytest.approx(-2.0 + np.log(1.1))
