"""Tests of the verdicts."""

import json

import pytest

import report


def _task(role, score, width=8, **extra):
    base = {"task": role, "challenge": "c", "role": role, "path": "p", "commit": "x", "branch": "b",
            "sha256": "0", "conversion": "none", "claim_status": "claimed", "solution": "a/b.csv",
            "recorded_score": 0.9, "recorded_with": "gym default", "archived": False,
            "leaderboard_row": {"eval_metric": str(score)},
            "check": {"limits": {"minimum_width": 8, "minimum_spacing": 8}, "problems": []},
            "result": {"eval_metric": str(score), "minimum_width": f"{width}.0",
                       "minimum_spacing": "9.0"}}
    return {**base, **extra}


@pytest.mark.parametrize(("ours", "rival", "expected"), [
    (_task("ours", 0.9), _task("published", 0.8), "confirmed record"),
    (_task("ours", 0.9), _task("published", 0.95), "not a record"),
    (_task("ours", 0.9), _task("published", 0.95, archived=True), "not a record"),
    (_task("ours", 0.9, width=7), _task("published", 0.8), "not a record"),
    (_task("ours", 0.9, check={"limits": {"minimum_width": 8, "minimum_spacing": 8},
                               "problems": ["thickness"]}),
     _task("published", 0.8), "not a record"),
    (_task("ours", 0.91), _task("published", 0.8), "mismatch to investigate"),
    (_task("ours", 0.91, recorded_with="gym default (300 terms)"),
     _task("published", 0.8), "confirmed record"),
    (_task("ours", 0.9, claim_status="candidate, no record claimed"),
     _task("published", 0.8), "above the best, but not claimed"),
])
def test_verdict(ours, rival, expected):
    assert report.judge(ours, [ours, rival])["verdict"] == expected


def test_negative_scores_keep_the_sign_of_the_change():
    assert report.relative(-0.5, -1.0) == 0.5


def test_flag_needs_more_than_the_tolerance():
    rival = _task("published", 0.8)
    assert not report.judge(_task("ours", 0.9 * (1 + 0.9e-4)), [rival])["mismatch"]
    assert report.judge(_task("ours", 0.9 * (1 + 1.1e-4)), [rival])["mismatch"]


def test_an_empty_leaderboard_is_compared_with_archived_entries():
    row = report.judge(_task("ours", 0.9), [_task("published", 0.1, archived=True)])
    assert row["best_current"] is None and row["best_ever"]["listed"] == 0.1
    assert "none listed" in report.table([row]) and "archived" in report.table([row])


def test_control_table_flags_a_score_that_does_not_reproduce():
    moved = _task("published", 0.8, leaderboard_row={"eval_metric": "0.7"})
    assert "**!**" in report.control_table([moved])
    assert "**!**" not in report.control_table([_task("published", 0.8)])


def test_a_repeated_task_keeps_its_first_score(tmp_path):
    for folder, score in (("b", 0.9), ("a", 0.8)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "t.json").write_text(json.dumps(_task("ours", score)))
        (tmp_path / folder / "t.check.json").write_text(json.dumps(_task("ours", score)["check"]))
    (task,) = report.load([tmp_path / "b", tmp_path / "a"])
    assert task["result"]["eval_metric"] == "0.9" and task["repeated_scores"] == [0.8]


def test_a_score_without_a_limit_check_is_an_error(tmp_path):
    (tmp_path / "t.json").write_text(json.dumps(_task("ours", 0.9)))
    with pytest.raises(FileNotFoundError):
        report.load([tmp_path])


def test_limits_come_from_the_challenge_if_a_design_has_none():
    bare = _task("published", 0.8, check={"limits": {}, "problems": ["another shape"]})
    fixed = report.with_limits([bare, _task("ours", 0.9)])[0]
    assert fixed["check"]["limits"]["minimum_width"] == 8
    assert fixed["check"]["problems"] == ["another shape"]


def test_control_scores_are_joined_by_task(tmp_path):
    (tmp_path / "ours.json").write_text(json.dumps({"eval_metric": 0.95}))
    tasks = report.with_default_scores([_task("ours", 0.9), _task("published", 0.8)], tmp_path)
    assert [t["gym_default_score"] for t in tasks] == [0.95, None]
    assert "0.950000" in report.settings_table(tasks)
