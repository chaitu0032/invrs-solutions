"""Tests of the parts that decide what is scored and how results are read."""

import io
import json
import subprocess

import numpy as np
import pytest

import prepare
import score_task

ROW = "path=challenges/c/solutions/{}, eval_metric={}, minimum_width=8.0\n"


def _npz(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def test_only_the_named_row_is_removed():
    text = ROW.format("a.csv", 1) + ROW.format("a.csv2", 2) + ROW.format("b.csv", 3)
    left = prepare.parse_rows(prepare.without_row(text, "challenges/c/solutions/a.csv"))
    assert [row["eval_metric"] for row in left] == ["2", "3"]


def test_npz_becomes_the_same_array_in_csv():
    array = np.random.default_rng(0).integers(0, 2, (6, 4))
    text = prepare.npz_to_csv(_npz(leaf_0=array.astype(np.float32)))
    np.testing.assert_array_equal(np.genfromtxt(io.BytesIO(text), delimiter=","), array)


@pytest.mark.parametrize("arrays", [
    {"a": np.full((2, 2), 0.5)}, {"a": np.ones(3)}, {"a": np.ones((2, 2)), "b": np.ones((2, 2))}])
def test_npz_that_is_not_one_binary_layer_is_refused(arrays):
    with pytest.raises(ValueError):
        prepare.npz_to_csv(_npz(**arrays))


def test_result_is_the_row_that_the_script_adds(tmp_path):
    root = tmp_path / "work"
    (root / "scripts").mkdir(parents=True)
    (root / "challenges/c").mkdir(parents=True)
    board = root / "challenges/c/leaderboard.txt"
    board.write_text(ROW.format("old.csv", 1))
    added = ROW.format("new.csv", 0.25)
    (root / "scripts/eval.py").write_text(
        f"open('challenges/c/leaderboard.txt', 'a').write({added!r})")
    task = {"task": "t", "challenge": "c", "solution": "challenges/c/solutions/new.csv"}
    (root / "task.json").write_text(json.dumps(task))
    assert score_task.run(root, tmp_path)["result"]["eval_metric"] == "0.25"


def test_a_missing_row_is_an_error(tmp_path):
    (tmp_path / "challenges/c").mkdir(parents=True)
    (tmp_path / "challenges/c/leaderboard.txt").write_text(ROW.format("old.csv", 1))
    with pytest.raises(RuntimeError):
        score_task.new_row(tmp_path, {"task": "t", "challenge": "c", "solution": "x"})


def _commit(folder, files: dict[str, bytes]) -> str:
    """Commit files to a new repository and return the commit."""
    def git(*args):
        command = ["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com"]
        return subprocess.run([*command, *args], check=True, capture_output=True, text=True).stdout
    folder.mkdir()
    git("init", "-q")
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    git("add", ".")
    git("commit", "-q", "-m", "test")
    return git("rev-parse", "HEAD").strip()


def test_each_task_has_exactly_one_unscored_solution(tmp_path, monkeypatch):
    published = "challenges/c/solutions/a.csv"
    rows = ROW.format("a.csv", 1) + ROW.format("b.csv", 2)
    board = _commit(tmp_path / "board", {
        "scripts/eval.py": b"original", published: b"0,1\n", "challenges/c/leaderboard.txt": rows.encode()})
    ours = _commit(tmp_path / "ours", {"x.npz": _npz(leaf_0=np.eye(2))})
    claims = {"leaderboard_commit": board, "entries": [
        {"task": "ours", "challenge": "c", "role": "ours", "commit": ours, "path": "x.npz"},
        {"task": "pub", "challenge": "c", "role": "published", "commit": board, "path": published}]}
    (tmp_path / "claims.json").write_text(json.dumps(claims))
    monkeypatch.setattr(prepare, "__file__", str(tmp_path / "prepare.py"))
    monkeypatch.setattr("sys.argv", ["prepare.py", "--designs", str(tmp_path / "ours"),
                                     "--leaderboard", str(tmp_path / "board"),
                                     "--out", str(tmp_path / "work")])
    prepare.main()
    for name, listed in (("ours", ["1", "2"]), ("pub", ["2"])):
        root = tmp_path / "work" / name
        task = json.loads((root / "task.json").read_text())
        text = (root / "challenges/c/leaderboard.txt").read_text()
        assert [row["eval_metric"] for row in prepare.parse_rows(text)] == listed
        assert (root / task["solution"]).read_bytes() == (b"1,0\n0,1\n" if name == "ours" else b"0,1\n")
        assert (root / "scripts/eval.py").read_bytes() == b"original"
    assert task["leaderboard_row"]["eval_metric"] == "1"


def test_a_published_design_without_a_row_is_refused(tmp_path):
    path = "challenges/c/solutions/z.csv"
    board = _commit(tmp_path / "board", {path: b"0\n", "challenges/c/leaderboard.txt": b""})
    entry = {"task": "z", "challenge": "c", "role": "published", "commit": board, "path": path}
    with pytest.raises(ValueError, match="no leaderboard entry"):
        prepare.prepare(entry, tmp_path, tmp_path / "board", board, tmp_path / "work")
