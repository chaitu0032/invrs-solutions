"""Builds one scratch copy of the leaderboard per design, in which only that design is new.

`scripts/eval.py` scores every solution without a row in `leaderboard.txt`. Each scratch
copy therefore holds the unchanged script, one solution, and the challenge's
`leaderboard.txt` without the row of that solution.

    python prepare.py --designs <our repository> --leaderboard <clone> --out <folder>
"""

import argparse
import hashlib
import io
import json
import pathlib
import subprocess

import numpy as np

SEPARATOR = ", "


def git_file(repository: pathlib.Path, commit: str, path: str) -> bytes:
    """Return a file as committed."""
    command = ["git", "-C", str(repository), "show", f"{commit}:{path}"]
    return subprocess.run(command, check=True, capture_output=True).stdout


def parse_rows(text: str) -> list[dict[str, str]]:
    """Return the entries of a leaderboard.txt file."""
    lines = (line for line in text.splitlines() if line.strip())
    return [dict(item.split("=", 1) for item in line.split(SEPARATOR)) for line in lines]


def without_row(text: str, path: str) -> str:
    """Return the leaderboard text without the entry of `path`."""
    kept = (line for line in text.splitlines(keepends=True)
            if not line.startswith(f"path={path}{SEPARATOR}"))
    return "".join(kept)


def npz_to_csv(content: bytes) -> bytes:
    """Convert a binary density saved by our workers to the leaderboard's csv format.

    The leaderboard loads a csv file as one density array, with rows along the first axis.
    """
    with np.load(io.BytesIO(content)) as data:
        if len(data.files) != 1:
            raise ValueError(f"expected one array, got {data.files}")
        array = np.asarray(data[data.files[0]], float)
    if array.ndim != 2 or not np.isin(array, (0.0, 1.0)).all():
        raise ValueError("expected a two-dimensional array of zeros and ones")
    buffer = io.BytesIO()
    np.savetxt(buffer, array, fmt="%d", delimiter=",")
    return buffer.getvalue()


def solution(entry: dict, content: bytes) -> tuple[str, bytes, str]:
    """Return file name, content and conversion note of a solution."""
    path = pathlib.PurePosixPath(entry["path"])
    if entry["role"] == "published":
        return path.name, content, "none"
    stem = f"251225_ours_{entry['task']}"
    if path.suffix == ".npz":
        return f"{stem}.csv", npz_to_csv(content), "npz array written as csv of 0 and 1"
    return f"{stem}{path.suffix}", content, "none"


def prepare(entry: dict, designs: pathlib.Path, board: pathlib.Path, commit: str,
            out: pathlib.Path) -> dict:
    """Create the scratch copy of one design and return its description."""
    repository = designs if entry["role"] == "ours" else board
    name, content, note = solution(entry, git_file(repository, entry["commit"], entry["path"]))
    folder = f"challenges/{entry['challenge']}"
    path = f"{folder}/solutions/{name}"
    text = git_file(board, commit, f"{folder}/leaderboard.txt").decode()
    source = entry["commit"] if entry["role"] == "published" else commit
    listed = parse_rows(git_file(board, source, f"{folder}/leaderboard.txt").decode())
    row = next((row for row in listed if row["path"] == path), None)
    if entry["role"] == "published" and row is None:
        raise ValueError(f"{path} has no leaderboard entry at {source}")
    root = out / entry["task"]
    (root / folder / "solutions").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "scripts/eval.py").write_bytes(git_file(board, commit, "scripts/eval.py"))
    (root / path).write_bytes(content)
    (root / folder / "leaderboard.txt").write_text(without_row(text, path))
    return {**entry, "solution": path, "conversion": note, "leaderboard_row": row,
            "sha256": hashlib.sha256(content).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs", type=pathlib.Path, required=True)
    parser.add_argument("--leaderboard", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--tasks", nargs="*", help="default: all")
    args = parser.parse_args()
    claims = json.loads(pathlib.Path(__file__).with_name("claims.json").read_text())
    entries = [e for e in claims["entries"] if not args.tasks or e["task"] in args.tasks]
    for entry in entries:
        done = prepare(entry, args.designs, args.leaderboard, claims["leaderboard_commit"], args.out)
        (args.out / entry["task"] / "task.json").write_text(json.dumps(done, indent=1) + "\n")
        print(entry["task"], done["solution"], done["conversion"])


if __name__ == "__main__":
    main()
