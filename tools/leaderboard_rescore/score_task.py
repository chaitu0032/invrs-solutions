"""Runs the leaderboard's unmodified scripts/eval.py in one scratch copy.

The result is the row that eval.py appends to leaderboard.txt.

    python score_task.py <scratch copy> <output folder>
"""

import json
import os
import pathlib
import resource
import subprocess
import sys
import time

from prepare import parse_rows


def new_row(root: pathlib.Path, task: dict) -> dict[str, str]:
    """Return the row that eval.py added for this task's solution."""
    text = (root / f"challenges/{task['challenge']}/leaderboard.txt").read_text()
    rows = [row for row in parse_rows(text) if row["path"] == task["solution"]]
    if len(rows) != 1:
        raise RuntimeError(f"{task['task']}: expected one new row, found {len(rows)}")
    return rows[0]


def run(root: pathlib.Path, out: pathlib.Path) -> dict:
    """Score one design and return the task with its result."""
    task = json.loads((root / "task.json").read_text())
    start = time.monotonic()
    with (out / f"{task['task']}.log").open("w") as log:
        subprocess.run([sys.executable, "-W", "ignore", "scripts/eval.py"], cwd=root,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    scale = 1e9 if sys.platform == "darwin" else 1e6  # Bytes on macOS, kilobytes on Linux.
    return {**task, "result": new_row(root, task),
            "x64_from_start": os.environ.get("JAX_ENABLE_X64") == "1", "seconds": round(time.monotonic() - start, 1),
            "peak_memory_gb": round(peak / scale, 2)}


if __name__ == "__main__":
    folder, target = (pathlib.Path(p).resolve() for p in sys.argv[1:3])
    target.mkdir(parents=True, exist_ok=True)
    scored = run(folder, target)
    (target / f"{scored['task']}.json").write_text(json.dumps(scored, indent=1) + "\n")
    print(scored["task"], scored["result"]["eval_metric"], f"{scored['seconds']} s",
          f"{scored['peak_memory_gb']} GB", flush=True)
