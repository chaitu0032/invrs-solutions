"""Scores a scratch copy's design with the gym's default settings, as a control.

Same function as scripts/eval.py, without the leaderboard's finer simulation settings. It
shows whether a difference from a recorded score comes from the settings alone.

    python score_default.py <scratch copy> <output folder>
"""

import json
import os
import pathlib
import sys

import jax
from invrs_leaderboard import utils

if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    root, out = (pathlib.Path(p).resolve() for p in sys.argv[1:3])
    task = json.loads((root / "task.json").read_text())
    os.chdir(root)  # The leaderboard's functions use relative paths.
    utils.OVERRIDE_SIM_PARAMS_BY_CHALLENGE = {}
    results = utils.evaluate_solutions_to_challenge(
        task["challenge"], [task["solution"]], update_leaderboard=False, print_results=True)
    folder = out / "gym_default"
    folder.mkdir(exist_ok=True)
    (folder / f"{task['task']}.json").write_text(
        json.dumps({"task": task["task"], **results[task["solution"]]}, indent=1) + "\n")
