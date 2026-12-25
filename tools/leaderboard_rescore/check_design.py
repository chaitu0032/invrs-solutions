"""Checks what eval.py does not: does a solution respect the current gym's limits?

The leaderboard scores any file it can load. This compares the loaded solution with the
challenge's own starting parameters: shape, value ranges, symmetry, fixed pixels, and the
declared minimum width and spacing.

    python check_design.py <scratch copy>
"""

import json
import pathlib
import sys

import jax
import numpy as np
from invrs_gym import challenges
from invrs_leaderboard import utils
from totypes import types

TOLERANCE = 1e-6


def leaves(params) -> list[tuple[str, object]]:
    """Return named densities and bounded values."""
    kinds = (types.Density2DArray, types.BoundedArray)
    flat, _ = jax.tree_util.tree_flatten_with_path(params, is_leaf=lambda x: isinstance(x, kinds))
    return [(jax.tree_util.keystr(path), leaf) for path, leaf in flat if isinstance(leaf, kinds)]


def density_problems(name: str, ours, reference) -> list[str]:
    """Return the ways in which a density departs from the challenge."""
    array = np.asarray(ours.array)
    problems = []
    if not np.isin(array, (reference.lower_bound, reference.upper_bound)).all():
        problems.append(f"{name}: not binary")
    solid = array > (reference.lower_bound + reference.upper_bound) / 2
    for field, wanted in (("fixed_solid", True), ("fixed_void", False)):
        fixed = getattr(reference, field)
        if fixed is not None:
            mask = np.broadcast_to(np.asarray(fixed), solid.shape)
            wrong = int((solid[mask] != wanted).sum())
            problems += [f"{name}: {wrong} {field} pixels differ"] if wrong else []
    symmetric = np.asarray(types.symmetrize_density(
        types.Density2DArray(array=solid.astype(float), symmetries=reference.symmetries)).array)
    wrong = int((np.abs(symmetric - solid) > TOLERANCE).sum())
    return problems + ([f"{name}: {wrong} pixels break the symmetry"] if wrong else [])


def value_problems(name: str, ours, reference) -> list[str]:
    """Return the ways in which a bounded value leaves the challenge's range."""
    array = np.asarray(ours.array, float)
    low, high = np.asarray(reference.lower_bound), np.asarray(reference.upper_bound)
    if (array < low - TOLERANCE).any() or (array > high + TOLERANCE).any():
        return [f"{name}: {array.tolist()} is outside {low.tolist()} to {high.tolist()}"]
    return []


def check(challenge_name: str, path: str) -> dict:
    """Return the challenge's limits and the solution's departures from them."""
    example = challenges.BY_NAME[challenge_name]().component.init(jax.random.PRNGKey(0))
    ours = dict(leaves(utils.load_solution(path, example_solution=example)))
    problems, limits = [], {}
    for name, reference in leaves(example):
        is_density = isinstance(reference, types.Density2DArray)
        if is_density:
            limits = {"minimum_width": reference.minimum_width,
                      "minimum_spacing": reference.minimum_spacing}
        if name not in ours or np.shape(ours[name].array) != np.shape(reference.array):
            problems.append(f"{name}: missing or of another shape")
            continue
        problems += (density_problems if is_density else value_problems)(name, ours[name], reference)
    return {"limits": limits, "problems": problems}


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    root = pathlib.Path(sys.argv[1]).resolve()
    task = json.loads((root / "task.json").read_text())
    result = check(task["challenge"], str(root / task["solution"]))
    (root / "check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(task["task"], result)
