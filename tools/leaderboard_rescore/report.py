"""Turns the scored tasks into summary.json and the tables of the README.

    python report.py <folder with task results>... --out ../../results/leaderboard_rescore
"""

import argparse
import json
import pathlib

TOLERANCE = 1e-4  # Relative difference above which a recorded score is flagged.
# The design that stands for a challenge; the others are listed in a second table.
SECONDARY: tuple[str, ...] = ()


def load(folders: list[pathlib.Path]) -> list[dict]:
    """Return all scored tasks with their limit checks.

    A task that a later folder scores again keeps its first result; the other scores are
    listed under `repeated_scores`.
    """
    files = [p for f in folders for p in sorted(f.glob("*.json")) if ".check" not in p.name]
    first = {path.name: path for path in reversed(files)}
    tasks = []
    for name, path in sorted(first.items()):
        check = path.with_suffix(".check.json")
        if not check.exists():
            raise FileNotFoundError(f"{path.name} has no limit check")
        repeats = [float(json.loads(p.read_text())["result"]["eval_metric"])
                   for p in files if p.name == name and p != path]
        tasks.append({**json.loads(path.read_text()), "repeated_scores": repeats,
                      "check": json.loads(check.read_text())})
    return with_limits(tasks)


def with_limits(tasks: list[dict]) -> list[dict]:
    """Give every task its challenge's limits, which belong to the challenge, not the design."""
    known = {t["challenge"]: t["check"]["limits"] for t in tasks if t["check"].get("limits")}
    return [{**t, "check": {**t["check"], "limits": known[t["challenge"]]}} for t in tasks]


def with_default_scores(tasks: list[dict], folder: pathlib.Path | None) -> list[dict]:
    """Add the control scores, made by the same tool at the gym's default settings."""
    files = folder.glob("*.json") if folder else ()
    scores = {p.stem: json.loads(p.read_text())["eval_metric"] for p in files}
    return [{**t, "gym_default_score": scores.get(t["task"])} for t in tasks]


def relative(new: float, old: float) -> float:
    """Return the difference relative to the old value."""
    return (new - old) / abs(old)


def best(tasks: list[dict], legal_only: bool) -> dict | None:
    """Return the highest published score, by the leaderboard's own file."""
    rows = [t for t in tasks if not legal_only or meets_limit(t)]
    top = max(rows, key=lambda t: float(t["leaderboard_row"]["eval_metric"]), default=None)
    return top and {
        "task": top["task"], "file": pathlib.PurePosixPath(top["solution"]).name,
        "archived": top["archived"], "listed": float(top["leaderboard_row"]["eval_metric"]),
        "rescored": float(top["result"]["eval_metric"]), "length_px": length(top)}


def length(task: dict) -> list[int]:
    """Return the measured minimum width and spacing in pixels."""
    return [int(float(task["result"][k])) for k in ("minimum_width", "minimum_spacing")]


def meets_limit(task: dict) -> bool:
    """Tell whether the measured features meet the challenge's declared minimum."""
    limits = task["check"]["limits"]
    return all(have >= limits[k] for have, k in
               zip(length(task), ("minimum_width", "minimum_spacing"), strict=True))


def verdict(row: dict) -> str:
    """Judge a design by the leaderboard tool's score, never by the recorded one."""
    rivals = [v for b in (row["best_current"], row["best_ever"]) if b
              for v in (b["listed"], b["rescored"])]
    if row["mismatch"] and row["same_settings"]:
        return "mismatch to investigate"
    if not row["meets_limit"] or row["problems"] or row["tool_score"] <= max(rivals):
        return "not a record"
    if row["claim_status"] != "claimed":  # We have doubts that this tool cannot settle.
        return "above the best, but not claimed"
    return "confirmed record"


def judge(task: dict, tasks: list[dict]) -> dict:
    """Return the table row of one of our designs."""
    rivals = [t for t in tasks if t["role"] == "published" and t["challenge"] == task["challenge"]]
    tool, recorded = float(task["result"]["eval_metric"]), task["recorded_score"]
    current = [t for t in rivals if not t["archived"]]
    row = {
        "challenge": task["challenge"], "task": task["task"], "design": task["path"],
        "commit": task["commit"], "branch": task["branch"], "sha256": task["sha256"],
        "conversion": task["conversion"], "claim_status": task["claim_status"],
        "x64_from_start": task.get("x64_from_start", False),
        "repeated_scores": task.get("repeated_scores", []),
        "gym_default_score": task.get("gym_default_score"),
        "recorded_score": recorded, "recorded_with": task["recorded_with"], "tool_score": tool,
        "difference": tool - recorded, "relative_difference": relative(tool, recorded),
        "mismatch": abs(relative(tool, recorded)) > TOLERANCE,
        # Scores at the leaderboard's settings; ceviche and the extractor have no override.
        "same_settings": task["recorded_with"] == "gym default"
        or task["recorded_with"].startswith("leaderboard"),
        "length_px": length(task), "limit_px": list(task["check"]["limits"].values()),
        "meets_limit": meets_limit(task), "problems": task["check"]["problems"],
        "best_current": best(current, False), "best_ever": best(rivals, False),
        "best_legal": best(rivals, True)}
    return {**row, "verdict": verdict(row)}


def _best_text(entry: dict | None) -> str:
    if entry is None:
        return "none listed"
    note = ", archived" if entry["archived"] else ""
    return f"{entry['listed']:.5f} ({'/'.join(map(str, entry['length_px']))} px{note})"


def table(rows: list[dict]) -> str:
    """Return the main table in Markdown."""
    lines = [("| Challenge | Recorded score | Leaderboard tool | Difference (relative) "
             "| Width/spacing, limit (px) | Leaderboard best now | Best ever listed | Verdict |"),
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        flag = " **!**" if r["mismatch"] else ""
        lines.append(
            f"| `{r['challenge']}` | {r['recorded_score']:.5f} | {r['tool_score']:.5f} "
            f"| {r['difference']:+.1e} ({r['relative_difference']:+.1e}){flag} "
            f"| {'/'.join(map(str, r['length_px']))}, {'/'.join(map(str, r['limit_px']))} "
            f"| {_best_text(r['best_current'])} | {_best_text(r['best_ever'])} | {r['verdict']} |")
    return "\n".join(lines)


def control_table(tasks: list[dict]) -> str:
    """Return the published designs, listed score against ours of the same file."""
    lines = [("| Challenge | Published design | Listed | Rescored | Relative difference "
             "| Width/spacing (px) | Outside today's limits |"), "|---|---|---|---|---|---|---|"]
    for t in tasks:
        listed, new = float(t["leaderboard_row"]["eval_metric"]), float(t["result"]["eval_metric"])
        change = relative(new, listed)
        notes = [*(p.removeprefix(": ") for p in t["check"]["problems"]), *([] if meets_limit(t) else ["feature size"])]
        lines.append(
            f"| `{t['challenge']}` | `{pathlib.PurePosixPath(t['solution']).stem[:44]}`"
            f"{' (archived)' if t['archived'] else ''} | {listed:.5f} | {new:.5f} "
            f"| {change:+.1e}{' **!**' if abs(change) > TOLERANCE else ''} "
            f"| {'/'.join(map(str, length(t)))} | {'; '.join(notes) or '-'} |")
    return "\n".join(lines)


def settings_table(tasks: list[dict]) -> str:
    """Return the designs that were also scored at the gym's default settings."""
    lines = ["| Challenge | Design | Recorded or listed | Tool, gym default | Tool, leaderboard |",
             "|---|---|---|---|---|"]
    for t in tasks:
        if t["gym_default_score"] is None:
            continue
        old = t["recorded_score"] if t["role"] == "ours" else t["leaderboard_row"]["eval_metric"]
        name = pathlib.PurePosixPath(t["solution"]).stem[:44]
        lines.append(f"| `{t['challenge']}` | `{name}` | {float(old):.6f} "
                     f"| {t['gym_default_score']:.6f} | {float(t['result']['eval_metric']):.6f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=pathlib.Path, nargs="+")
    parser.add_argument("--default", type=pathlib.Path, help="scores at the gym's default settings")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    tasks = with_default_scores(load(args.folders), args.default)
    rows = sorted((judge(t, tasks) for t in tasks if t["role"] == "ours"),
                  key=lambda r: r["challenge"])
    main_rows = [r for r in rows if r["task"] not in SECONDARY]
    published = sorted((t for t in tasks if t["role"] == "published"), key=lambda t: t["challenge"])
    parts = {"main": table(main_rows), "secondary": table([r for r in rows if r not in main_rows]),
             "published": control_table(published), "settings": settings_table(tasks)}
    claims = json.loads(pathlib.Path(__file__).with_name("claims.json").read_text())
    missing = sorted({e["task"] for e in claims["entries"]} - {t["task"] for t in tasks})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps({
        "leaderboard_commit": claims["leaderboard_commit"], "flag_above": TOLERANCE,
        "not_scored": missing, "designs": rows, "published": published}, indent=1) + "\n")
    (args.out / "tables.md").write_text("\n\n".join(parts.values()) + "\n")
    print("\n\n".join(parts.values()))
    if missing:
        print("NOT SCORED:", ", ".join(missing))


if __name__ == "__main__":
    main()
