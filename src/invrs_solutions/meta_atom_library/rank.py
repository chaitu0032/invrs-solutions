"""Rank evaluated designs, putting those that meet the challenge's length scale first."""

import argparse
import json
import pathlib
from typing import Any


def load(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    """Return evaluation records with their paths, best first."""
    records = [{**json.loads(p.read_text()), "path": str(p)} for p in paths]
    return sorted(
        records,
        key=lambda r: (r["meets_length_scale"], r["eval_metric"]),
        reverse=True,
    )


def main() -> None:
    """Print a table of the evaluations found below a directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--pattern", default="*metrics.json")
    args = parser.parse_args()
    for r in load(sorted(args.directory.rglob(args.pattern))):
        status = "compliant" if r["meets_length_scale"] else "too small"
        print(
            f"RESULT {r['eval_metric']:.4f} {status} "
            f"{r['minimum_width_px']}/{r['minimum_spacing_px']} px "
            f"mean {r['metagrating_average_relative_efficiency']:.4f} {r['path']}"
        )


if __name__ == "__main__":
    main()
