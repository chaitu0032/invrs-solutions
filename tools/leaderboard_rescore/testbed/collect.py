"""Collects the figures of merit that the testbed's scripts printed into one JSON file.

    python3 collect.py <result folder>... --out <file>
"""

import argparse
import json
import pathlib
import re

NUMBER = r"(-?\d[\d.]*(?:e-?\d+)?)"
PATTERNS = {
    "converter": {
        "meep_reflection_db": rf"worst-case reflectance \(dB\):, {NUMBER}",
        "meep_transmission_db": rf"worst-case transmittance \(dB\):, {NUMBER}",
    },
    "metalens": {"fom": rf"FOM = +{NUMBER}", "minimum_length_um": rf"minimum_length = +{NUMBER}"},
}


def read_log(name: str, text: str) -> dict[str, float]:
    """Return the values in one log; an empty result means that the run did not finish."""
    patterns = PATTERNS.get(name.split("_")[0], {})
    found = {key: re.findall(pattern, text) for key, pattern in patterns.items()}
    return {key: float(values[-1]) for key, values in found.items() if values}


def read_table(text: str) -> dict[str, list[str]]:
    """Return the rows of run.py or the length-scale scripts by design file."""
    rows = [line for line in text.splitlines() if ".csv" in line and not line.startswith("#")]
    result = {}
    for row in rows:
        name, rest = row.split(".csv", 1)
        result[name] = re.findall(NUMBER, rest)
    return result


def collect(folders: list[pathlib.Path]) -> dict[str, dict | list]:
    """Read all logs and tables of the result folders."""
    logs = {path.stem: read_log(path.stem, path.read_text())
            for folder in folders for path in sorted(folder.glob("*.log"))}
    tables = {path.stem: read_table(path.read_text())
              for folder in folders for path in sorted(folder.glob("*.txt"))
              if path.stem != "machine"}
    return {"runs": {name: values for name, values in logs.items() if values},
            "unfinished": sorted(name for name, values in logs.items() if not values),
            "tables": tables}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=pathlib.Path, nargs="+")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    missing = [str(folder) for folder in args.folders if not folder.is_dir()]
    if missing:
        parser.error(f"no such folder: {', '.join(missing)}")
    result = collect(args.folders)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{len(result['runs'])} runs; unfinished: {result['unfinished'] or 'none'}")


if __name__ == "__main__":
    main()
