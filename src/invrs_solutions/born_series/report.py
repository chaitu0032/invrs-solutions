"""Collect the saved results into `summary.json` and print them as tables.

Example:
    python -m invrs_solutions.born_series.report results/born_series
"""

import json
import pathlib
import sys

import numpy as onp

# Scores by finite elements with the pixels as drawn, from the verification folder of the ceviche
# work and from results/metalens/README.md. Like ours, they are cross-checks.
FEM = {
    "waveguide_bend_ours": 0.9725, "mode_converter_ours": 0.9352, "beam_splitter_ours": 0.4573,
    "power_splitter_ours": 0.0945, "beam_splitter_published": 0.1320, "metalens_ours": 27.04,
    "metalens_published_raelch": 20.52, "metalens_published_mfschubert": 18.05,
}
OFFICIAL_METALENS = {"metalens_ours": 28.636, "metalens_published_raelch": 20.146,
                     "metalens_published_mfschubert": 19.139}
SOLVED = 1e-6  # Largest residual accepted as converged.
THICK = {"border": 10.0, "absorption": 4.0}  # Thickest absorber of the metalens scan, in um.
CASES = ("scalar-1d", "scalar-2d", "vector-3d", "cylinder", "sphere")


def _load(folder: pathlib.Path, name: str) -> list[dict]:
    return json.loads((folder / "data" / f"{name}.json").read_text())


def ceviche_table(folder: pathlib.Path) -> list[dict]:
    """Return official, reproduced and converged scores of the ceviche designs."""
    rows = _load(folder, "ceviche_ours") + _load(folder, "ceviche_published")
    table = []
    for design in dict.fromkeys(row["design"] for row in rows):
        mine = [r for r in rows if r["design"] == design]
        main = [r for r in mine if r.get("method") == "gmres" and r["dtype"] == "complex128"]
        if not all(r["converged"] for r in main):
            raise ValueError(f"A solve of {design} did not converge.")
        spectral = [r for r in main if r["derivative"] == "spectral"]
        finest = max(spectral, key=lambda r: r["oversample"])
        table.append({
            "design": design,
            "official": next(r["eval_metric"] for r in mine if r["kind"] == "official"),
            "official_equations": next(r["eval_metric"] for r in main if r not in spectral),
            "spectral_by_grid": [r["eval_metric"] for r in spectral],
            "spectral_finest": finest["eval_metric"], "finite_elements": FEM.get(design),
            "iterations": max(finest["iterations"]),
            "seconds_all_wavelengths": sum(spectral[0]["seconds"]),
        })
    return table


def _thick_absorber(rows: list[dict]) -> dict:
    """Return the scores of one design with the thickest absorber, on its finest grid."""
    chosen = [r for r in rows if r["absorption"] == THICK["absorption"]
              and r["border"] == THICK["border"]]
    finest = max(chosen, key=lambda r: r["oversample"])
    # A row holds only its worst residual, which belongs to the solve with the most iterations.
    failed = finest["residual"] > SOLVED
    worst = finest["iterations"].index(max(finest["iterations"]))
    if failed and worst == finest["enhancement"].index(finest["min"]):
        raise ValueError(f"The score of {finest['design']} rests on a stalled solve.")
    return {"score": finest["min"], "enhancement_450_550_650": finest["enhancement"],
            "iterations": finest["iterations"], "seconds": finest["seconds"],
            "stalled_wavelength_index": worst if failed else None}


def metalens_table(folder: pathlib.Path) -> list[dict]:
    """Return the converged enhancements of the metalenses on the finest grid."""
    rows = [{**r, "design": "metalens_ours"} for r in _load(folder, "metalens_ours")]
    rows += _load(folder, "metalens_published")
    borders = [{**r, "design": "metalens_ours"} for r in _load(folder, "metalens_border")]
    borders += _load(folder, "metalens_published_border")
    table = []
    for design in dict.fromkeys(row["design"] for row in rows):
        chosen = [r for r in rows if r["design"] == design]
        if max(r["residual"] for r in chosen) > SOLVED:
            raise ValueError(f"A solve of {design} did not converge.")
        finest = [r for r in chosen if r["oversample"] == max(c["oversample"] for c in chosen)]
        table.append({
            "design": design, "official": OFFICIAL_METALENS[design],
            "spectral_finest": {r["sampling"]: r["min"] for r in finest},
            "enhancement_450_550_650": {r["sampling"]: r["enhancement"] for r in finest},
            "thick_absorber": _thick_absorber([r for r in borders if r["design"] == design]),
            "finite_elements": FEM[design], "iterations": max(finest[-1]["iterations"]),
            "seconds_all_wavelengths": sum(finest[-1]["seconds"]),
        })
    return table


def benchmark_table(folder: pathlib.Path) -> list[dict]:
    """Return the benchmark's cases for every solver, with the fastest time of each."""
    keys = ("case", "ppw", "relative_error", "seconds")
    names = {"gmres": "ours, GMRES", "born": "ours, plain series"}
    table = [{"solver": names.get(r["method"], r["method"]), "device": "GPU",
              "iterations": r.get("iterations"), **{k: r[k] for k in keys}}
             for r in _load(folder, "benchmark")]
    table += _load(folder, "outside_solvers")  # The benchmark's own output, fastest repeat.
    return sorted(table, key=lambda r: (CASES.index(r["case"]), r["ppw"], r["seconds"]))


def mie_table(folder: pathlib.Path) -> list[dict]:
    """Return errors against the exact field of a cylinder, with NaN written as null."""
    keys = ("index", "radius", "in_plane", "spacing", "absorber", "method", "iterations",
            "residual", "relative_error", "relative_error_away_from_interface", "seconds")
    return [
        {k: r[k] if not isinstance(r[k], float) or onp.isfinite(r[k]) else None for k in keys}
        for r in _load(folder, "mie")
    ]


def large_table(folder: pathlib.Path) -> list[dict]:
    """Return the cost of whole lenses and the light that they focus."""
    keys = ("width_um", "points", "method", "iterations", "seconds", "peak_gb_so_far",
            "efficiency_full_wave", "efficiency_unit_cells")
    rows = _load(folder, "large") + _load(folder, "large_cocr")
    return [{k: row[k] for k in keys} for row in rows]


def _show(rows: list[dict]) -> None:
    columns = list(rows[0])
    print("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns))
    for row in rows:
        cells = [f"{v:.4g}" if isinstance(v, float) else str(v) for v in row.values()]
        print("| " + " | ".join(cells) + " |")
    print()


def main() -> None:
    """Write `summary.json` in the folder given on the command line, and print the tables."""
    folder = pathlib.Path(sys.argv[1])
    tables = {
        "mie_cylinder": mie_table(folder), "ceviche": ceviche_table(folder),
        "metalens": metalens_table(folder), "benchmark": benchmark_table(folder),
        "whole_lens": large_table(folder),
    }
    for name, rows in tables.items():
        print(f"## {name}\n")
        _show(rows)
    summary = {
        "note": "Only the values named `official` are official scores; the rest are cross-checks.",
        "cloud_spend_usd": json.loads((folder / "data" / "cost.json").read_text())["total_usd"],
        **tables,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
