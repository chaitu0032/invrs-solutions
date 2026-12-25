"""Generate the self-contained Colab notebook from this package's modules.

Example:
    python src/invrs_solutions/metalens/build_notebook.py notebooks/metalens.ipynb
"""

import json
import pathlib
import sys

PACKAGE_DIR = pathlib.Path(__file__).parent
EMBEDDED_MODULES = (
    "__init__.py",
    "fast_solver.py",
    "length_scale.py",
    "optimize.py",
    "geometry.py",
    "refine.py",
    "evaluate.py",
    "plot.py",
    "finalize.py",
    "convergence.py",
    "neural.py",
    "sweep.py",
    "test_fast_solver.py",
    "test_length_scale.py",
    "test_optimize.py",
    "test_refine.py",
    "test_sweep.py",
)

INTRO = """# invrs-gym `metalens`: full sweep on Colab

Maximises the minimum focal intensity enhancement at 450, 550 and 650 nm.

1. Installs JAX for GPU, `invrs_gym` and `invrs_opt`, and writes our modules to disk.
2. Tests the modules, including the reduced solver against the official simulator.
3. Runs `sweep.py`: optimisers, seeds, minimum widths and losses at the official resolution,
   then pixel refinement of the best designs, with and without the 100 nm constraint.
4. Scores the winners with the **official** invrs-gym simulator in 64 bit, on the CPU, and
   repeats the simulation at higher resolution.
5. Saves designs, metrics and figures in `/content/metalens_results.zip`.

Runtime > Change runtime type > GPU, then Run all. Re-running skips finished runs.
`MINUTES` below bounds the sweep. Scoring of the winners comes on top.

Compare the official score with the high-resolution ones before choosing a design: designs with
almost equal official scores have differed by 10% at high resolution."""

INSTALL = """%pip install -q "jax[cuda12]==0.12.2" fmmax==1.7.1 invrs_gym==1.6.2 invrs_opt==0.12.1 \\
  totypes==0.9.1 imageruler==0.3.0 optax==0.2.9 pytest
# If pip replaced a package that was already imported, restart the runtime and Run all."""

SETUP = """import json, os, pathlib, shutil, subprocess, sys
os.environ["PYTHONPATH"] = "/content/src"
os.environ["JAX_COMPILATION_CACHE_DIR"] = "/content/jax_cache"
OUT = pathlib.Path("/content/metalens_results")
# Unpacks the refractive-index database once, before parallel runs start.
subprocess.run([sys.executable, "-c", "import invrs_gym"], check=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

TEST = """# On the CPU, because the general solver has no GPU version. If a test fails, the results
# below must not be trusted.
!cd /content/src && JAX_PLATFORMS=cpu python -m pytest -q -p no:cacheprovider invrs_solutions/metalens"""

SWEEP = """MINUTES, SEEDS = 120, 8  # Runs are ordered by seed, so a short budget covers each method.
!python -m invrs_solutions.metalens.sweep --device gpu --output-dir {OUT} --minutes {MINUTES} \\
  --seeds {SEEDS} --refine-seconds 150"""

SAVE = """from IPython.display import Image, display
for row in json.loads((OUT / "sweep.json").read_text())[:15]:
    print(f'{row["name"]:40s} {row["min"]:7.3f} '
          f'width={row["min_width_px"]}px spacing={row["min_spacing_px"]}px')
for label in ("best_overall", "best_100nm"):
    for name in ("metrics.json", "convergence.json"):
        if (OUT / label / name).exists():
            print(label, name, (OUT / label / name).read_text())
    if (OUT / label / "metalens.png").exists():
        display(Image(str(OUT / label / "metalens.png")))
shutil.make_archive("/content/metalens_results", "zip", OUT)
try:
    from google.colab import files
    files.download("/content/metalens_results.zip")
except ImportError:
    print("Not on Colab; results are in", OUT)"""


def _cell(kind: str, source: str) -> dict[str, object]:
    base = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


def _module_cells() -> list[dict[str, object]]:
    target = "/content/src/invrs_solutions/metalens"
    cells = [_cell("code", f"!mkdir -p {target}")]
    sources = [
        f"%%writefile {target}/{name}\n{(PACKAGE_DIR / name).read_text()}"
        for name in EMBEDDED_MODULES
    ]
    return cells + [_cell("code", source) for source in sources]


def build() -> dict[str, object]:
    """Return the notebook as a JSON-serialisable dictionary."""
    code = (SETUP, TEST, SWEEP, SAVE)
    cells = [_cell("markdown", INTRO), _cell("code", INSTALL), *_module_cells()]
    cells = [*cells, *(_cell("code", source) for source in code)]
    return {
        "cells": [{**cell, "id": f"cell-{i}"} for i, cell in enumerate(cells)],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    pathlib.Path(sys.argv[1]).write_text(json.dumps(build(), indent=1) + "\n")
