"""Generate the self-contained Colab notebook from this package's modules and tests.

Example:
    python -m invrs_solutions.born_series.build_notebook notebooks/born_series.ipynb
"""

import json
import pathlib
import sys

PACKAGE_DIR = pathlib.Path(__file__).parent
TEST_DIR = PACKAGE_DIR.parents[2] / "tests" / "born_series"
SKIPPED = ("build_notebook.py", "plot.py", "report.py", "test_report.py")

INTRO = """# Modified Born series solver in JAX

Solves Maxwell's equations in two dimensions, and wave problems in one and three, with one
pair of Fourier transforms per iteration and no matrix.

1. Installs JAX for GPU and `invrs_gym`, and writes the solver to disk.
2. Runs the tests.
3. Compares the field around a cylinder with the exact Mie solution.
4. Solves whole metalenses, 50 µm to 1 mm wide, and compares them with the unit-cell model.
5. Differentiates a power with respect to the permittivity through the adjoint solve.

Runtime > Change runtime type > GPU, then Run all. A T4 is enough.

The solver was written from the published papers alone (Osnabrugge 2016, Krüger 2017,
Osnabrugge 2021). Results and limits are in `results/born_series/README.md` of the repository,
which also holds the designs for the ceviche and metalens cross-checks."""

INSTALL = """%pip install -q "jax[cuda12]==0.12.2" invrs_gym==1.6.2 pytest
# If pip replaced a package that was already imported, restart the runtime and Run all."""

SETUP = """import json, os, pathlib, subprocess, sys
os.environ["PYTHONPATH"] = "/content/src"
sys.path.insert(0, "/content/src")
OUT = pathlib.Path("/content/born_series_results"); OUT.mkdir(exist_ok=True)
# Unpacks the refractive-index database once.
subprocess.run([sys.executable, "-c", "import invrs_gym"], check=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

TEST = """# If a test fails, the results below must not be trusted.
!cd /content && python -m pytest -q -p no:cacheprovider tests/born_series"""

MIE = """!python -m invrs_solutions.born_series.validate --output {OUT}/mie.json > /dev/null
for row in json.loads((OUT / "mie.json").read_text()):
    print(f'n={row["index"]:10s} r={row["radius"]} {"across" if row["in_plane"] else "along ":6s} '
          f'h={row["spacing"]} {row["method"]:5s} error={row["relative_error"]:.1e} '
          f'iterations={row["iterations"]} {row["seconds"]:.2f} s')"""

LENS = """!python -m invrs_solutions.born_series.large --widths 50 200 1000 \\
  --output {OUT}/large.json > /dev/null
for row in json.loads((OUT / "large.json").read_text()):
    print(f'{row["width_um"]:6.0f} um {row["points"] / 1e6:6.1f}M points '
          f'{row["iterations"]} iterations {row["seconds"]:6.1f} s '
          f'whole lens {row["efficiency_full_wave"]:.3f} '
          f'unit cells {row["efficiency_unit_cells"]:.3f}')"""

GRADIENT = """import jax, jax.numpy as jnp, numpy as np
from invrs_solutions.born_series import adjoint, media, solver
jax.config.update("jax_enable_x64", True)
grid = solver.Grid((300, 300), 0.03)
x, y = np.meshgrid(*(np.arange(300) * 0.03 - 4.5,) * 2, indexing="ij")
loss = jnp.asarray(media.absorber((300, 300), (80, 80), 4.0))
source = jnp.asarray(np.exp(-((x + 1.5) ** 2 + y**2) / 0.01) + 0j)
detector = jnp.asarray((x > 1.4) & (x < 1.5) & (np.abs(y) < 0.3))
problem = adjoint.Problem(grid, 2 * np.pi, tolerance=1e-8)

def power(eps):
    field = adjoint.solve_field(problem, eps + 1j * loss, source)
    return jnp.sum(detector * jnp.abs(field) ** 2)

eps = jnp.asarray(1 + 1.0 * (np.hypot(x, y) < 0.8))
value, gradient = jax.value_and_grad(power)(eps)
i, j, step = 150, 155, 1e-4
change = power(eps.at[i, j].add(step)) - power(eps.at[i, j].add(-step))
print("power", value, " adjoint", gradient[i, j], " finite difference", change / (2 * step))"""


def _cell(kind: str, source: str) -> dict[str, object]:
    base: dict[str, object] = {
        "cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True),
    }
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


def _module_cells() -> list[dict[str, object]]:
    package, tests = "/content/src/invrs_solutions/born_series", "/content/tests/born_series"
    sources = [
        f"%%writefile {target}/{path.name}\n{path.read_text() or '# Empty.'}"
        for folder, target in ((PACKAGE_DIR, package), (TEST_DIR, tests))
        for path in sorted(folder.glob("*.py")) if path.name not in SKIPPED
    ]
    return [_cell("code", source) for source in (f"!mkdir -p {package} {tests}", *sources)]


def build() -> dict[str, object]:
    """Return the notebook as a JSON-serialisable dictionary."""
    code = (SETUP, TEST, MIE, LENS, GRADIENT)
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
