"""Generate `notebooks/diffractive_splitter.ipynb`, a self-contained Colab notebook.

The notebook embeds the modules it needs as `%%writefile` cells copied from this
directory. Rerun this script whenever a module changes; `--check` only reports whether
the notebook is up to date. Only the standard library is needed.
"""

import argparse
import json
import pathlib
import sys

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parents[2]
NOTEBOOK_PATH = REPO_DIR / "notebooks" / "diffractive_splitter.ipynb"
EMBEDDED_MODULES = (
    "__init__",
    "core",
    "thin_element",
    "report",
    "methods/__init__",
    "methods/slice_batch",
    "methods/global_search",
    "methods/legalise",
    "methods/boundary_search",
)

INTRO = """\
# Diffractive splitter: global search and boundary search on a GPU

Optimises the invrs-gym `diffractive_splitter` challenge (7 x 7 beam splitter), and scores
the designs with the leaderboard's settings: 1000 Fourier terms, 64-bit, binary designs.
The score is `eval_metric = total_efficiency * (1 - uniformity_error)`. The published best
is 0.5964. The preset `reproduce` found a design with 0.7069 for us. The settings of `wide`
gave 0.7379 with `SEED = 2`, in the sweep of the repository. Our best design (0.7415) needed
one more step, which this notebook does not contain: see `results/diffractive_splitter/README.md` there.

**To run:** choose *Runtime > Change runtime type > GPU*, then *Runtime > Run all*.
Everything needed is in this file. Finished steps are skipped when the notebook is run
again. Without Google Drive, files are lost when Colab recycles the VM.

1. **Global search.** Many random designs are optimised with a fast slice model, which is
   calibrated with a few full simulations. The best designs are simulated in full.
2. **Boundary search.** The best designs are made manufacturable (at least 10 pixels wide
   and apart), and their edges are moved with a linear program on the derivatives of all
   49 orders. Only changes that improve the simulated metric are kept.
3. **Final search** (preset `wide` only). The best results continue with 1000 terms.
4. **Scoring** with 1000 terms in 64-bit.

| Preset | Designs | Time |
|---|---|---|
| `reproduce` | 1024, then the best 2 | 30 min on a TITAN RTX (sum of measured steps) |
| `wide` | 6144, then the best 8, then the best 2 | about 2 h (estimate) |

A free Colab T4 has roughly half the speed of a TITAN RTX, so expect about 1 h for
`reproduce` (estimate). Results differ slightly between GPUs, because of rounding.
"""

INSTALL = '''\
#@title Install dependencies
import importlib.metadata
import os
import subprocess
import sys

JAX_VERSION = "0.12.2"
REQUIREMENTS = (
    "invrs_gym==1.6.2",
    "invrs_opt==0.12.1",
    "imageruler==0.3.0",
    "fmmax==1.7.1",
    "totypes==0.9.1",
)
# From the JAX installation guide: CUDA 13 wheels need driver 580 or newer, and CUDA 12
# wheels support GPUs up to Turing (such as the T4), but not the A100.
MIN_DRIVER_CUDA13 = 580


def gpu_name_and_driver() -> tuple[str, int]:
    """Return the GPU name and the major version of its driver."""
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        output = subprocess.run(query, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "No GPU found. Choose Runtime > Change runtime type > GPU, and run again."
        ) from exc
    name, driver = output.stdout.splitlines()[0].split(", ")
    return name, int(driver.split(".")[0])


def install() -> None:
    """Install the pinned packages, with the JAX build that suits the driver."""
    name, driver = gpu_name_and_driver()
    if driver >= MIN_DRIVER_CUDA13:
        cuda = "cuda13"
    elif "T4" in name:
        cuda = "cuda12"
    else:
        raise RuntimeError(f"{name} needs driver {MIN_DRIVER_CUDA13}, has {driver}.")
    print(f"{name}, driver {driver}: installing jax[{cuda}]=={JAX_VERSION}")
    packages = (f"jax[{cuda}]=={JAX_VERSION}", *REQUIREMENTS)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    if "jax" in sys.modules and sys.modules["jax"].__version__ != JAX_VERSION:
        raise RuntimeError("Choose Runtime > Restart session, then run all cells again.")


# `jeig` is deliberately not installed: fmmax would then use its default backend, which
# runs on the CPU with torch, instead of cuSOLVER.
SMOKE = os.environ.get("SMOKE", "0") == "1"
if not SMOKE:
    install()
print("jax", importlib.metadata.version("jax"))
'''

SETTINGS = """\
#@title Settings
import json
import pathlib

PRESET = "reproduce"  #@param ["reproduce", "wide"]
SEED = 0  #@param {type:"integer"}
MOUNT_DRIVE = False  #@param {type:"boolean"}
PRESET = "smoke" if SMOKE else os.environ.get("SPLITTER_PRESET", PRESET)

# `screen` and `final` are the two rounds of the boundary search: the number of designs,
# and the limits for each of them. The time limits are generous for slow GPUs.
PRESETS = {
    "reproduce": {
        "search": {"num-designs": 1024, "top-k": 16, "max-seconds": 3600},
        "screen": (2, {"num-terms": 800, "iterations": 100, "max-seconds": 3600}),
        "final": (0, {}),
        "score_terms": 1000,
    },
    "wide": {
        "search": {
            "num-designs": 6144,
            "rounds": 4,
            "evals-per-round": 16,
            "top-k": 24,
            "max-seconds": 3600,
        },
        "screen": (8, {"num-terms": 800, "iterations": 2000, "max-seconds": 300}),
        "final": (2, {"num-terms": 1000, "iterations": 2000, "max-seconds": 1200}),
        "score_terms": 1000,
    },
    "smoke": {  # A quick test of the code path, without useful results.
        "search": {
            "num-terms": 100,
            "num-designs": 32,
            "batch-size": 16,
            "steps": 10,
            "fit-steps": 5,
            "max-slices": 2,
            "pool-size": 16,
            "top-k": 2,
            "evals-per-round": 4,
            "max-seconds": 600,
        },
        "screen": (1, {"num-terms": 100, "iterations": 1, "max-seconds": 300}),
        "final": (1, {"num-terms": 120, "iterations": 1, "max-seconds": 300}),
        # The 9 x 9 orders of the plot need more than 100 terms.
        "score_terms": 150,
    },
}
settings = PRESETS[PRESET]

SRC_DIR = pathlib.Path("src").resolve()
OUT_DIR = pathlib.Path(os.environ.get("SPLITTER_OUT", "outputs")).resolve()
if MOUNT_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    OUT_DIR = pathlib.Path("/content/drive/MyDrive/diffractive_splitter")
RUN_DIR = OUT_DIR / f"{PRESET}-seed{SEED}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
(SRC_DIR / "invrs_solutions" / "diffractive_splitter" / "methods").mkdir(
    parents=True, exist_ok=True
)
(RUN_DIR / "settings.json").write_text(json.dumps({"seed": SEED, **settings}, indent=2))
print("Results go to", RUN_DIR)
"""

SOURCES = """\
## Source modules

Copies of the repository's modules, written by `build_notebook.py`. Edit them in the
repository rather than here.
"""

RUNNER = '''\
#@title Define how a step is run
import time
import zipfile

PACKAGE = "invrs_solutions.diffractive_splitter"
JAX_CHECK = "import jax; d = jax.devices()[0]; print(d.platform, d.device_kind)"


def run_python(*args: str) -> None:
    """Run Python in a separate process, which has the GPU to itself; show its output."""
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR), "PYTHONUNBUFFERED": "1"}
    env = {**env, "PYTHONWARNINGS": "ignore::SyntaxWarning"}
    command = [sys.executable, *args]
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        lines = []
        for line in process.stdout:
            lines.append(line)
            print(line, end="", flush=True)
    if process.returncode != 0:
        raise RuntimeError(f"{args} failed:\\n{''.join(lines[-20:])}")


def run_step(module: str, out: pathlib.Path, options: dict, *args: str) -> None:
    """Run one of the modules, unless an earlier run of this step has finished."""
    marker = out / "finished.json"
    if marker.exists():
        print(f"{out.name}: already finished")
        return
    start = time.time()
    flags = [text for key, value in options.items() for text in (f"--{key}", str(value))]
    run_python("-m", f"{PACKAGE}.{module}", *args, *flags, "--out", str(out))
    seconds = time.time() - start
    marker.write_text(json.dumps({"module": module, "seconds": seconds, **options}))
    print(f"{out.name}: finished in {seconds / 60:.1f} min")


# This first import also unpacks the gym's database of refractive indices.
run_python("-c", "import invrs_gym")
devices = subprocess.run(
    [sys.executable, "-c", JAX_CHECK], capture_output=True, text=True, check=True
).stdout
print("Device:", devices)
if not SMOKE and not devices.startswith("gpu"):
    raise RuntimeError("JAX does not see the GPU; rerun the installation cell.")
'''

SEARCH = """\
#@title 1. Global search
SEARCH_DIR = RUN_DIR / "global_search"
run_step("methods.global_search", SEARCH_DIR, {"seed": SEED, **settings["search"]})
"""

BOUNDARY = '''\
#@title 2. and 3. Boundary search
def refine(designs: list[pathlib.Path], folder: str, options: dict) -> list[dict]:
    """Refine all designs, and return the results, starting with the best one."""
    results = []
    for rank, design in enumerate(designs, start=1):
        out = RUN_DIR / folder / f"design{rank}"
        args = ("--init", str(design))
        run_step("methods.boundary_search", out, {"seed": SEED, **options}, *args)
        metric = json.loads((out / "log.json").read_text())["gym_metric"]
        results.append({"design": out / "best_feasible.json", "metric": metric})
    return sorted(results, key=lambda result: result["metric"], reverse=True)


num_screened, screen_options = settings["screen"]
num_final, final_options = settings["final"]
starts = sorted((SEARCH_DIR / "candidates").glob("rank*.json"))[:num_screened]
results = refine(starts, "screen", screen_options)
if num_final:
    finalists = [result["design"] for result in results[:num_final]]
    results = refine(finalists, "final", final_options)
for result in results:
    print(f"{result['metric']:.4f}  {result['design'].relative_to(RUN_DIR)}")
'''

SCORE = """\
#@title 4. Score the designs in 64-bit
SCORE_DIR = RUN_DIR / "score"
for rank, result in enumerate(results, start=1):
    options = {"num-terms": settings["score_terms"]}
    args = (str(result["design"]), "--x64")
    run_step("report", SCORE_DIR / f"design{rank}", options, *args)
"""

TABLE = """\
#@title Compare with the published best
from IPython.display import Image, display

scores = [
    (path.parent, json.loads(path.read_text()))
    for path in sorted(SCORE_DIR.glob("*/metrics.json"))
]
scores = sorted(scores, key=lambda item: item[1]["eval_metric"], reverse=True)
published = scores[0][1]["published_best_eval_metric"]
print(f"Published best: {published:.4f}")
print("eval metric  vs best  total eff.  unif. error  width  spacing  design")
for folder, metrics in scores:
    print(
        f"{metrics['eval_metric']:11.4f} {metrics['eval_metric'] - published:+8.4f} "
        f"{metrics['total_efficiency']:11.4f} {metrics['uniformity_error']:12.4f} "
        f"{metrics['minimum_width_px']:6d} {metrics['minimum_spacing_px']:8d}  "
        f"{folder.name}"
    )
print("\\nWidth and spacing are in pixels of 40 nm; the challenge requires 10.")
if SMOKE:
    print("SMOKE TEST: these numbers are meaningless.")
for folder, _ in scores:
    display(Image(filename=str(folder / "design.png")))
"""

DOWNLOAD = """\
#@title Download the results
archive = pathlib.Path("diffractive_splitter_results.zip").resolve()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
    for path in sorted(OUT_DIR.rglob("*")):
        if path.is_file():
            zip_file.write(path, path.relative_to(OUT_DIR))
print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB")
try:
    from google.colab import files
except ImportError:
    print("Not running in Colab, so the archive is not downloaded.")
else:
    files.download(str(archive))
"""


def module_cell(name: str) -> str:
    """Return the cell that writes one of the embedded modules."""
    source = (PACKAGE_DIR / f"{name}.py").read_text(encoding="utf-8")
    path = f"src/invrs_solutions/diffractive_splitter/{name}.py"
    return f"%%writefile {path}\n{source}"


def module_cell_id(name: str) -> str:
    """Return a valid cell id for one of the embedded modules."""
    words = name.replace("/", "_").split("_")
    return "-".join(["module", *(word for word in words if word)])


def build_cells() -> tuple[tuple[str, str, str], ...]:
    """Return the `(id, type, source)` of every cell."""
    modules = tuple(
        (module_cell_id(name), "code", module_cell(name)) for name in EMBEDDED_MODULES
    )
    return (
        ("intro", "markdown", INTRO),
        ("install", "code", INSTALL),
        ("settings", "code", SETTINGS),
        ("sources", "markdown", SOURCES),
        *modules,
        ("runner", "code", RUNNER),
        ("search", "code", SEARCH),
        ("boundary", "code", BOUNDARY),
        ("score", "code", SCORE),
        ("table", "code", TABLE),
        ("download", "code", DOWNLOAD),
    )


def notebook_cell(cell_id: str, cell_type: str, source: str) -> dict:
    """Return a cell in the notebook format."""
    lines = source.rstrip("\n").splitlines(keepends=True)
    cell = {"cell_type": cell_type, "id": cell_id, "metadata": {}, "source": lines}
    if cell_type == "code":
        return {**cell, "execution_count": None, "outputs": []}
    return cell


def build_notebook() -> str:
    """Return the serialised notebook."""
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook = {
        "cells": [notebook_cell(*cell) for cell in build_cells()],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": kernel,
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Writes the notebook, or checks that it is up to date."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Do not write anything.")
    args = parser.parse_args()
    content = build_notebook()
    if args.check:
        exists = NOTEBOOK_PATH.exists()
        if not exists or NOTEBOOK_PATH.read_text(encoding="utf-8") != content:
            sys.exit(f"{NOTEBOOK_PATH} is out of date; rerun {__file__}")
        print("The notebook is up to date.")
        return
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
