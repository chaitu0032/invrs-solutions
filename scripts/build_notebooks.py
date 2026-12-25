"""Build the self-contained Colab notebooks.

    uv run python scripts/build_notebooks.py

Each notebook runs on its own: it carries the package source as a base64 archive and the
pinned requirements from `uv.lock`. Rebuild after changing the source.
"""

import ast
import base64
import dataclasses
import io
import json
import subprocess
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "invrs_solutions"
TESTS = (  # Test files that these import are added too.
    "conftest.py",
    "test_fdfd_solver.py",
    "test_objective.py",
    "test_google_ceviche.py",
    "test_gpu_solver.py",
    "test_refine.py",
    "test_run.py",
)
NOTEBOOKS = ROOT / "notebooks"
ZIP_DATE = (2020, 1, 1, 0, 0, 0)  # Fixed, so that builds are reproducible.
LINE_WIDTH = 120


@dataclasses.dataclass(frozen=True)
class Notebook:
    name: str
    title: str
    notes: str
    memory_gb_per_job: float
    jobs: str  # Python source defining `JOBS`, a list of command argument lists.
    refine_stages: str  # Python source of a list of argument lists for `refine`, run in turn.
    gpu: bool = False  # Whether the devices are large enough for the GPU solver to pay off.


FULL = Notebook(
    name="ceviche_full",
    title="invrs-gym full ceviche challenges: seed sweep",
    notes="Beam splitter, mode converter, power splitter and waveguide bend at 10 nm.",
    memory_gb_per_job=2.0,
    jobs="""
    CHALLENGES = ["mode_converter", "waveguide_bend", "power_splitter", "beam_splitter"]
    SEEDS = range(4)
    JOBS = [
        ["-m", "invrs_solutions.pipeline", f"ceviche_{c}", "--seed", str(s), "--no-lock"]
        for s in SEEDS
        for c in CHALLENGES
    ]
    JOBS += [
        ["-m", "invrs_solutions.generator", f"ceviche_{c}", "--seed", str(s), "--steps", "300",
         "--brush-size", size, "--beta", beta, "--no-lock"]
        for s in SEEDS
        for c in CHALLENGES
        for size in ("8", "10")
        for beta in ("2", "8")
    ]
    """,
    refine_stages="""[
    ["--clean-size", "8", "--first-order", "--max-simulations", "600", "--max-hours", "0.5"],
    ["--clean-size", "8", "--max-simulations", "40", "--max-hours", "1"],
]""",
    gpu=True,
)
WDM = Notebook(
    name="ceviche_wdm",
    title="invrs-gym full ceviche WDM: seed sweep",
    notes=(
        "The 10 nm level has 626,240 unknowns; one factorisation took 28 s and about 1.5 GB "
        "on an Apple M1. Coarse levels run for every seed first; then the best seed alone is "
        "continued at 10 nm. Expect hours, not minutes."
    ),
    memory_gb_per_job=2.5,
    jobs="""
    SEEDS = range(6)
    JOBS = [
        ["-m", "invrs_solutions.pipeline", "ceviche_wdm", "--seed", str(s), "--end-level", "2",
         "--no-lock"]
        for s in SEEDS
    ]
    """,
    # The shift stops the search from using the 10 nm grid's error in wavelength, about 1.1 nm.
    refine_stages="""[
    ["--clean-size", "8", "--first-order", "--shift-nm", "2", "--max-simulations", "1500",
     "--max-hours", "5"],
]""",
    gpu=True,
)
LIGHTWEIGHT = Notebook(
    name="ceviche_lightweight",
    title="invrs-gym lightweight ceviche challenges: optimiser, schedule and seed sweep",
    notes="Compares optimisers and beta schedules over seeds.",
    memory_gb_per_job=1.0,
    jobs="""
    CHALLENGES = ["waveguide_bend", "mode_converter", "power_splitter", "beam_splitter", "wdm"]
    SEEDS = range(8)
    SETTINGS = [
        ["--optimizer", "density_lbfgsb", "--steps", "160", "--betas", "4", "8", "16", "32"],
        ["--optimizer", "density_lbfgsb", "--steps", "240", "--betas", "4", "8", "16", "32",
         "64", "128"],
        ["--optimizer", "density_adam", "--steps", "240", "--betas", "4", "8", "16", "32"],
    ]
    JOBS = [
        ["-m", "invrs_solutions.run", f"ceviche_lightweight_{c}", "--seed", str(s), *setting,
         "--no-lock"]
        for s in SEEDS
        for c in CHALLENGES
        for setting in SETTINGS
    ]
    JOBS += [
        ["-m", "invrs_solutions.generator", f"ceviche_lightweight_{c}", "--seed", str(s),
         "--steps", "300",
         "--brush-size", size, "--beta", beta, "--no-lock"]
        for s in SEEDS
        for c in CHALLENGES
        for size in ("3", "4")
        for beta in ("2", "8")
    ]
    """,
    refine_stages='[["--clean-size", "3", "--max-simulations", "12", "--max-hours", "1"]]',
)
GOOGLE = Notebook(
    name="google_ceviche",
    title="google/ceviche-challenges prefabs: schedule and seed sweep",
    notes="The prefabs define no targets; the invrs-gym transmission windows are applied.",
    memory_gb_per_job=1.0,
    jobs="""
    PREFABS = ["waveguide_bend_1um", "waveguide_bend_2um", "waveguide_bend_3um",
               "beam_splitter_pico", "mode_converter_12", "mode_converter_13",
               "mode_converter_23", "wdm"]
    SEEDS = range(8)
    SETTINGS = [
        ["--steps", "160", "--betas", "4", "8", "16", "32"],
        ["--steps", "240", "--betas", "4", "8", "16", "32", "64", "128"],
    ]
    JOBS = [
        ["-m", "invrs_solutions.run", f"google_{p}", "--seed", str(s), *setting,
         "--results-dir", "results/google_ceviche", "--no-lock"]
        for s in SEEDS
        for p in PREFABS
        for setting in SETTINGS
    ]
    # A brush must fit in the waveguides: 160 nm (4 px) for the splitter, 200 nm (4 px) or more
    # for the others.
    JOBS += [
        ["-m", "invrs_solutions.generator", f"google_{p}", "--seed", str(s), "--steps", "300",
         "--brush-size", "3", "--beta", beta, "--results-dir", "results/google_ceviche",
         "--no-lock"]
        for s in SEEDS
        for p in PREFABS
        for beta in ("2", "8")
    ]
    """,
    refine_stages='[["--clean-size", "3", "--max-simulations", "12", "--max-hours", "1"]]',
)
ALL = (LIGHTWEIGHT, FULL, WDM, GOOGLE)

GPU_ADVICE = (
    "With an NVIDIA GPU the simulations run on it, which is much faster; otherwise choose a "
    "runtime with many CPU cores and high RAM."
)
CPU_ADVICE = (
    "These devices are small and are simulated on the CPU: choose a runtime with many CPU cores."
)

INSTALL = """
import base64, io, os, pathlib, shutil, subprocess, zipfile

WORK = pathlib.Path("/content/invrs-solutions")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_ZIP))).extractall(WORK)
ON_GPU = USES_GPU and shutil.which("nvidia-smi") is not None
(WORK / "requirements.txt").write_text(REQUIREMENTS + (GPU_REQUIREMENTS if ON_GPU else ""))
subprocess.run("pip install -q uv && uv venv -q --clear --python 3.12 .venv && "
               "uv pip install -q -p .venv -r requirements.txt", shell=True, check=True)
ENV = {**os.environ, "PYTHONPATH": str(WORK), "OMP_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu", "PYTHONWARNINGS": "ignore",
       "INVRS_SOLVER": "cudss" if ON_GPU else "superlu"}
# Downloads a database once; parallel first imports collide.
subprocess.run([".venv/bin/python", "-c", "import invrs_gym"], env=ENV, check=True)
print("installed; solver on", "GPU" if ON_GPU else "CPU")
"""

CHECK = """
# Check the package on this machine before spending hours on a sweep.
subprocess.run([".venv/bin/python", "-m", "pytest", "-q", "tests"], env=ENV, check=True)
"""

SWEEP = """
import concurrent.futures, itertools, time

available_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 1e9
WORKERS = max(1, min(os.cpu_count(), int(available_gb // MEMORY_GB_PER_JOB)))
WORKERS = min(WORKERS, 3) if ON_GPU else WORKERS  # The jobs share the GPU's memory.
LOGS = WORK / "logs"
LOGS.mkdir(exist_ok=True)

def launch(index, args):
    start = time.time()
    log = LOGS / f"job_{index:03d}.log"
    with log.open("w") as f:
        code = subprocess.run([".venv/bin/python", *args], env=ENV, stdout=f, stderr=f).returncode
    print(f"job {index}: exit {code}, {time.time() - start:.0f} s: {' '.join(args)}", flush=True)
    return code

print(f"{len(JOBS)} jobs, {WORKERS} at a time")
with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
    codes = list(pool.map(launch, itertools.count(), JOBS))
print("failed jobs:", [i for i, code in enumerate(codes) if code])
"""

SUMMARY = """
import pandas as pd

RESULTS = WORK / RESULTS_DIR
table = pd.read_csv(RESULTS / "results.csv").sort_values(
    ["challenge", "eval_metric"], ascending=[True, False])
display(table.groupby("challenge").head(5))
display(table.groupby(["challenge", "optimizer", "steps"])["solved"].agg(["mean", "count"]))
"""

CONTINUE_WDM = """
# Continue the best 20 nm design on the 10 nm grid.
best = table[table.grid_nm == 20].iloc[0]
start = RESULTS / best.challenge / best.run_id / "params.npz"
launch(999, ["-m", "invrs_solutions.pipeline", "ceviche_wdm", "--seed", str(best.seed),
             "--start-level", "2", "--init-from", str(start), "--no-lock"])
print((LOGS / "job_999.log").read_text()[-1500:])
"""

REFINE = """
# Refine the best designs pixel by pixel. Each stage starts from the design of the one before.
def refine(index, challenge, start):
    for stage, options in enumerate(REFINE_STAGES):
        if launch(1000 + 10 * index + stage, [
            "-m", "invrs_solutions.refine", challenge, "--init-from", str(start), *options,
            "--results-dir", RESULTS_DIR, "--no-lock",
        ]):
            return 1
        runs = pd.read_csv(RESULTS / "results.csv")
        run = runs[(runs.init_from == str(start)) & (runs.optimizer == "refine")].iloc[-1]
        start = RESULTS / challenge / run.run_id / "params_binary.npz"
    return 0

runs = pd.read_csv(RESULTS / "results.csv")
runs = runs[runs.grid_nm.isna() & (runs.optimizer != "refine")]
best = runs.sort_values("eval_metric", ascending=False).groupby("challenge").head(DESIGNS_TO_REFINE)
starts = [RESULTS / r.challenge / r.run_id / "params_binary.npz" for r in best.itertuples()]
with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
    codes = list(pool.map(refine, itertools.count(), best.challenge, starts))
print("failed refinements:", [str(s) for s, code in zip(starts, codes) if code])
runs = pd.read_csv(RESULTS / "results.csv")
display(runs[runs.optimizer == "refine"].sort_values(
    ["challenge", "eval_metric"], ascending=[True, False]))
"""

DOWNLOAD = """
from google.colab import files

files.download(shutil.make_archive("/content/NAME_results", "zip", WORK, "results"))
"""


def with_imports(names: tuple[str, ...], folder: Path) -> tuple[str, ...]:
    """Return `names` and every file of `folder` that they import, directly or not."""
    found: tuple[str, ...] = ()
    waiting = names
    while waiting:
        name, *rest = waiting
        found = (*found, name)
        imported = [
            f"{module.split('.')[0]}.py"
            for node in ast.walk(ast.parse((folder / name).read_text()))
            for module in _modules(node)
        ]
        new = [n for n in dict.fromkeys(imported) if (folder / n).is_file()]
        waiting = (*rest, *(n for n in new if n not in found and n not in rest))
    return tuple(sorted(found))


def _modules(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        return [node.module]
    return []


def source_zip() -> bytes:
    """Return a reproducible archive of the package and its tests."""
    # The other folders of the package belong to other challenges.
    sources = sorted([*PACKAGE.glob("*.py"), *(PACKAGE / "google_ceviche").rglob("*.py")])
    package = [(p, str(p.relative_to(PACKAGE.parent))) for p in sources]
    tests = [
        (ROOT / "tests" / name, f"tests/{name}") for name in with_imports(TESTS, ROOT / "tests")
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, name in (*package, *tests):
            info = zipfile.ZipInfo(name, ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def requirements() -> tuple[str, str]:
    """Return the pinned requirements, including pytest, and those the GPU solver adds."""
    base = _exported()
    extra = [line for line in _exported("--extra", "gpu") if line not in base]
    return "\n".join(base) + "\n", "\n".join(extra) + "\n"


def _exported(*options: str) -> list[str]:
    command = ["uv", "export", "--quiet", "--frozen", "--no-emit-project", "--no-hashes"]
    output = subprocess.run(
        [*command, "--no-annotate", *options],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in output.stdout.splitlines() if not line.startswith("#")]


def build(notebook: Notebook, archive: bytes, pinned: tuple[str, str]) -> str:
    """Return the notebook as JSON text."""
    encoded = "\n".join(textwrap.wrap(base64.b64encode(archive).decode(), LINE_WIDTH))
    results_dir = "results/google_ceviche" if notebook is GOOGLE else "results"
    intro = (
        f"# {notebook.title}\n\n{notebook.notes}\n\n"
        f"Run all cells in order. {GPU_ADVICE if notebook.gpu else CPU_ADVICE} The best designs "
        "are then refined pixel by pixel, which gave all our best designs, with no edge "
        "roughness ignored when features are measured. The last cell downloads the results.\n\n"
        "Generated by `scripts/build_notebooks.py`; do not edit by hand."
    )
    cells = [
        _markdown(intro),
        _code(
            f'REQUIREMENTS = """{pinned[0]}"""\nGPU_REQUIREMENTS = """{pinned[1]}"""\n'
            f'USES_GPU = {notebook.gpu}\nSOURCE_ZIP = """{encoded}"""\n{INSTALL}'
        ),
        _markdown("## Check"),
        _code(CHECK),
        _markdown("## Sweep\n\nEdit the lists below to change its size."),
        _code(
            f"MEMORY_GB_PER_JOB = {notebook.memory_gb_per_job}\n{textwrap.dedent(notebook.jobs)}"
        ),
        _code(SWEEP),
        _code(f'RESULTS_DIR = "{results_dir}"\n{SUMMARY}'),
        *([_code(CONTINUE_WDM)] if notebook is WDM else []),
        _markdown("## Refinement"),
        _code(f"DESIGNS_TO_REFINE = 1\nREFINE_STAGES = {notebook.refine_stages}\n{REFINE}"),
        _code(DOWNLOAD.replace("NAME", notebook.name)),
    ]
    metadata = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    content = {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 0}
    return json.dumps(content, indent=1) + "\n"


def _markdown(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str) -> dict[str, object]:
    cell = {"cell_type": "code", "metadata": {}, "source": text.strip()}
    return {**cell, "execution_count": None, "outputs": []}


def main() -> None:
    NOTEBOOKS.mkdir(exist_ok=True)
    archive, pinned = source_zip(), requirements()
    for notebook in ALL:
        path = NOTEBOOKS / f"{notebook.name}.ipynb"
        path.write_text(build(notebook, archive, pinned))
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
