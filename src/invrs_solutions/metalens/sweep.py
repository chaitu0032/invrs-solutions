"""Run a sweep of optimisations in parallel on one GPU or many cores, then refine and score.

Every stage skips outputs that exist, so an interrupted sweep can be restarted.

Example:
    python -m invrs_solutions.metalens.sweep --output-dir results/metalens/sweep --minutes 90
    python -m invrs_solutions.metalens.sweep --output-dir sweep --device gpu --skip-official
"""

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import subprocess
import sys
import time

import numpy as onp

THREADS_PER_RUN = 1
MEMORY_GB_PER_RUN = 2.0
# Each run takes about 1 GB of GPU memory. More runs than this mostly wait for each other.
GPU_WORKERS = 3
STARTUP_SECONDS = 60
MIN_PX = 5
PENALTY = (0.005, 0.02, 0.05, 0.15, 0.4)
SCHEDULE = "--betas 4 8 16 32 64 --steps {steps}"
FULL_STEPS, SMOKE_STEPS = "50 30 30 30 30", "2 1 1 1 1"


def run_table(seeds: int, steps: str) -> dict[str, tuple[str, str]]:
    """Return module and arguments by run name, most valuable runs first."""

    def penalty(scale: float) -> str:
        return "--length-weights " + " ".join(f"{scale * w:g}" for w in PENALTY)

    base = f"--loss softmin --solver symmetric {SCHEDULE.format(steps=steps)}"
    neural = "" if steps == FULL_STEPS else SCHEDULE.format(steps=steps)
    runs: dict[str, tuple[str, str]] = {}
    for seed in range(seeds):
        variants = {
            "lbfgsb_len": f"--minimum-width 6 {penalty(1)}",
            "adam_len": f"--optimizer density_adam --minimum-width 6 {penalty(1)}",
            "lbfgsb_len_x2": f"--minimum-width 6 {penalty(2)}",
            "lbfgsb_len_w5": f"--minimum-width 5 {penalty(1)}",
        }
        if seed % 2 == 0:
            variants = {**variants, "lbfgsb_free": ""}
        if seed % 4 == 0:
            official = f"--loss official --minimum-width 6 {penalty(1)}"
            variants = {**variants, "lbfgsb_len_officialloss": official}
        for name, extra in variants.items():
            runs = {**runs, f"{name}_s{seed}": ("optimize", f"{base} --seed {seed} {extra}")}
        # Neural reparameterisation (Hoyer et al. 2019) at two learning rates.
        for rate in (0.005, 0.002) if seed % 2 == 0 else ():
            args = f"{neural} --seed {seed} --learning-rate {rate}"
            runs = {**runs, f"neural_len_lr{rate}_s{seed}": ("neural", args)}
    return runs


def worker_count(device: str) -> int:
    """Return how many runs fit on the GPU, or in the available cores and memory."""
    if device == "gpu":
        return GPU_WORKERS
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 2
    memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return max(1, min(cores // THREADS_PER_RUN, int(0.8 * memory_gb / MEMORY_GB_PER_RUN)))


def child_environment(device: str) -> dict[str, str]:
    """Return the environment of a run, with capped threads."""
    threads = {f"{name}_NUM_THREADS": str(THREADS_PER_RUN) for name in ("OMP", "OPENBLAS", "MKL")}
    flags = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={THREADS_PER_RUN}"
    # NPROC sizes the thread pools of JAX itself, which otherwise start one thread per core
    # in every process and can exhaust the thread limit of a many-core machine.
    caps = {**threads, "NPROC": str(THREADS_PER_RUN), "XLA_FLAGS": flags}
    if device == "gpu":
        # Without preallocation, several runs share the memory of one GPU. Naming the
        # platform makes a run fail, rather than fall back to the CPU, if there is no GPU.
        shared = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "JAX_PLATFORMS": "cuda,cpu"}
        return {**os.environ, **caps, **shared}
    return {**os.environ, **caps, "JAX_PLATFORMS": "cpu"}


def launch(
    module: str, args: str, output: pathlib.Path, deadline: float, device: str = "cpu"
) -> bool:
    """Run one module unless its output is complete; return whether it succeeded."""
    done = output.with_name(output.name + ".done")
    if done.exists():
        return True
    remaining = deadline - time.time()
    if remaining < 30:
        print(f"{output.name}: not run, out of time", flush=True)
        return False
    command = [sys.executable, "-m", f"invrs_solutions.metalens.{module}", *args.split()]
    started = time.time()
    with open(output.with_name(output.name + ".log"), "w") as log:
        try:
            code = subprocess.run(
                command,
                env=child_environment(device),
                stdout=log,
                stderr=log,
                timeout=remaining,
            ).returncode
        except subprocess.TimeoutExpired:
            code = -1
    if code == 0:
        done.touch()
    print(f"{output.name}: exit {code} after {time.time() - started:.0f} s", flush=True)
    return code == 0


def launch_all(
    jobs: list[tuple[str, str, pathlib.Path]], deadline: float, workers: int, device: str
) -> None:
    """Run jobs in parallel until the deadline."""
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: launch(*job, deadline, device), jobs))


def score_all(output_dir: pathlib.Path) -> list[dict[str, object]]:
    """Score all binarised designs at the official resolution, best first."""
    import jax
    import jax.numpy as jnp

    from invrs_solutions.metalens import fast_solver, geometry, optimize

    sim = fast_solver.FastSimParams(solver="symmetric", vectorized=fast_solver.on_gpu())
    enhancement = jax.jit(lambda density: fast_solver.enhancement_ex(density, sim))
    rows = []
    for path in sorted(output_dir.glob("*.npz")):
        density = optimize.load_density(path)
        if not onp.isfinite(density).all():
            print(f"{path.stem}: skipped, the design is not finite", flush=True)
            continue
        binary = geometry.binarize(density)
        values = onp.asarray(enhancement(jnp.asarray(binary)))
        row = {"name": path.stem, "min": float(values.min()), "enhancement": values.tolist()}
        rows = [*rows, {**row, **geometry.geometry_report(binary)}]
    rows = sorted(rows, key=lambda row: -row["min"])
    (output_dir / "sweep.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def score_in_subprocess(output_dir: pathlib.Path, device: str) -> list[dict[str, object]]:
    """Run `score_all` in its own process, so that this one never holds a simulation."""
    module = "invrs_solutions.metalens.sweep"
    command = [sys.executable, "-m", module, "--score-only", "--output-dir", str(output_dir)]
    subprocess.run(command, check=True, env=child_environment(device))
    return json.loads((output_dir / "sweep.json").read_text())


def is_feasible(row: dict[str, object]) -> bool:
    """Return whether the design meets the challenge's minimum width and spacing."""
    return min(row["min_width_px"], row["min_spacing_px"]) >= MIN_PX


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--minutes", type=float, default=90, help="budget of the whole sweep")
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--only", default="", help="run only names that start with this")
    parser.add_argument("--refine-top", type=int, default=12)
    parser.add_argument("--refine-seconds", type=int, default=900)
    parser.add_argument("--workers", type=int, default=0, help="0 chooses automatically")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--skip-official",
        action="store_true",
        help="leave the memory-hungry official scoring of the winners to another machine",
    )
    parser.add_argument("--smoke", action="store_true", help="tiny settings, to test the pipeline")
    parser.add_argument("--score-only", action="store_true", help="only score existing designs")
    args = parser.parse_args()
    if args.score_only:
        score_all(args.output_dir)
        return
    out, start = args.output_dir, time.time()
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or worker_count(args.device)
    print(f"{workers} parallel runs on {args.device}", flush=True)

    # Reserve time for refinement, official scoring and convergence checks.
    end = start + 60 * args.minutes
    official = 0 if args.smoke or args.skip_official else 600
    rounds = math.ceil((args.refine_top + args.refine_top // 3) / workers)
    reserve = 60 if args.smoke else rounds * (args.refine_seconds + STARTUP_SECONDS) + official
    small = " --num-terms 40 --num-layers 4" if args.smoke else ""
    runs = run_table(args.seeds, SMOKE_STEPS if args.smoke else FULL_STEPS)
    runs = {name: run for name, run in runs.items() if name.startswith(args.only)}
    jobs = [
        (module, f"{a}{small} --output {out / name}.npz", out / name)
        for name, (module, a) in runs.items()
    ]
    launch_all(jobs, end - reserve, workers, args.device)

    rows = score_in_subprocess(out, args.device)
    # Penalised runs start the constrained refinement; it repairs small violations first.
    constrained = [r for r in rows if "_len" in r["name"]][: args.refine_top]
    picks = [(MIN_PX, r) for r in constrained] + [(0, r) for r in rows[: args.refine_top // 3]]
    jobs = [
        (
            "refine",
            f"--input {out / r['name']}.npz --output {out}/refine{px}_{r['name']}.npz "
            f"--min-px {px} --max-seconds {args.refine_seconds}{small}",
            out / f"refine{px}_{r['name']}",
        )
        for px, r in picks
    ]
    launch_all(jobs, end - official, workers, args.device)

    rows = score_in_subprocess(out, args.device)
    best = {"best_overall": rows[0], "best_100nm": next(filter(is_feasible, rows), None)}
    for label, row in best.items():
        print(label, row, flush=True)
        if row is None or args.smoke or args.skip_official:
            continue
        target = out / label
        target.mkdir(exist_ok=True)
        # Scoring the winners matters more than the budget; the job's hard limit still applies.
        late = time.time() + 1800
        design = f"{out / row['name']}.npz"
        launch("finalize", f"{design} --output-dir {target}", target / "finalize", late)
        check = f"{target / 'design.csv'} --output {target / 'convergence.json'}"
        launch("convergence", check, target / "convergence", late)


if __name__ == "__main__":
    main()
