"""Run many single-threaded commands in parallel, a fixed number at a time.

Reads one command per line, `NAME MODULE ARGS...`, from standard input. Each writes to
`<log-dir>/<NAME>.log`, and its status and duration are appended to `<log-dir>/steps.csv`.
If more than `--max-failures` commands fail, the rest are stopped and the exit code is 3.

Commands are not pinned to cores: the queue already confines each job to cores of its own,
and the operating system can move commands away from busy ones.
"""

import argparse
import concurrent.futures
import os
import pathlib
import shlex
import subprocess
import sys
import threading
import time

PACKAGE = "invrs_solutions.meta_atom_library"
CGROUP = pathlib.Path("/sys/fs/cgroup")
MEMORY_PER_WORKER_GB = 2.0
POLL_SECONDS = 0.5
ABORTED = 3


def available_threads() -> int:
    """Return the number of hardware threads this process may use."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def cpu_quota() -> float:
    """Return the number of CPUs the container may use, infinite if unlimited."""
    path = CGROUP / "cpu.max"
    if not path.exists():
        return float("inf")
    quota, period = path.read_text().split()
    return float("inf") if quota == "max" else int(quota) / int(period)


def available_memory_gb() -> float:
    """Return the memory left on the host or in the container, whichever is less."""
    limits = [float("inf")]
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.exists():
        lines = dict(x.split(":", 1) for x in meminfo.read_text().splitlines())
        limits = [*limits, int(lines["MemAvailable"].split()[0]) / 1e6]
    path = CGROUP / "memory.max"
    if path.exists() and path.read_text().strip() != "max":
        limits = [*limits, int(path.read_text()) / 1e9]
    return min(limits)


def default_workers() -> int:
    """Return one worker per physical core, as far as quota, memory and the job allow."""
    threads = min(available_threads(), cpu_quota())
    memory = available_memory_gb() / MEMORY_PER_WORKER_GB
    declared = int(os.environ.get("JOB_CORES", "0")) or float("inf")
    return max(1, int(min(threads / 2, memory, declared)))


def wait_for(process: "subprocess.Popen[bytes]", abort: threading.Event) -> int:
    """Return the exit code of a process, terminating it if `abort` gets set."""
    while process.poll() is None:
        if abort.is_set():
            process.terminate()
            return process.wait()
        time.sleep(POLL_SECONDS)
    return process.returncode


def run_command(
    line: str,
    log_dir: pathlib.Path,
    abort: threading.Event,
) -> tuple[str, int]:
    """Run one command, returning its name and exit code."""
    name, module, *args = shlex.split(line)
    if abort.is_set():
        return name, ABORTED
    command = [sys.executable, "-m", f"{PACKAGE}.{module}", *args]
    start = time.monotonic()
    with (log_dir / f"{name}.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        code = wait_for(process, abort)
    status = "ok" if code == 0 else "failed"
    row = f"{name},{status},{time.monotonic() - start:.0f}"
    print(row, flush=True)
    with (log_dir / "steps.csv").open("a") as steps:
        steps.write(row + "\n")
    return name, code


def run_all(
    lines: list[str], workers: int, log_dir: pathlib.Path, max_failures: int
) -> tuple[list[str], bool]:
    """Run the commands, returning the names that failed and whether it gave up."""
    threads = available_threads()
    print(f"{len(lines)} commands on {workers} of {threads} cpus", flush=True)
    abort = threading.Event()
    failed: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(run_command, x, log_dir, abort) for x in lines]
        for job in concurrent.futures.as_completed(jobs):
            name, code = job.result()
            failed = [*failed, name] if code != 0 else failed
            if len(failed) > max_failures and not abort.is_set():
                print(f"giving up after {len(failed)} failures", flush=True)
                abort.set()
    return failed, abort.is_set()


def main() -> None:
    """Run the commands, exiting with an error if any of them failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=0, help="0: from the machine")
    parser.add_argument("--max-failures", type=int, default=sys.maxsize)
    parser.add_argument("--print-workers", action="store_true")
    args = parser.parse_args()
    workers = args.workers or default_workers()
    if args.print_workers:
        print(workers)
        return
    args.log_dir.mkdir(parents=True, exist_ok=True)
    lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
    failed, aborted = run_all(lines, workers, args.log_dir, args.max_failures)
    if failed:
        print(f"Failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(ABORTED if aborted else 1)


if __name__ == "__main__":
    main()
