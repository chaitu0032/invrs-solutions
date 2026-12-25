"""A lock ensuring that one simulation process runs at a time in this checkout."""

import contextlib
import fcntl
from collections.abc import Iterator
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parents[2] / ".simulation.lock"
STOP_NAME = ".simulation.stop"  # While this file exists beside the lock, nothing may start.


class SimulationsStoppedError(RuntimeError):
    """Raised when simulations are not allowed in this checkout for now."""


@contextlib.contextmanager
def simulation_lock(path: Path = LOCK_PATH) -> Iterator[None]:
    """Wait for, then hold, the simulation lock. It is released if the process dies.

    Raises `SimulationsStoppedError` if the stop file exists, even if it is created
    while waiting.
    """
    stop = path.with_name(STOP_NAME)
    _raise_if_stopped(stop)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Waiting for another simulation process to finish...", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        _raise_if_stopped(stop)
        yield


def _raise_if_stopped(stop: Path) -> None:
    if stop.exists():
        raise SimulationsStoppedError(f"Local simulations are stopped; {stop} exists.")
