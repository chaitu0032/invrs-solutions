"""Keeps local simulations to one process at a time and inside a memory limit."""

import contextlib
import fcntl
import os
import pathlib
import resource
import sys
import tempfile
from collections.abc import Iterator

LOCK_PATH = pathlib.Path(
    os.environ.get(
        "PHOTON_EXTRACTOR_LOCK",
        str(pathlib.Path(tempfile.gettempdir()) / "photon_extractor.lock"),
    )
)
MAX_RSS_GB = float(os.environ.get("PHOTON_EXTRACTOR_MAX_RSS_GB", "1.9"))


@contextlib.contextmanager
def simulation_slot() -> Iterator[None]:
    """Block until this process holds the only simulation slot."""
    with LOCK_PATH.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def require_memory(needed_gb: float, purpose: str) -> None:
    """Raise unless this machine has at least `needed_gb` of physical memory."""
    total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    if total_gb < needed_gb:
        raise MemoryError(
            f"{purpose} needs a machine with {needed_gb:g} GB of memory; "
            f"this one has {total_gb:.0f} GB."
        )


def peak_rss_gb() -> float:
    """Return this process's peak resident memory in GiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


def memory_exceeded() -> bool:
    """Return whether peak memory has passed the configured limit."""
    return peak_rss_gb() > MAX_RSS_GB
