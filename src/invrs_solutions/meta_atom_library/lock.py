"""Machine-wide lock ensuring that only one simulation process runs at a time.

Jobs that own a whole rented machine can opt out by setting `MAL_PARALLEL=1`.
"""

import contextlib
import fcntl
import os
import pathlib
import tempfile
from collections.abc import Iterator

LOCK_PATH = pathlib.Path(tempfile.gettempdir()) / "invrs_meta_atom_library.lock"
HOLD_PATH = LOCK_PATH.with_suffix(".hold")


@contextlib.contextmanager
def simulation_lock(path: pathlib.Path = LOCK_PATH) -> Iterator[None]:
    """Block until the simulation lock is held, and release it on exit.

    Raises:
        RuntimeError: If local compute is on hold, i.e. `HOLD_PATH` exists.
    """
    if os.environ.get("MAL_PARALLEL") == "1":
        yield
        return
    with open(path, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if HOLD_PATH.exists():
            raise RuntimeError(f"Local compute is on hold, see {HOLD_PATH}.")
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
