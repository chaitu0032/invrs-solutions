"""Shared fixtures. Tests simulate, so the session holds the simulation lock."""

import pytest

from invrs_solutions import locking


@pytest.fixture(scope="session", autouse=True)
def _simulation_lock():
    with locking.simulation_lock():
        yield
