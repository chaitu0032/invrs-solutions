"""Tests of the sweep driver that need no simulation."""

import pathlib
import time

import pytest

from invrs_solutions.metalens import sweep


def test_every_run_is_capped_to_one_thread() -> None:
    """Uncapped pools exhausted the thread limit of a shared machine once."""
    for device in ("cpu", "gpu"):
        environment = sweep.child_environment(device)
        assert environment["NPROC"] == environment["OMP_NUM_THREADS"] == "1"


def test_device_selects_the_platform() -> None:
    """GPU runs share memory and must not silently fall back to the CPU."""
    gpu = sweep.child_environment("gpu")
    assert sweep.child_environment("cpu")["JAX_PLATFORMS"] == "cpu"
    assert gpu["JAX_PLATFORMS"].startswith("cuda")
    assert gpu["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_run_table_covers_each_method() -> None:
    """The sweep compares optimisers, losses and parameterisations over seeds."""
    names = sweep.run_table(8, sweep.FULL_STEPS)
    assert len(names) == 46
    assert {name.rsplit("_s", 1)[1] for name in names} == {str(seed) for seed in range(8)}


def test_launch_skips_finished_and_late_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarting repeats nothing, and nothing starts after the deadline."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("A process was started.")

    monkeypatch.setattr(sweep.subprocess, "run", fail)
    (tmp_path / "old.done").touch()
    assert sweep.launch("optimize", "", tmp_path / "old", time.time() + 100)
    assert not sweep.launch("optimize", "", tmp_path / "new", time.time() + 1)
