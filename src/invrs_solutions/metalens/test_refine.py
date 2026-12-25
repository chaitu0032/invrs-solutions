"""Tests of the refinement moves; no simulation is run."""

import imageruler
import numpy as onp
import pytest
from scipy import ndimage

from invrs_solutions.metalens import refine

MIN_PX = 5


def _free() -> onp.ndarray:
    """Return pixels not fixed by the challenge's default layout."""
    free = onp.ones((800, 50), bool)
    free[:, [0, -1]] = False
    free[:150] = free[-150:] = False
    return free


def _smooth(seed: int, shape: tuple[int, ...], sigma: float) -> onp.ndarray:
    noise = onp.random.default_rng(seed).normal(size=shape)
    smooth = ndimage.gaussian_filter(noise, (0,) * (len(shape) - 2) + (sigma, sigma))
    return smooth + smooth[..., ::-1, :]


@pytest.fixture(scope="module")
def raw() -> onp.ndarray:
    """A symmetric binary design with length-scale violations."""
    base = onp.zeros((800, 50), bool)
    base[:, -1] = True
    return onp.where(_free(), _smooth(0, (800, 50), 5.0) > 0, base)


@pytest.fixture(scope="module")
def repaired(raw: onp.ndarray) -> onp.ndarray:
    opened = onp.where(_free(), refine.open_close(raw, MIN_PX, True), raw)
    result = refine.repair(opened, MIN_PX, _free(), _smooth(1, (800, 50), 2.0))
    assert result is not None
    return result


def _check_valid(design: onp.ndarray, raw: onp.ndarray) -> None:
    onp.testing.assert_array_equal(design, design[::-1])
    onp.testing.assert_array_equal(design[~_free()], raw[~_free()])


def test_local_edits_alone_repair(raw: onp.ndarray) -> None:
    result = refine.repair(raw, MIN_PX, _free(), onp.zeros(raw.shape))
    assert result is not None
    assert min(imageruler.minimum_length_scale(result)) >= MIN_PX
    _check_valid(result, raw)


def test_repair_reaches_length_scale(raw: onp.ndarray, repaired: onp.ndarray) -> None:
    assert min(imageruler.minimum_length_scale(raw)) < MIN_PX
    assert min(imageruler.minimum_length_scale(repaired)) >= MIN_PX
    _check_valid(repaired, raw)


@pytest.mark.parametrize("min_px", [0, MIN_PX])
def test_batch_is_valid_and_prediction_is_linear(
    raw: onp.ndarray, repaired: onp.ndarray, min_px: int
) -> None:
    enhancement, jacobian = onp.array([10.0, 11.0, 12.0]), _smooth(2, (3, 800, 50), 2.0)
    before = repaired.copy()
    config = refine.RefineConfig(min_px=min_px)
    batch, predicted, moves = refine.build_batch(
        repaired, enhancement, jacobian, _free(), 16, config
    )
    onp.testing.assert_array_equal(repaired, before)
    _check_valid(batch, raw)
    change = batch.astype(float) - repaired
    expected = enhancement + onp.tensordot(jacobian, change, axes=2)
    onp.testing.assert_allclose(predicted, expected)
    assert moves > 0 and predicted.min() > enhancement.min()
    assert min(imageruler.minimum_length_scale(batch)) >= min_px


def test_search_accepts_only_improvements(
    repaired: onp.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    jacobian = _smooth(3, (3, 800, 50), 2.0)

    def value(solid: onp.ndarray) -> onp.ndarray:
        change = solid.astype(float) - repaired
        linear = onp.tensordot(jacobian, change, axes=2)
        return 10 + linear - 1e-4 * onp.sum(onp.abs(change)) ** 2

    monkeypatch.setattr(refine, "make_evaluators", lambda _: (value, lambda _: jacobian))
    logs = []
    config = refine.RefineConfig(min_px=MIN_PX, batch=8, max_seconds=2.0)
    result = refine.refine(repaired, _free(), config, lambda _, log: logs.append(log))
    accepted = [min(e["enhancement"]) for e in logs[-1] if e["accepted"]]
    assert len(accepted) > 1 and accepted == sorted(accepted)
    assert value(result).min() == pytest.approx(accepted[-1])
    assert min(imageruler.minimum_length_scale(result)) >= MIN_PX
