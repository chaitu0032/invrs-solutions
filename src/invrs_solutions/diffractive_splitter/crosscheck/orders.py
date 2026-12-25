"""Diffraction orders from fields on the Yee grid, metrics, and symmetry matching.

Both Meep and fmmax use the time dependence exp(-iwt), so order (m, n) varies as
exp(2 pi i (m x + n y) / period) in both, and arrays are indexed by [m, n] in both.
"""

from collections.abc import Callable

import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck.design import NUM_ORDERS
from invrs_solutions.diffractive_splitter.crosscheck.discretisation import Numerics

SYMMETRY_OPERATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda a: a,
    "flip_x": lambda a: a[::-1, :],
    "flip_y": lambda a: a[:, ::-1],
    "rotate_180": lambda a: a[::-1, ::-1],
    "transpose": lambda a: a.T,
    "transpose_flip_x": lambda a: a.T[::-1, :],
    "transpose_flip_y": lambda a: a.T[:, ::-1],
    "transpose_rotate_180": lambda a: a.T[::-1, ::-1],
}


def order_numbers(size: int) -> np.ndarray:
    """Return the order of each element of a discrete Fourier transform."""
    return np.rint(np.fft.fftfreq(size) * size)


def order_amplitudes(
    samples: np.ndarray, start: tuple[float, float], period: float
) -> np.ndarray:
    """Return the amplitude of every order, in the layout of `np.fft`.

    Args:
        samples: Field on one period, with x on axis 0 and y on axis 1.
        start: Position `(x, y)` of the first sample.
        period: Period of the field.
    """
    m = order_numbers(samples.shape[0])[:, None]
    n = order_numbers(samples.shape[1])[None, :]
    phase = np.exp(-2j * np.pi * (m * start[0] + n * start[1]) / period)
    return np.fft.fft2(samples) / samples.size * phase


def order_powers(
    ex: np.ndarray,
    ey: np.ndarray,
    period: float,
    permittivity: float,
    numerics: Numerics,
) -> np.ndarray:
    """Return the power along z of each order, for waves leaving in one direction.

    This is the flux which the Yee scheme itself conserves: Ez and H follow from Ex and
    Ey by the discrete Maxwell equations, with `K = (2 / h) sin(k h / 2)`. It includes
    both polarisations. As h goes to 0 it becomes the usual factor
    `kz (|Ex|^2 + |Ey|^2 + |Ez|^2)`. Evanescent orders get zero.
    """
    h = numerics.spacing
    k = 2 * np.pi * order_numbers(ex.shape[0]) / period
    kx = (2 / h * np.sin(k * h / 2))[:, None]
    ky = (2 / h * np.sin(k * h / 2))[None, :]
    kz_squared = permittivity * numerics.omega**2 - kx**2 - ky**2
    propagating = kz_squared > 0
    kz = np.sqrt(np.where(propagating, kz_squared, 1.0))
    transverse = kz * (np.abs(ex) ** 2 + np.abs(ey) ** 2)
    longitudinal = np.abs(kx * ex + ky * ey) ** 2 / kz
    stagger = np.sqrt(np.maximum(1 - (kz * h / 2) ** 2, 0.0))
    power = (transverse + longitudinal) * stagger / numerics.omega
    return np.where(propagating, power, 0.0)


def central_orders(array: np.ndarray, count: int = NUM_ORDERS) -> np.ndarray:
    """Return orders `-(count // 2)` to `count // 2` of an array in `np.fft` layout."""
    index = np.arange(count) - count // 2
    return array[np.ix_(index, index)]


def metrics(efficiency: np.ndarray) -> dict[str, float]:
    """Return the gym's metrics of the target orders."""
    total = float(np.sum(efficiency))
    high, low = float(np.max(efficiency)), float(np.min(efficiency))
    error = (high - low) / (high + low) if high + low > 0 else 1.0
    return {
        "total_efficiency": total,
        "uniformity_error": error,
        "eval_metric": total * (1 - error),
    }


def compare(efficiency: np.ndarray, reference: np.ndarray) -> dict[str, object]:
    """Compare with a reference, also after every symmetry operation of the square.

    `identity` must be the best operation; anything else indicates that the axes were
    swapped or reversed. Deviations are relative to the mean reference efficiency.
    """
    scale = float(np.mean(reference))
    rms = {
        name: float(np.sqrt(np.mean((operation(efficiency) - reference) ** 2))) / scale
        for name, operation in SYMMETRY_OPERATIONS.items()
    }
    ours, theirs = metrics(efficiency), metrics(reference)
    return {
        "best_symmetry_operation": min(rms, key=lambda name: rms[name]),
        "relative_rms_by_operation": rms,
        "relative_max_deviation": float(np.max(np.abs(efficiency - reference))) / scale,
        "reference_metrics": theirs,
        "metric_differences": {key: ours[key] - theirs[key] for key in ours},
        "order_differences": (efficiency - reference).tolist(),
    }
