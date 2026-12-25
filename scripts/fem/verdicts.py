"""What counts as agreement, fixed before any converged result was seen.

Expected differences. The official solver has a second-order error on its 10 nm grid: in
silicon, `(k d)^2 / 24` is 0.12 %, so its spectra should be shifted by up to about 1.6 nm.
On the slopes of these designs that moves the main powers by a few thousandths. It also
averages Ez over two pixels at the monitor, which mixes about 0.0014 of the incoming
amplitude into the reflection (about -57 dB alone), enough to move a reflection of -40 dB
by a dB or more. Reflections below -30 dB may therefore differ by several dB.

Undermining differences. Main powers that differ by more than `UNDERMINING_POWER`, a
reflection that rises above the challenge's limit, or a finite-element window distance at
or below the record, for either outline.
"""

import dataclasses

import numpy as np

EXPECTED_POWER = 0.005
UNDERMINING_POWER = 0.015
MAX_NUMERICAL_ERROR = 0.001  # Largest change in any power between the two finest levels.
WEAK_DB = -30.0
WEAK_FLOOR = 1e-4  # Weak powers are compared with at least -40 dB; below that is noise.
MAX_WEAK_RISE_DB = 6.0


@dataclasses.dataclass(frozen=True)
class Limits:
    """Trust limits; the coarse smoke level is allowed larger errors."""

    transmission_error: float
    reflection: float
    launch_error: float
    net_outflow: float
    excess_power: float
    residual: float = 1e-8


SMOKE = Limits(5e-3, 1e-4, 1e-2, 1e-2, 5e-3)
CONVERGED = Limits(5e-4, 1e-5, 5e-3, 1e-3, 5e-4)


@dataclasses.dataclass(frozen=True)
class Check:
    name: str
    value: float
    limit: float

    @property
    def passed(self) -> bool:
        return bool(np.isfinite(self.value) and abs(self.value) <= self.limit)


def decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(power, 1e-12))


def judge(
    *,
    official: np.ndarray,
    fem: np.ndarray,
    numerical_error: float,
    trusted: bool,
    fem_metric: float,
    record: float | None,
) -> tuple[str, str]:
    """Return a verdict, one of agrees, mixed, undermines or untrusted, and the reasons."""
    if not trusted or not numerical_error <= MAX_NUMERICAL_ERROR:
        return "untrusted", f"checks failed or not converged (last change {numerical_error:.1e})"
    main = np.maximum(official, fem) > 10 ** (WEAK_DB / 10)
    main_change = float(np.max(np.abs(fem - official), where=main, initial=0.0))
    weak_rise = float(
        np.max(decibels(fem) - decibels(np.maximum(official, WEAK_FLOOR)), where=~main, initial=0.0)
    )
    threshold = 0.0 if record is None else max(record, 0.0)
    reasons = [f"largest main power change {main_change:.4f}"]
    if fem_metric <= threshold:
        reasons.append(f"cross-check distance {fem_metric:.4f} is not above {threshold:.4f}")
        return "undermines", "; ".join(reasons)
    if main_change > UNDERMINING_POWER:
        return "undermines", "; ".join(reasons)
    if weak_rise > MAX_WEAK_RISE_DB:
        reasons.append(f"a weak power is {weak_rise:.1f} dB higher")
    if main_change > EXPECTED_POWER or len(reasons) > 1:
        return "mixed", "; ".join(reasons)
    return "agrees", "; ".join(reasons)
