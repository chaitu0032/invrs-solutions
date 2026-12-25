"""Semi-analytic collected power for bare diamond, to test both solvers against.

    python -m invrs_solutions.photon_extractor.bare_reference --out bare.json

Without a pattern the problem is two half-spaces, so the field of the gym's Gaussian
dipole is a sum of plane waves with Fresnel transmission. There is no Fourier
truncation at the pattern, no absorbing layer and no grid in z; the only numerical
settings are the period and the sampling, and `main` varies both.
"""

import argparse
import json
import pathlib

import numpy as np

WAVELENGTH, INDEX_DIAMOND = 0.637, 2.4102  # Lengths are in micrometres.
SOURCE_DEPTH, SOURCE_FWHM = 0.1, 0.05
MONITOR_HEIGHT, MONITOR_WIDTH = 0.78, 1.5
DIRECTIONS = {"x": (1.0, 0.0, 0.0), "z": (0.0, 0.0, 1.0)}
SETTINGS = ((40.0, 0.05), (80.0, 0.05), (120.0, 0.05), (80.0, 0.025))


def collected_power(dipole: str, period: float, spacing: float) -> float:
    """Return the flux through the window for a dipole of unit moment.

    `period` separates the images that a discrete plane-wave sum implies.
    """
    count = round(period / spacing)
    k_axis = 2 * np.pi * np.fft.fftfreq(count, period / count)
    kx, ky = np.meshgrid(k_axis, k_axis, indexing="ij")
    k0 = 2 * np.pi / WAVELENGTH
    k1, k_parallel = INDEX_DIAMOND * k0, np.hypot(kx, ky)
    kz1 = np.sqrt(k1**2 - k_parallel**2 + 0j)
    kz2 = np.sqrt(k0**2 - k_parallel**2 + 0j)
    safe = np.where(k_parallel == 0, 1.0, k_parallel)
    ux = np.where(k_parallel == 0, 1.0, kx / safe)
    uy = np.where(k_parallel == 0, 0.0, ky / safe)

    jx, jy, jz = DIRECTIONS[dipole]
    sigma = SOURCE_FWHM / (2 * np.sqrt(2 * np.log(2)))
    launched = -k0 / (2 * kz1) * np.exp(-(sigma**2) * k_parallel**2 / 2)
    current_s = -uy * jx + ux * jy
    current_p = (kz1 * (ux * jx + uy * jy) - k_parallel * jz) / k1
    transmit_s = 2 * kz1 / (kz1 + kz2)
    transmit_p = 2 * INDEX_DIAMOND * kz1 / (kz1 + INDEX_DIAMOND**2 * kz2)
    phase = np.exp(1j * (kz1 * SOURCE_DEPTH + kz2 * MONITOR_HEIGHT))
    amplitude_s = launched * current_s * transmit_s * phase
    amplitude_p = launched * current_p * transmit_p * phase

    electric = (
        -uy * amplitude_s + ux * kz2 / k0 * amplitude_p,
        ux * amplitude_s + uy * kz2 / k0 * amplitude_p,
    )
    # H is k x E over k0; a p wave has H along -s, an s wave has H along p.
    magnetic = (
        -ux * kz2 / k0 * amplitude_s - uy * amplitude_p,
        -uy * kz2 / k0 * amplitude_s + ux * amplitude_p,
    )
    ex, ey, hx, hy = (
        np.fft.ifft2(f) * count**2 / period**2 for f in (*electric, *magnetic)
    )
    poynting = np.real(ex * np.conj(hy) - ey * np.conj(hx)) / 2
    edge = np.fft.fftfreq(count, 1 / period)
    # Pixels cut by the window's edge count in part.
    weight = np.clip((MONITOR_WIDTH / 2 - np.abs(edge)) / spacing + 0.5, 0, 1)
    return float(weight @ poynting @ weight * spacing**2)


def main() -> None:
    """Print and save both dipoles' powers and their ratio at several settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    rows = []
    for period, spacing in SETTINGS:
        power = {d: collected_power(d, period, spacing) for d in DIRECTIONS}
        ratio = power["z"] / power["x"]
        rows.append({"period_um": period, "spacing_um": spacing, **power, "z/x": ratio})
        print(rows[-1], flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
