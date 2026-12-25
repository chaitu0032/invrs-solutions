"""Quick tests with known answers. Prints PASS or FAIL, and exits nonzero on failure.

Run with `mpirun -np N python -m mpi4py -m <module>`.
"""

import base64
import cmath
import json
import math
import pathlib
import sys
import tempfile
from collections.abc import Callable

import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck import (
    design,
    discretisation,
    extrapolate,
    fdtd,
    orders,
)
from invrs_solutions.diffractive_splitter.crosscheck.design import Grating

RESOLUTIONS = (25, 50)
FILM_PIXELS = 10
FILM_THICKNESS = 0.7263  # Not a multiple of any grid spacing.
FILM_INDEX = 1.23
BLAZE_PIXELS = 110  # Avoids orders close to grazing.
BLAZE_ORDER = (2, 1)


class Report:
    """Collects the outcome of each check."""

    def __init__(self) -> None:
        """Starts without failures."""
        self.failures = 0

    def check(self, name: str, value: float, expected: float, tol: float) -> None:
        """Print whether `value` is within `tol` of `expected`."""
        passed = abs(value - expected) <= tol
        self.failures += not passed
        print(
            f"{'PASS' if passed else 'FAIL'} {name}: {value:.6f}, "
            f"expected {expected:.6f} +- {tol:.0e}",
            flush=True,
        )


def film_transmission(index: float, thickness: float) -> float:
    """Return the exact transmission from air through a film into silica."""
    first = (1 - index) / (1 + index)
    second = (index - design.INDEX_SILICA) / (index + design.INDEX_SILICA)
    delta = cmath.exp(4j * math.pi * index * thickness / design.WAVELENGTH_UM)
    amplitude = (first + second * delta) / (1 + first * second * delta)
    return 1 - abs(amplitude) ** 2


def discrete_interface_transmission(numerics: discretisation.Numerics) -> float:
    """Return the exact answer of the Yee scheme for a bare interface on the grid.

    The admittance of a medium on the grid is `K cos(k h / 2)`, with
    `K = (2 / h) sin(k h / 2)`.
    """

    def admittance(index: float) -> float:
        k = math.sqrt(float(numerics.permittivity(index))) * numerics.omega
        return k * math.sqrt(1 - (k * numerics.spacing / 2) ** 2)

    air, silica = admittance(design.INDEX_AIR), admittance(design.INDEX_SILICA)
    return 1 - ((silica - air) / (silica + air)) ** 2


def check_file_format(report: Report) -> None:
    """Decodes a file in the format of `core.save_params`, written here by hand."""
    density = np.random.default_rng(0).integers(0, 2, design.GRID_SHAPE)

    def array(values: np.ndarray) -> list:
        encoded = base64.b64encode(values.tobytes()).decode("ascii")
        data = {"shape": values.shape, "dtype": str(values.dtype), "bytes": encoded}
        return ["\x93TYPES.ARRAY", data]

    def custom(name: str, values: np.ndarray) -> list:
        prefix = "\x93TOTYPES.REGISTERED_CUSTOM_TYPE."
        return [f"{prefix}<class 'totypes.types.{name}'>", {"array": array(values)}]

    params = {
        "density": custom("Density2DArray", density.astype(np.float32)),
        "thickness_grating": custom("BoundedArray", np.asarray(0.75, np.float32)),
    }
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "design.json"
        path.write_text(json.dumps(params))
        grating = design.load_design(path)
    solid = grating.index == design.INDEX_SILICA
    report.check("file: wrong pixels", float(np.sum(solid != density)), 0, 0)
    report.check("file: thickness", grating.thickness, 0.75, 1e-7)


def check_order_powers(report: Report) -> None:
    """Checks position phases and the power factor on an oblique plane wave."""
    numerics = discretisation.Numerics(50)
    h, count, period = numerics.spacing, 100, 2.0
    k = 2 * np.pi / period * np.array([2, -1])
    points = np.arange(count) * h

    def wave(start: tuple[float, float]) -> np.ndarray:
        x, y = points[:, None] + start[0], points[None, :] + start[1]
        return np.exp(1j * (k[0] * x + k[1] * y))

    fields = [
        amplitude * orders.order_amplitudes(wave(start), start, period)
        for amplitude, start in ((0.3, (0.01, 0.0)), (0.8, (0.0, 0.01)))
    ]
    power = orders.order_powers(fields[0], fields[1], period, 2.0, numerics)
    kd = 2 / h * np.sin(k * h / 2)
    kz = math.sqrt(2.0 * numerics.omega**2 - kd @ kd)
    ez = -(0.3 * kd[0] + 0.8 * kd[1]) / kz
    flux = (kz * (0.3**2 + 0.8**2) - (0.3 * kd[0] + 0.8 * kd[1]) * ez) / numerics.omega
    expected = flux * math.sqrt(1 - (kz * h / 2) ** 2)
    report.check("orders: power of order (2, -1)", power[2, -1], expected, 1e-9)
    report.check("orders: power elsewhere", power.sum() - power[2, -1], 0, 1e-9)


def _run(grating: Grating, resolution: int, polarization: str = "y") -> dict:
    """Return one simulation with the default settings."""
    settings = fdtd.Settings(resolution=resolution)
    return fdtd.simulate(grating, polarization, settings)


def _extrapolated_total(runs: list[dict]) -> float:
    """Return the total transmission extrapolated to zero spacing."""
    values = [np.asarray(run["transmission_all_orders"]) for run in runs]
    return float(extrapolate.richardson(values[0], values[1], RESOLUTIONS))


def check_interface(report: Report) -> None:
    """Tests a bare interface against the discrete and the exact Fresnel formula."""
    shape = (FILM_PIXELS, FILM_PIXELS)
    grating = Grating(np.full(shape, design.INDEX_SILICA), FILM_THICKNESS)
    runs = []
    for resolution in RESOLUTIONS:
        run = _run(grating, resolution)
        numerics = discretisation.Numerics(resolution)
        exact = discrete_interface_transmission(numerics)
        zeroth = run["order_efficiencies"][3][3]
        report.check(
            f"interface: order 0, grid theory, {resolution}", zeroth, exact, 2e-4
        )
        report.check(f"interface: energy, {resolution}", run["energy_balance"], 1, 5e-4)
        runs.append(run)
    ratio = (design.INDEX_SILICA - 1) / (design.INDEX_SILICA + 1)
    total = _extrapolated_total(runs)
    report.check("interface: extrapolated", total, 1 - ratio**2, 5e-4)


def check_film(report: Report) -> None:
    """Tests a film whose upper side does not match the grid."""
    shape = (FILM_PIXELS, FILM_PIXELS)
    grating = Grating(np.full(shape, FILM_INDEX), FILM_THICKNESS)
    runs = [_run(grating, resolution, "x") for resolution in RESOLUTIONS]
    exact = film_transmission(FILM_INDEX, FILM_THICKNESS)
    report.check("film: extrapolated", _extrapolated_total(runs), exact, 1.5e-3)
    report.check("film: energy", runs[-1]["energy_balance"], 1, 5e-4)


def blazed_grating() -> Grating:
    """Return a graded grating which deflects most light into `BLAZE_ORDER`.

    The delay grows by a full wave along the direction of deflection. No reflection or
    transposition maps this order to itself, so that the test detects each of them.
    """
    position = (np.arange(BLAZE_PIXELS) + 0.5) / BLAZE_PIXELS
    delay = BLAZE_ORDER[0] * position[:, None] + BLAZE_ORDER[1] * position[None, :]
    contrast = design.INDEX_SILICA - design.INDEX_AIR
    index = design.INDEX_AIR + contrast * np.mod(delay, 1.0)
    return Grating(index, design.WAVELENGTH_UM / contrast)


def check_blaze(report: Report) -> None:
    """Tests energy conservation and the orientation of the axes with a grating."""
    grating = blazed_grating()
    run = _run(grating, RESOLUTIONS[0], "y")
    swapped = _run(Grating(grating.index.T, grating.thickness), RESOLUTIONS[0], "x")
    efficiency = np.asarray(run["order_efficiencies"])
    print(np.array2string(100 * efficiency, precision=2, suppress_small=True))
    strongest = np.unravel_index(np.argmax(efficiency), efficiency.shape)
    for axis, name in enumerate("xy"):
        found = float(strongest[axis]) - design.NUM_ORDERS // 2
        report.check(f"blaze: strongest order, {name}", found, BLAZE_ORDER[axis], 0)
    expected = np.zeros_like(efficiency)
    expected[BLAZE_ORDER[0] + 3, BLAZE_ORDER[1] + 3] = efficiency.max()
    best = orders.compare(efficiency, expected)["best_symmetry_operation"]
    report.check(f"blaze: best operation is {best}", float(best == "identity"), 1, 0)
    report.check("blaze: energy", run["energy_balance"], 1, 5e-3)
    difference = np.asarray(swapped["order_efficiencies"]).T - efficiency
    largest = float(np.max(np.abs(difference)))
    report.check("blaze: x and y swapped, largest difference", largest, 0, 1e-4)


def main() -> None:
    """Runs all checks, the cheap ones first."""
    report = Report()
    checks: tuple[Callable[[Report], None], ...] = (
        check_file_format,
        check_order_powers,
        check_interface,
        check_film,
        check_blaze,
    )
    for check in checks:
        print(f"##### {check.__name__}", flush=True)
        check(report)
    print("SELF-TEST", "FAILED" if report.failures else "PASSED", flush=True)
    sys.exit(1 if report.failures else 0)


if __name__ == "__main__":
    main()
