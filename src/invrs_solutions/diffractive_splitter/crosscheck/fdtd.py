"""Meep simulations of a grating. Written against the source code of Meep 1.36.

Every process of an MPI run must call these functions, since they are collective.
"""

import dataclasses
import time
from typing import Any

import meep as mp
import numpy as np

from invrs_solutions.diffractive_splitter.crosscheck import orders
from invrs_solutions.diffractive_splitter.crosscheck.design import (
    INDEX_AIR,
    INDEX_SILICA,
    PIXEL_UM,
    Grating,
)
from invrs_solutions.diffractive_splitter.crosscheck.discretisation import (
    COURANT,
    Layout,
    Numerics,
    Slab,
    make_layout,
    make_slabs,
)

COMPONENTS = {"x": mp.Ex, "y": mp.Ey}
REFERENCE_PIXELS = 10  # Width of the empty cell which measures the incident wave.
RELATIVE_BANDWIDTH = 0.3
# Orders near grazing cross the absorber slowly, so it must be much stronger than usual:
# the reflected power at an angle a is about R ** cos(a), and cos(a) can be 0.08 here.
PML_REFLECTION = 1e-40
# Real stretching shortens the tails of evanescent orders close to their cutoff.
PML_STRETCH = 2.0
MARGIN = 4  # Periodic padding of the pattern, in units of h / 2.
PROGRESS_SECONDS = 120


@dataclasses.dataclass(frozen=True)
class Settings:
    """Numerical settings; times are in units of micron / c.

    The run stops once no target order changed by more than `tolerance`, relative to
    their mean, and nor did the energy balance, in two consecutive intervals. Orders
    near cutoff decay slowly and radiate little per interval, hence `min_time`.
    """

    resolution: int
    corrected: bool = True
    pml_cells: int = 30
    pad_cells: int = 12
    interval: float = 20.0
    min_time: float = 120.0
    max_time: float = 400.0
    tolerance: float = 5e-4


def _slab_block(slab: Slab, bottom: float, numerics: Numerics) -> mp.Block:
    """Return a block whose material grid has its nodes exactly on the field points."""
    h = numerics.spacing
    silica = float(numerics.permittivity(INDEX_SILICA))
    air = float(numerics.permittivity(INDEX_AIR))
    weights = np.clip((slab.permittivity - air) / (silica - air), 0.0, 1.0)
    weights = np.pad(weights, MARGIN, mode="wrap")
    count = weights.shape[0]
    grid = mp.MaterialGrid(
        mp.Vector3(count, count, 1),
        mp.Medium(epsilon=air),
        mp.Medium(epsilon=silica),
        weights=weights,
        do_averaging=False,
    )
    # Node i of a material grid lies at the fraction (i + 1/2) / count of its block.
    return mp.Block(
        size=mp.Vector3(count * h / 2, count * h / 2, slab.high - slab.low),
        center=mp.Vector3(-h / 4, -h / 4, bottom + (slab.low + slab.high) / 2),
        material=grid,
    )


def _geometry(grating: Grating, layout: Layout, numerics: Numerics) -> list[mp.Block]:
    """Return the grating slabs and the silica above them."""
    slabs = make_slabs(grating, numerics)
    low = layout.grating + slabs[-1].high
    high = layout.cell / 2 + 1.0
    silica = mp.Block(
        size=mp.Vector3(mp.inf, mp.inf, high - low),
        center=mp.Vector3(0, 0, (low + high) / 2),
        material=mp.Medium(epsilon=float(numerics.permittivity(INDEX_SILICA))),
    )
    return [silica, *(_slab_block(slab, layout.grating, numerics) for slab in slabs)]


def _make_simulation(
    period: float,
    geometry: list[mp.Block],
    layout: Layout,
    numerics: Numerics,
    polarization: str,
) -> mp.Simulation:
    """Return a laterally periodic cell with a plane wave source in the air."""
    frequency = numerics.frequency
    source = mp.Source(
        mp.GaussianSource(frequency, fwidth=RELATIVE_BANDWIDTH * frequency),
        component=COMPONENTS[polarization],
        center=mp.Vector3(0, 0, layout.source),
        size=mp.Vector3(period, period, 0),
    )
    absorber = mp.PML(
        layout.pml,
        direction=mp.Z,
        R_asymptotic=PML_REFLECTION,
        mean_stretch=PML_STRETCH,
    )
    return mp.Simulation(
        cell_size=mp.Vector3(period, period, layout.cell),
        resolution=numerics.resolution,
        Courant=COURANT,
        geometry=geometry,
        sources=[source],
        boundary_layers=[absorber],
        k_point=mp.Vector3(),  # Periodic, with real fields.
        eps_averaging=False,  # The permittivity is averaged in `discretisation`.
        ensure_periodicity=False,  # The blocks extend beyond the cell instead.
        progress_interval=PROGRESS_SECONDS,
    )


def _add_monitor(
    sim: mp.Simulation, period: float, height: float, numerics: Numerics
) -> Any:
    """Record Ex and Ey, at their own Yee points, on an integer plane.

    The region ends a quarter cell inside the unit cell, so that rounding errors cannot
    change the number of recorded points.
    """
    size = period - numerics.spacing / 2
    return sim.add_dft_fields(
        [mp.Ex, mp.Ey],
        numerics.frequency,
        0,
        1,
        center=mp.Vector3(0, 0, height),
        size=mp.Vector3(size, size, 0),
        yee_grid=True,
        decimation_factor=1,
    )


def _read_monitor(
    sim: mp.Simulation, monitor: Any, period: float, numerics: Numerics
) -> dict[str, np.ndarray]:
    """Return the order amplitudes of Ex and Ey."""
    h = numerics.spacing
    count = round(period / h)
    amplitudes = {}
    for name, component in COMPONENTS.items():
        # A component is offset by h / 2 along its own direction. Meep also returns the
        # points which bracket the region, i.e. one or two more than a period has.
        offset = (name == "x", name == "y")
        shape = tuple(count + 1 + int(half) for half in offset)
        samples = np.asarray(sim.get_dft_array(monitor, component, 0))
        if samples.shape != shape:
            raise RuntimeError(f"E{name} has shape {samples.shape}, expected {shape}")
        start = tuple(-period / 2 - half * h / 2 for half in offset)
        amplitudes[name] = orders.order_amplitudes(
            samples[:count, :count], (start[0], start[1]), period
        )
    return amplitudes


def _incident_amplitude(
    layout: Layout, numerics: Numerics, polarization: str
) -> tuple[complex, float]:
    """Return amplitude and power of the incident wave, from a run in empty space."""
    period = REFERENCE_PIXELS * PIXEL_UM
    sim = _make_simulation(period, [], layout, numerics, polarization)
    monitor = _add_monitor(sim, period, layout.reflection, numerics)
    sim.run(until_after_sources=4 * layout.cell)
    fields = _read_monitor(sim, monitor, period, numerics)
    sim.reset_meep()
    air = float(numerics.permittivity(INDEX_AIR))
    power = orders.order_powers(fields["x"], fields["y"], period, air, numerics)
    amplitude = complex(fields[polarization][0, 0])
    stray = sum(np.sum(np.abs(f) ** 2) for f in fields.values()) - abs(amplitude) ** 2
    if not stray < 1e-12 * abs(amplitude) ** 2:
        raise RuntimeError("The incident wave is not a pure plane wave")
    return amplitude, float(power[0, 0])


@dataclasses.dataclass(frozen=True)
class _Snapshot:
    """Efficiencies of all orders at one time, in the layout of `np.fft`."""

    time: float
    transmission: np.ndarray
    reflection: np.ndarray

    @property
    def target(self) -> np.ndarray:
        """Return the efficiencies of the target orders."""
        return orders.central_orders(self.transmission)

    @property
    def balance(self) -> float:
        """Return the sum of all efficiencies, which should be one."""
        return float(np.sum(self.transmission) + np.sum(self.reflection))

    def summary(self) -> dict[str, float]:
        """Return the scalars worth plotting against time."""
        scalars = {"time": self.time, "energy_balance": self.balance}
        return {**scalars, **orders.metrics(self.target)}


def _change(new: _Snapshot, old: _Snapshot) -> float:
    """Return the largest relevant change between two times."""
    scale = max(float(np.mean(new.target)), 1e-12)
    largest = float(np.max(np.abs(new.target - old.target))) / scale
    return max(largest, abs(new.balance - old.balance))


def _run_until_converged(
    sim: mp.Simulation, take: Any, settings: Settings
) -> tuple[list[_Snapshot], bool]:
    """Advance the simulation, and return all snapshots and whether it converged."""
    sim.run(until_after_sources=0)
    snapshots = [take()]
    quiet = 0
    while sim.meep_time() < settings.max_time:
        sim.run(until=settings.interval)
        snapshots.append(take())
        change = _change(snapshots[-1], snapshots[-2])
        print(f"change {change:.2e}  {snapshots[-1].summary()}", flush=True)
        quiet = quiet + 1 if change < settings.tolerance else 0
        # The same decision on every process, whatever their rounding errors.
        done = quiet >= 2 and sim.meep_time() >= settings.min_time
        if mp.max_to_all(0.0 if done else 1.0) == 0.0:
            return snapshots, True
    return snapshots, False


def simulate(grating: Grating, polarization: str, settings: Settings) -> dict[str, Any]:
    """Return the diffraction efficiencies for light incident from air along z.

    Args:
        grating: The structure.
        polarization: Direction, `x` or `y`, of the incident electric field.
        settings: The numerical settings.
    """
    start = time.time()
    numerics = Numerics(settings.resolution, settings.corrected)
    layout = make_layout(grating.thickness, settings.pml_cells, settings.pad_cells)
    incident, incident_power = _incident_amplitude(layout, numerics, polarization)

    period = grating.period
    geometry = _geometry(grating, layout, numerics)
    sim = _make_simulation(period, geometry, layout, numerics, polarization)
    below = _add_monitor(sim, period, layout.reflection, numerics)
    above = _add_monitor(sim, period, layout.transmission, numerics)
    air = float(numerics.permittivity(INDEX_AIR))
    silica = float(numerics.permittivity(INDEX_SILICA))

    def take() -> _Snapshot:
        total = _read_monitor(sim, below, period, numerics)
        shift = np.zeros_like(total[polarization])
        shift[0, 0] = incident
        reflected = {**total, polarization: total[polarization] - shift}
        passed = _read_monitor(sim, above, period, numerics)
        powers = [
            orders.order_powers(field["x"], field["y"], period, epsilon, numerics)
            for field, epsilon in ((passed, silica), (reflected, air))
        ]
        scaled = [power / incident_power for power in powers]
        return _Snapshot(sim.meep_time(), scaled[0], scaled[1])

    snapshots, converged = _run_until_converged(sim, take, settings)
    sim.reset_meep()
    last = snapshots[-1]
    late = [s for s in snapshots if s.time >= last.time / 2]
    final = orders.metrics(last.target)
    late_change = {
        key: max(abs(orders.metrics(s.target)[key] - final[key]) for s in late)
        for key in final
    }
    lateral = round(period * settings.resolution)
    return {
        "polarization": polarization,
        **dataclasses.asdict(settings),
        **final,
        "order_efficiencies": last.target.tolist(),
        "transmission_all_orders": float(np.sum(last.transmission)),
        "reflection_all_orders": float(np.sum(last.reflection)),
        "energy_balance": last.balance,
        "converged": converged,
        "late_change": late_change,
        "history": [snapshot.summary() for snapshot in snapshots],
        "grid": [lateral, lateral, round(layout.cell * settings.resolution)],
        "solver_frequency": numerics.frequency,
        "solver_permittivity_silica": silica,
        "processes": mp.count_processors(),
        "seconds": time.time() - start,
    }
