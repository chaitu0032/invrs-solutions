"""Solve the invrs-gym ceviche challenges with the modified Born series.

These challenges have their electric field normal to the plane, so the scalar form is exact.
Geometry, ports, wavelengths and the metric come from the unmodified challenge. The powers
computed here are a cross-check; official scores come only from the challenge's own solver.

Two discretisations are available. `spectral` is the solver's own, with modes, sources and
monitors of the continuous problem. `finite_difference` uses the five-point Laplacian, source,
modes and monitors of the official solver, so only the absorbing border differs from it.
"""

import dataclasses
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym import challenges
from invrs_gym.challenges.ceviche.challenge import CevicheResponse
from scipy import fft

from invrs_solutions.born_series import media, slab, solver

BORDER_UM = 2.5
ABSORPTION = 8.0  # Weaker borders reflect the guided mode, which decays as 1 / index.
RAMP = 2.0
SOURCE_SHIFT_UM = 0.15  # Moves the spectral source away from the monitor of its port.
SOURCE_WIDTH_UM = 0.03  # Standard deviation along the waveguide.


@dataclasses.dataclass(frozen=True)
class Port:
    """A port in pixels of the challenge. `sign` points into the device along `axis`."""

    axis: int
    sign: int
    plane: int
    monitor: int
    aperture: tuple[int, int]
    core: tuple[int, int]
    order: int


@dataclasses.dataclass(frozen=True)
class Device:
    """A challenge and one design, in the challenge's own pixels."""

    challenge: Any
    solid: onp.ndarray
    ports: tuple[Port, ...]
    pixel: float
    eps: tuple[float, float]  # Core and cladding.
    wavelengths: tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class Discretisation:
    """A device on a computational grid with absorbing borders."""

    device: Device
    grid: solver.Grid
    oversample: int
    border: tuple[int, int]  # Pixels added before the domain of the challenge.
    solid: onp.ndarray
    loss: onp.ndarray
    derivative: str

    @property
    def eps(self) -> onp.ndarray:
        """Return the complex permittivity."""
        core, cladding = self.device.eps
        return cladding + (core - cladding) * self.solid + 1j * self.loss


def load_design(path: pathlib.Path) -> onp.ndarray:
    """Return a design saved as `npz` by our runs or as `csv` by the leaderboard.

    Densities between 0 and 1 are allowed, because some published designs have grey edges.
    """
    if path.suffix == ".npz":
        with onp.load(path) as data:
            design = onp.asarray(data["leaf_0"], dtype=float)
    else:
        design = onp.loadtxt(path, delimiter=",")
    if not ((design >= 0) & (design <= 1)).all():
        raise ValueError(f"{path} has densities outside 0 to 1.")
    return design


def make_device(challenge_name: str, design: onp.ndarray) -> Device:
    """Return the device of the unmodified challenge `challenge_name`."""
    challenge: Any = challenges.BY_NAME[challenge_name]()  # type: ignore[operator]
    model = challenge.component.ceviche_model
    if design.shape != tuple(model.design_variable_shape):
        raise ValueError(f"Design is {design.shape}, expected {model.design_variable_shape}.")
    background = onp.asarray(model.density_bg) > 0.5
    return Device(
        challenge=challenge,
        solid=onp.asarray(model.density(design)),
        ports=tuple(_port(port, background) for port in model.ports),
        pixel=float(model.dl) * 1e6,
        eps=(float(model.slab_permittivity), float(model.cladding_permittivity)),
        wavelengths=tuple(float(w) / 1e3 for w in model.output_wavelengths),
    )


def _port(port: Any, background: onp.ndarray) -> Port:
    axis = 0 if port.dir.is_along_x else 1
    along, across = (port.x, port.y) if axis == 0 else (port.y, port.x)
    low, high = across - port.width // 2, across + port.width // 2
    inside = onp.flatnonzero(background[port.coords()])
    return Port(
        axis=axis, sign=int(port.dir.sign), plane=int(along),
        monitor=int(along + port.signed_offset()), aperture=(int(low), int(high)),
        core=(int(low + inside[0]), int(low + inside[-1] + 1)), order=int(port.order),
    )


def discretise(
    device: Device, oversample: int = 1, derivative: str = solver.SPECTRAL,
    border_um: float = BORDER_UM,
) -> Discretisation:
    """Return the device on a grid of `oversample` points per pixel and axis."""
    pads = []
    for size in device.solid.shape:
        total = size + 2 * round(border_um / device.pixel)
        while fft.next_fast_len(total) != total:
            total += 1
        pads.append(((total - size) // 2, total - size - (total - size) // 2))
    # Repeating the edge continues the waveguides through the absorber.
    solid = onp.pad(device.solid, pads, mode="edge")
    solid = onp.kron(solid, onp.ones((oversample, oversample)))
    border = tuple(min(pad) * oversample for pad in pads)
    return Discretisation(
        device=device,
        grid=solver.Grid(solid.shape, device.pixel / oversample),
        oversample=oversample,
        border=(pads[0][0], pads[1][0]),
        solid=solid,
        loss=media.absorber(solid.shape, border, ABSORPTION, RAMP),
        derivative=derivative,
    )


def _outer(axis: int, along: onp.ndarray, across: onp.ndarray) -> onp.ndarray:
    return onp.outer(along, across) if axis == 0 else onp.outer(across, along)


def _mode(disc: Discretisation, port: Port, k0: float) -> tuple[slab.Mode, slice]:
    """Return the mode over the aperture of a port, and the points that the aperture covers."""
    shift = disc.border[1 - port.axis]
    window = slice(*((edge + shift) * disc.oversample for edge in port.aperture))
    if disc.derivative == solver.FINITE_DIFFERENCE:
        inside = onp.arange(*port.aperture)
        in_core = (inside >= port.core[0]) & (inside < port.core[1])
        profile = onp.where(in_core, *disc.device.eps)
        return slab.finite_difference(profile, disc.grid.spacing, k0, port.order), window
    points = (onp.arange(window.start, window.stop) + 0.5) * disc.grid.spacing
    core = tuple((edge + shift) * disc.device.pixel for edge in port.core)
    return slab.exact(points, core, disc.device.eps, k0, port.order), window


def source(disc: Discretisation, k0: float) -> onp.ndarray:
    """Return a source at port 1 that launches its mode both ways along the waveguide."""
    port = disc.device.ports[0]
    size = disc.grid.shape[port.axis]
    plane = port.plane + disc.border[port.axis]
    if disc.derivative == solver.FINITE_DIFFERENCE:
        mode, window = _mode(disc, port, k0)
        across = onp.zeros(disc.grid.shape[1 - port.axis])
        across[window] = mode.profile
        return _outer(port.axis, onp.arange(size) == plane, across)
    # A smooth sheet avoids ringing. It is separable, so it still launches a pure mode.
    points = (onp.arange(size) + 0.5) * disc.grid.spacing
    centre = (plane + 0.5) * disc.device.pixel - port.sign * SOURCE_SHIFT_UM
    along = onp.exp(-0.5 * ((points - centre) / SOURCE_WIDTH_UM) ** 2)
    shift = disc.border[1 - port.axis]
    core = tuple((edge + shift) * disc.device.pixel for edge in port.core)
    points = (onp.arange(disc.grid.shape[1 - port.axis]) + 0.5) * disc.grid.spacing
    return _outer(
        port.axis, along, slab.exact(points, core, disc.device.eps, k0, port.order).profile
    )


def _plane_weights(disc: Discretisation, port: Port) -> tuple[onp.ndarray, onp.ndarray]:
    """Return weights along the port axis that give the field and its slope at the monitor."""
    size, spacing = disc.grid.shape[port.axis], disc.grid.spacing
    plane = port.monitor + disc.border[port.axis]
    if disc.derivative == solver.FINITE_DIFFERENCE:
        # The official solver averages two points of E, between which H is sampled.
        index = onp.arange(size)
        before, after = (index == plane - 1) * 1.0, (index == plane) * 1.0
        return (before + after) / 2, (after - before) / spacing
    k = 2 * onp.pi * onp.fft.fftfreq(size, spacing)
    # The Nyquist frequency, present for even sizes, has no value between the points.
    k = k[onp.abs(k) < onp.pi / spacing * (1 - 1e-9)]
    points = (onp.arange(size) + 0.5) * spacing
    phase = onp.exp(1j * k[:, None] * (plane * disc.device.pixel - points)) / size
    return phase.sum(0).real, (1j * k[:, None] * phase).sum(0).real


def port_functionals(disc: Discretisation, k0: float) -> tuple[onp.ndarray, onp.ndarray]:
    """Return weights giving the mode amplitudes that enter and leave the device.

    Both arrays have shape `(ports, *grid.shape)`. Amplitudes are the sum of weights times the
    field, scaled so that their squared magnitudes are powers in a common unit.
    """
    entering, leaving = [], []
    for port in disc.device.ports:
        mode, window = _mode(disc, port, k0)
        across = onp.zeros(disc.grid.shape[1 - port.axis])
        across[window] = mode.profile / onp.linalg.norm(mode.profile) * onp.sqrt(mode.beta)
        value, slope = _plane_weights(disc, port)
        forward = port.sign * slope / (1j * mode.beta)
        entering.append(_outer(port.axis, (value + forward) / 2, across))
        leaving.append(_outer(port.axis, (value - forward) / 2, across))
    return onp.stack(entering), onp.stack(leaving)


def prepare(
    disc: Discretisation, wavelength: float, slack: float = 1.0, dtype: Any = jnp.complex128
) -> tuple[solver.System, jax.Array]:
    """Return the system and the source at one wavelength in micrometres."""
    k0 = 2 * onp.pi / wavelength
    eps = jnp.asarray(disc.eps, dtype)
    system = solver.make_system(disc.grid, k0, eps, derivative=disc.derivative, slack=slack)
    return system, jnp.asarray(source(disc, k0), dtype)


def port_powers(disc: Discretisation, wavelength: float, field: jax.Array) -> jax.Array:
    """Return the power leaving each port over the incident power."""
    weights = port_functionals(disc, 2 * onp.pi / wavelength)
    entering, leaving = (jnp.asarray(w, field.dtype) for w in weights)
    amplitudes = jnp.sum(leaving * field, axis=(1, 2)) / jnp.sum(entering[0] * field)
    return jnp.abs(amplitudes) ** 2


def solve_wavelength(
    disc: Discretisation, wavelength: float, method: str = solver.GMRES, slack: float = 1.0,
    tolerance: float = 1e-8, dtype: Any = jnp.complex128,
) -> tuple[solver.Solution, jax.Array]:
    """Return the solution and the power leaving each port over the incident power."""
    system, drive = prepare(disc, wavelength, slack, dtype)
    solution = solver.solve(system, drive, method=method, tolerance=tolerance)
    return solution, port_powers(disc, wavelength, solution.field)


def eval_metric(device: Device, powers: onp.ndarray) -> float:
    """Apply the challenge's own metric to powers of shape `(wavelengths, ports)`."""
    response = CevicheResponse(
        s_parameters=jnp.sqrt(jnp.asarray(powers))[:, None, :],
        wavelengths_nm=jnp.asarray(device.wavelengths) * 1e3,
        excite_port_idxs=jnp.asarray([0]),
    )
    return float(device.challenge.eval_metric(response))
