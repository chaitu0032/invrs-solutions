"""The physical problem of a ceviche challenge, read from the challenge's own model.

Lengths are in pixels of the official grid unless a name ends in `_um`. Pixel `i` covers
`[i, i + 1)`. The official solver samples Ez at pixel centres, `i + 0.5`, and Ez averaged
over two pixels and the magnetic field at pixel edges, so its source plane is at
`port.x + 0.5` and its monitor plane is at `port.x + signed_offset`.
"""

import csv
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from invrs_solutions import challenges

NM_PER_UM = 1e3
M_PER_UM = 1e-6


@dataclasses.dataclass(frozen=True)
class Port:
    """A port plane. `axis` is the propagation axis; `sign` points into the device."""

    axis: int
    sign: int
    source: float
    monitor: float
    aperture: tuple[float, float]
    core: tuple[float, float]
    order: int


@dataclasses.dataclass(frozen=True)
class Problem:
    """A device: `solid` covers the official domain, including its absorbing layer."""

    challenge_name: str
    challenge: Any
    solid: np.ndarray
    ports: tuple[Port, ...]
    pml: int
    pixel_um: float
    eps_clad: float
    eps_core: float
    wavelengths_nm: tuple[float, ...]


def load(challenge_name: str, params_path: Path) -> Problem:
    """Return the problem for a saved binary design."""
    challenge = challenges.make(challenge_name)
    model = challenge.component.ceviche_model
    with np.load(params_path) as data:
        if data.files != ["leaf_0"]:
            raise ValueError(f"{params_path} should hold only leaf_0, got {data.files}.")
        design = np.asarray(data["leaf_0"], dtype=float)
    if design.shape != tuple(model.design_variable_shape):
        raise ValueError(f"Design is {design.shape}, expected {model.design_variable_shape}.")
    if not np.isin(design, (0.0, 1.0)).all():
        raise ValueError(f"{params_path} is not binary.")
    return Problem(
        challenge_name=challenge_name,
        challenge=challenge,
        solid=np.asarray(model.density(design)) > 0.5,
        ports=tuple(_port(p, np.asarray(model.density_bg) > 0.5) for p in model.ports),
        pml=int(model.pml_width),
        pixel_um=float(model.dl) / M_PER_UM,
        eps_clad=float(model.cladding_permittivity),
        eps_core=float(model.slab_permittivity),
        wavelengths_nm=tuple(float(w) for w in model.output_wavelengths),
    )


def straight_reference(problem: Problem) -> Problem:
    """Return a straight waveguide in the same domain, with an output port opposite port 1."""
    port = problem.ports[0]
    index = np.arange(problem.solid.shape[1 - port.axis])
    line = (index >= port.core[0]) & (index < port.core[1])
    solid = np.broadcast_to(line[None, :] if port.axis == 0 else line[:, None], problem.solid.shape)
    length = problem.solid.shape[port.axis]
    opposite = dataclasses.replace(
        port, sign=-port.sign, source=length - port.source, monitor=length - port.monitor
    )
    return dataclasses.replace(problem, solid=np.array(solid), ports=(port, opposite))


def official_powers(path: Path, problem: Problem) -> np.ndarray:
    """Return the official powers with shape `(wavelengths, ports)`."""
    with path.open(newline="") as f:
        rows = {
            (float(r["wavelength_nm"]), int(r["port"])): float(r["power"])
            for r in csv.DictReader(f)
        }
    keys = [[(w, p + 1) for p in range(len(problem.ports))] for w in problem.wavelengths_nm]
    if set(rows) != {key for line in keys for key in line}:
        raise ValueError(f"{path} does not match the wavelengths and ports of the challenge.")
    return np.array([[rows[key] for key in line] for line in keys])


def window_metric(problem: Problem, powers: np.ndarray) -> float:
    """Return the gym's own `eval_metric` for powers of shape `(wavelengths, ports)`."""
    from invrs_gym.challenges.ceviche.challenge import CevicheResponse

    response = CevicheResponse(
        s_parameters=np.sqrt(np.asarray(powers, dtype=float))[:, None, :],
        wavelengths_nm=np.asarray(problem.wavelengths_nm),
        excite_port_idxs=np.asarray([0]),
    )
    return float(problem.challenge.eval_metric(response))


def _port(port: Any, background: np.ndarray) -> Port:
    axis = 0 if port.dir.is_along_x else 1
    along, across = (port.x, port.y) if axis == 0 else (port.y, port.x)
    low, high = across - port.width // 2, across + port.width // 2
    inside = np.flatnonzero(background[port.coords()])
    if inside.size == 0 or np.any(np.diff(inside) != 1):
        raise ValueError("Expected exactly one waveguide across the port.")
    return Port(
        axis=axis,
        sign=int(port.dir.sign),
        source=float(along) + 0.5,
        monitor=float(along + port.signed_offset()),
        aperture=(float(low), float(high)),
        core=(float(low + inside[0]), float(low + inside[-1] + 1)),
        order=int(port.order),
    )
