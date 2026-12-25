"""High-order finite-element solution of the 2D Ez Helmholtz problem, with NGSolve.

Fields vary as `exp(-i w t)`, so a wave moving towards +x is `exp(+i beta x)`. We solve
`-div grad u - k0^2 eps u = J`, where `J` is a sheet at the input port shaped as the guided
mode, as in the official solver. It launches the mode both ways with amplitude
`i / (2 beta)`. The absorbing layer is a complex stretch `s = 1 + i strength (d / D)^2`
starting where the official one starts, but thicker. Lengths are in micrometres.
"""

import dataclasses
import math

import ngsolve as ngs
import numpy as np
from netgen.geom2d import SplineGeometry

import outlines
import slab
from problem import NM_PER_UM, Port, Problem

GAUSS_POINTS, GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(4)


@dataclasses.dataclass(frozen=True)
class Level:
    """A resolution: the largest element, the largest element at outlines, and the order."""

    max_nm: float
    outline_nm: float
    order: int


@dataclasses.dataclass(frozen=True)
class Absorber:
    """The absorbing layer: thickness in nanometres, and largest stretching strength."""

    thickness_nm: float = 600.0
    strength: float = 6.0


@dataclasses.dataclass(frozen=True)
class PortWaves:
    """Mode amplitudes at one port, entering and leaving the device, and power per |a|^2."""

    entering: complex
    leaving: complex
    unit_power: float


@dataclasses.dataclass(frozen=True)
class Solution:
    """Results at one wavelength. `net_outflow` is the power flowing out of a closed box."""

    wavelength_nm: float
    waves: tuple[PortWaves, ...]
    net_outflow: float
    launch_ratio: float  # Entering amplitude over its exact value, i / (2 beta).
    residual: float
    unknowns: int


class Discretisation:
    """The mesh and finite-element space of one drawing at one level."""

    def __init__(self, problem: Problem, geometry: str, level: Level, absorber: Absorber) -> None:
        self.problem = problem
        self.absorber = absorber
        pixel_nm = problem.pixel_um * NM_PER_UM
        self.drawing = outlines.draw(problem, geometry, round(absorber.thickness_nm / pixel_nm))
        self.mesh = make_mesh(self.drawing, problem.pixel_um, level)
        self.space = ngs.H1(self.mesh, order=level.order, complex=True)
        self.eps = self.mesh.MaterialCF(
            {
                name: problem.eps_core if domain in outlines.CORES else problem.eps_clad
                for domain, name in outlines.DOMAIN_NAMES.items()
            }
        )

    def mode(self, port: Port, k0: float) -> slab.SlabMode:
        core = tuple(edge * self.problem.pixel_um for edge in port.core)
        return slab.solve(core, self.problem.eps_core, self.problem.eps_clad, k0, port.order)

    def assemble(self, k0: float) -> tuple[ngs.BilinearForm, ngs.LinearForm]:
        """Return the system matrix and the load of the mode source at port 1."""
        u, v = self.space.TnT()
        du, dv = ngs.grad(u), ngs.grad(v)
        sx, sy = self._stretch(0), self._stretch(1)
        matrix = ngs.BilinearForm(self.space, symmetric=True)
        matrix += (du * dv - k0**2 * self.eps * u * v) * ngs.dx("clad|core|back_clad|back_core")
        matrix += (
            sy / sx * du[0] * dv[0] + sx / sy * du[1] * dv[1] - k0**2 * self.eps * sx * sy * u * v
        ) * ngs.dx("pml_clad|pml_core", bonus_intorder=6)
        matrix.Assemble()
        port = self.problem.ports[0]
        load = ngs.LinearForm(self.space)
        profile = self.mode(port, k0).coefficient(ngs.y if port.axis == 0 else ngs.x)
        load += profile * v * ngs.ds("source", bonus_intorder=8)
        load.Assemble()
        return matrix, load

    def solve(self, wavelength_nm: float) -> Solution:
        k0 = 2 * math.pi * NM_PER_UM / wavelength_nm
        matrix, load = self.assemble(k0)
        inverse = matrix.mat.Inverse(self.space.FreeDofs(), inverse="sparsecholesky")
        field = ngs.GridFunction(self.space)
        field.vec.data = inverse * load.vec
        remainder = load.vec.CreateVector()
        remainder.data = load.vec - matrix.mat * field.vec
        field.vec.data += inverse * remainder  # One step of iterative refinement.
        remainder.data = load.vec - matrix.mat * field.vec
        residual = ngs.Norm(remainder) / ngs.Norm(load.vec)
        waves = tuple(self.port_waves(field, port, k0) for port in self.problem.ports)
        beta = self.mode(self.problem.ports[0], k0).beta
        return Solution(
            wavelength_nm=wavelength_nm,
            waves=waves,
            net_outflow=self.net_outflow(field),
            launch_ratio=abs(waves[0].entering) * 2 * beta,
            residual=float(residual),
            unknowns=self.space.ndof,
        )

    def port_waves(self, field: ngs.GridFunction, port: Port, k0: float) -> PortWaves:
        """Split the field on the monitor plane into mode amplitudes, as the challenge does."""
        mode = self.mode(port, k0)
        position, weight, value, slope = self._sample(
            field, port.axis, port.monitor, *port.aperture
        )
        profile = mode(position)
        norm = np.sum(weight * profile**2)
        from_value = np.sum(weight * profile * value) / norm
        from_slope = np.sum(weight * profile * slope) / norm / (1j * mode.beta)
        return PortWaves(
            entering=complex((from_value + port.sign * from_slope) / 2),
            leaving=complex((from_value - port.sign * from_slope) / 2),
            unit_power=float(mode.beta * norm),
        )

    def net_outflow(self, field: ngs.GridFunction) -> float:
        """Return the power flowing out of a box around the device, which excludes the source.

        The device is lossless, so this is zero for the exact field. Sides with ports are at
        the monitor planes, and the others one pixel inside the absorbing layer.
        """
        sides = [[low + 1.0, high - 1.0] for low, high in self.drawing.box]
        for port in self.problem.ports:
            sides[port.axis][0 if port.sign > 0 else 1] = port.monitor
        total = 0.0
        for axis in (0, 1):
            for outward, position in zip((-1, 1), sides[axis], strict=True):
                _, weight, value, slope = self._sample(field, axis, position, *sides[1 - axis])
                total += outward * float(np.sum(weight * np.imag(np.conj(value) * slope)))
        return total

    def _sample(
        self, field: ngs.GridFunction, axis: int, position: float, low: float, high: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return points, weights, field and normal derivative on a plane given in pixels."""
        across, weight = quadrature(low, high)
        scale = self.problem.pixel_um
        coordinates = [np.full_like(across, position * scale)] * 2
        coordinates[1 - axis] = across * scale
        points = self.mesh(*coordinates)
        value = np.asarray(field(points)).reshape(-1)
        slope = np.asarray(ngs.grad(field)(points)).reshape(-1, 2)[:, axis]
        return across * scale, weight * scale, value, slope

    def _stretch(self, axis: int) -> ngs.CoefficientFunction:
        coordinate = (ngs.x, ngs.y)[axis]
        low, high = (edge * self.problem.pixel_um for edge in self.drawing.box[axis])
        thickness = self.absorber.thickness_nm / NM_PER_UM
        depth = ngs.IfPos(
            low - coordinate,
            low - coordinate,
            ngs.IfPos(coordinate - high, coordinate - high, 0.0),
        )
        return 1 + 1j * self.absorber.strength * (depth / thickness) ** 2


def quadrature(low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss points and weights on `[low, high]`, with one panel per pixel."""
    edges = np.linspace(low, high, max(1, round(high - low)) + 1)
    half = np.diff(edges)[:, None] / 2
    points = edges[:-1, None] + half * (1 + GAUSS_POINTS)
    return points.reshape(-1), (half * GAUSS_WEIGHTS).reshape(-1)


def make_mesh(drawing: outlines.Drawing, pixel_um: float, level: Level) -> ngs.Mesh:
    geometry = SplineGeometry()
    corners = [geometry.AppendPoint(*map(float, xy)) for xy in drawing.points * pixel_um]
    sizes = {"interface": level.outline_nm, "source": level.outline_nm, "unlit": level.outline_nm}
    for edge, left, right, name in zip(
        drawing.edges, drawing.left, drawing.right, drawing.names, strict=True
    ):
        geometry.Append(
            ["line", corners[edge[0]], corners[edge[1]]],
            leftdomain=int(left),
            rightdomain=int(right),
            bc=name,
            maxh=sizes.get(name, level.max_nm) / NM_PER_UM,
        )
    for domain, name in outlines.DOMAIN_NAMES.items():
        geometry.SetMaterial(domain, name)
    return ngs.Mesh(geometry.GenerateMesh(maxh=level.max_nm / NM_PER_UM))
