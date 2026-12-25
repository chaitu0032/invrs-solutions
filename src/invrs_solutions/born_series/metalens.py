"""Solve the invrs-gym metalens with the modified Born series.

The lens is periodic along x, and the substrate and the air end in absorbers along z. The Ex
challenge has its electric field in the plane and needs the vector form; the Ey response is
scalar. Geometry, source and normalisation come from the challenge's specification. The
enhancements are a cross-check; official scores come only from the challenge's own solver.
"""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from scipy import fft, ndimage

from invrs_solutions.born_series import media, solver

SPEC = metalens_challenge.METALENS_SPEC
WAVELENGTHS = (0.45, 0.55, 0.65)
EDGES = "edges"  # Grid points on pixel edges, with averaged permittivity tensors.
CENTRES = "centres"  # Grid points inside pixels, with plain permittivities.


@dataclasses.dataclass(frozen=True)
class Settings:
    """Numerical settings; lengths in micrometres."""

    oversample: int = 2
    sampling: str = EDGES
    border: float = 2.5
    absorption: float = 4.0
    ramp: float = 2.0
    below: float = 0.3  # Substrate between the source and the absorber.
    above: float = 0.3  # Air between the focus and the absorber.
    source_width: float = 0.04  # Standard deviation of the source along z.


@dataclasses.dataclass(frozen=True)
class Layout:
    """Positions along z on the grid, measured from its lower end, and the solid pixels."""

    grid: solver.Grid
    solid: onp.ndarray  # Fraction of solid on a grid of `oversample` points per pixel.
    border_points: int
    source: float
    focus: float


def source_orders() -> onp.ndarray:
    """Return Fourier coefficients of the smoothed aperture, for a cell starting at x = 0."""
    size = SPEC.grid_shape[0]
    x = (onp.arange(size) + 0.5) / size * SPEC.width
    profile = (x > SPEC.source_offset) & (x < SPEC.width - SPEC.source_offset)
    sigma = SPEC.source_smoothing_fwhm / (2 * onp.sqrt(2 * onp.log(2))) / SPEC.grid_spacing
    profile = ndimage.gaussian_filter1d(profile.astype(float), sigma)
    order = onp.fft.fftfreq(size, 1 / size)
    return onp.fft.fft(profile) / size * onp.exp(-1j * onp.pi * order / size)


def make_layout(density: onp.ndarray, settings: Settings) -> Layout:
    """Return the layout of a density with the ambient side first along its second axis."""
    pixel = SPEC.width / density.shape[0]
    border = round(settings.border / pixel)
    below = round((SPEC.thickness_substrate + settings.below) / pixel)
    above = round((SPEC.focus_offset + settings.above) / pixel)
    total = density.shape[1] + below + above + 2 * border
    padding = fft.next_fast_len(total) - total
    below += padding // 2
    above += padding - padding // 2
    lens = density[:, ::-1]  # Substrate first, so that z increases with the index.
    solid = onp.pad(lens, ((0, 0), (border + below, 0)), constant_values=1)
    solid = onp.pad(solid, ((0, 0), (0, above + border)), constant_values=0)
    bottom = (border + below) * pixel
    return Layout(
        grid=solver.Grid(
            tuple(n * settings.oversample for n in solid.shape), pixel / settings.oversample
        ),
        solid=solid,
        border_points=border * settings.oversample,
        source=bottom - SPEC.thickness_substrate,
        focus=bottom + density.shape[1] * pixel + SPEC.focus_offset,
    )


def permittivity(layout: Layout, settings: Settings) -> onp.ndarray:
    """Return the permittivity without absorbers: scalar for `centres`, a tensor for `edges`."""
    solid, void = SPEC.permittivity_metalens, SPEC.permittivity_ambient
    if settings.sampling == CENTRES:
        fine = onp.kron(layout.solid, onp.ones((settings.oversample,) * 2))
        # The challenge mixes the refractive index of grey pixels, which binary designs lack.
        return (onp.sqrt(void) + (onp.sqrt(solid) - onp.sqrt(void)) * fine) ** 2
    if settings.sampling != EDGES:
        raise ValueError(f"Unknown sampling {settings.sampling!r}.")
    if not onp.isin(layout.solid, (0.0, 1.0)).all():
        raise ValueError(f"Grey pixels have no edges to smooth; use {CENTRES!r} sampling.")
    # Each cell is centred on a multiple of the spacing and overlaps four quarters.
    half = onp.kron(layout.solid, onp.ones((2 * settings.oversample,) * 2))
    shifted = onp.roll(half, (1, 1), (0, 1))
    quarters = shifted.reshape(layout.grid.shape[0], 2, layout.grid.shape[1], 2)
    gradient_x = (quarters[:, 1] - quarters[:, 0]).sum(-1)
    gradient_z = (quarters[..., 1] - quarters[..., 0]).sum(1)
    size = onp.hypot(gradient_x, gradient_z)
    # Without a gradient, as for diagonal corners, the direction is arbitrary.
    safe = onp.where(size > 0, size, 1)
    normal = (onp.where(size > 0, gradient_x / safe, 1.0), gradient_z / safe)
    return media.smoothed_tensor(quarters.mean((1, 3)), normal, solid, void)


def _axes(layout: Layout, settings: Settings) -> tuple[onp.ndarray, onp.ndarray]:
    """Return the coordinates of the grid points along x and z."""
    offset = 0.0 if settings.sampling == EDGES else 0.5
    x, z = ((onp.arange(n) + offset) * layout.grid.spacing for n in layout.grid.shape)
    return x, z


def _wave(eps: complex, k0: float) -> tuple[onp.ndarray, onp.ndarray]:
    """Return kx and kz over `k0` for each Fourier order."""
    size = SPEC.grid_shape[0]
    kx = onp.fft.fftfreq(size, 1 / size) * 2 * onp.pi / SPEC.width / k0
    kz = onp.sqrt(eps - kx**2 + 0j)
    return kx, onp.where(kz.imag < 0, -kz, kz)


def _incident_orders(k0: float, in_plane: bool) -> onp.ndarray:
    """Return the upward part of the source's fields: Hy for Ex, and Ey for Ey."""
    eps = SPEC.permittivity_substrate
    _, kz = _wave(eps, k0)
    # The challenge sets E and H of a normally incident wave, times the aperture profile.
    if in_plane:
        return source_orders() * (1 + onp.sqrt(eps) / kz) / 2
    return source_orders() / onp.sqrt(eps) * (1 + onp.sqrt(eps) / kz) / 2


def source(layout: Layout, settings: Settings, k0: float, in_plane: bool) -> onp.ndarray:
    """Return a sheet in the substrate that launches the challenge's incident wave."""
    kx, kz = _wave(SPEC.permittivity_substrate, k0)
    orders = _incident_orders(k0, in_plane)
    orders = onp.where(onp.abs(kx) < 0.9 * abs(onp.sqrt(SPEC.permittivity_substrate)), orders, 0)
    width = settings.source_width
    # A sheet of finite thickness radiates less; undo that for each order.
    orders = orders * onp.exp((k0 * kz * width) ** 2 / 2)
    # -2 H for a sheet of electric current J, with E driven by i k0 J.
    orders = orders * (-2j * k0 if in_plane else -2j * k0 * kz)
    x, z = _axes(layout, settings)
    keep = orders != 0
    along = onp.exp(1j * k0 * onp.outer(x, kx[keep])) @ orders[keep]
    profile = onp.exp(-0.5 * ((z - layout.source) / width) ** 2) / (width * onp.sqrt(2 * onp.pi))
    sheet = onp.outer(along, profile)
    return onp.stack([sheet, onp.zeros_like(sheet)]) if in_plane else sheet


# The challenge puts its bare reference interface one pixel further from the focus.
REFERENCE_DISTANCE = SPEC.focus_offset + SPEC.grid_spacing


def bare_intensity(k0: float, in_plane: bool, distance: float = REFERENCE_DISTANCE) -> float:
    """Return the exact intensity on the axis, `distance` above a bare interface.

    The incident wave is the one at the source, as in the challenge's definition of the
    reference: it is not propagated through the substrate.
    """
    eps_a, eps_s = SPEC.permittivity_ambient, SPEC.permittivity_substrate
    (kx, q_a), (_, q_s) = _wave(eps_a, k0), _wave(eps_s, k0)
    incident = _incident_orders(k0, in_plane)
    if in_plane:  # Hy is transmitted, and Ex = Hy kz / eps.
        transmitted = 2 * q_s / eps_s / (q_a / eps_a + q_s / eps_s) * incident * q_a / eps_a
    else:
        transmitted = 2 * q_s / (q_a + q_s) * incident
    phase = onp.exp(1j * k0 * (q_a * distance + kx * SPEC.width / 2))
    return float(abs(onp.sum(transmitted * phase)) ** 2)


def _lagrange(points: onp.ndarray, position: float, count: int = 8) -> onp.ndarray:
    """Return weights that interpolate at `position` from the `count` nearest points."""
    first = int(onp.searchsorted(points, position)) - count // 2
    near = points[first : first + count]
    weights = onp.zeros(points.size)
    for i in range(count):
        others = onp.delete(near, i)
        weights[first + i] = onp.prod((position - others) / (near[i] - others))
    return weights


def _sampled(settings: Settings, in_plane: bool) -> Settings:
    """Return settings with plain permittivities for the scalar form, which needs no tensor."""
    return settings if in_plane else dataclasses.replace(settings, sampling=CENTRES)


def prepare(
    layout: Layout, settings: Settings, wavelength: float, in_plane: bool = True,
    slack: float = 1.0, dtype: Any = jnp.complex128,
) -> tuple[solver.System, jax.Array]:
    """Return the system and the source at one wavelength in micrometres."""
    k0, settings = 2 * onp.pi / wavelength, _sampled(settings, in_plane)
    loss = 1j * media.absorber(
        layout.grid.shape, (0, layout.border_points), settings.absorption, settings.ramp
    )
    eps = permittivity(layout, settings)
    materials = onp.array([SPEC.permittivity_metalens, SPEC.permittivity_ambient])
    bounds = onp.concatenate([(materials[:, None] + loss[0]).ravel(), materials])
    eps = eps + loss * (onp.eye(2)[:, :, None, None] if eps.ndim == 4 else 1)
    system = solver.make_system(
        layout.grid, k0, jnp.asarray(eps, dtype), vector=in_plane, slack=slack,
        centre_from=jnp.asarray(bounds, dtype),
    )
    return system, jnp.asarray(source(layout, settings, k0, in_plane), dtype)


def enhancement(
    layout: Layout, settings: Settings, wavelength: float, field: jax.Array, in_plane: bool = True
) -> float:
    """Return the intensity at the focus over that behind a bare interface."""
    x, z = _axes(layout, _sampled(settings, in_plane))
    # Interpolate locally: a trigonometric series would ring from the jumps at interfaces.
    across, along = _lagrange(x, SPEC.width / 2), _lagrange(z, layout.focus)
    focus = onp.einsum("...ij,i,j->...", onp.asarray(field), across, along)
    reference = bare_intensity(2 * onp.pi / wavelength, in_plane)
    return float(onp.sum(onp.abs(focus) ** 2)) / reference
