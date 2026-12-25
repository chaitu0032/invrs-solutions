"""Symmetry-reduced RCWA solver for the Ex-polarised metalens challenge.

The official challenge solves a general anisotropic, two-polarisation eigenproblem.
With its default spec there is no PML, the structure is one-dimensional, the incidence
is normal and the design is mirror symmetric. The Ex problem is then a scalar TM
problem in Hy, and only even (cosine) harmonics are excited. With `N` official Fourier
terms, matrices shrink from `2N x 2N` to about `N/2 x N/2`, without further
approximation (inverse-rule factorisation is used, the 1D limit of the official
vector-field formulation).

Fields use `exp(-i w t)`, `dh/du = i M e` and `de/du = i B h`, where `u` is height in
units of `1/k0`, `M = [[1/eps]]^-1` and `B = I - K [[eps]]^-1 K`.

The official simulator remains the judge: use this module to optimise and
`evaluate.py` to score.
"""

import dataclasses
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as onp
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from invrs_gym.challenges.metalens import component as metalens_component
from invrs_gym.utils import transforms
from jax.scipy.linalg import solve_triangular
from scipy import ndimage

jax.config.update("jax_enable_x64", True)
# Keeps GPUs from using reduced-precision TF32 products in any 32 bit computation.
jax.config.update("jax_default_matmul_precision", "highest")

Spec = metalens_component.MetalensSpec
DEFAULT_WAVELENGTHS = (0.45, 0.55, 0.65)
SOLVERS = ("general", "symmetric")


@dataclasses.dataclass(frozen=True)
class FastSimParams:
    """Numerical settings; defaults equal those of the official challenge.

    Attributes:
        num_terms: Fourier terms, in the official two-sided count.
        num_layers: Number of z-slices.
        wavelengths: Wavelengths in um.
        solver: `general` solves the lossy non-symmetric eigenproblem. `symmetric`
            treats the tiny material loss approximately, which allows a real symmetric
            eigensolver that is cheaper and runs natively on GPUs.
        vectorized: Solve all layers and wavelengths at once instead of one by one. This
            suits GPUs, and needs more memory.
    """

    num_terms: int = 280
    num_layers: int = 25
    wavelengths: tuple[float, ...] = DEFAULT_WAVELENGTHS
    solver: str = "general"
    vectorized: bool = False

    def __post_init__(self) -> None:
        if self.solver not in SOLVERS:
            raise ValueError(f"`solver` must be one of {SOLVERS}, got {self.solver}")


def _cosine_coefficients(profile: jnp.ndarray, max_order: int) -> jnp.ndarray:
    """Return Fourier coefficients of `profile` about the cell centre."""
    dim = profile.shape[-1]
    phase = 2 * onp.pi * (onp.arange(dim) + 0.5 - dim / 2) / dim
    basis = onp.cos(onp.arange(max_order + 1)[:, None] * phase) / dim
    return profile @ jnp.asarray(basis.T)


def _even_operator(coeffs: jnp.ndarray, nmax: int) -> jnp.ndarray:
    """Return the convolution matrix acting on orthonormal cosine harmonics."""
    m, n = onp.meshgrid(onp.arange(nmax + 1), onp.arange(nmax + 1), indexing="ij")
    scale = onp.where((m == 0) & (n == 0), 0.5, onp.where((m == 0) | (n == 0), 0.5**0.5, 1))
    return (coeffs[..., abs(m - n)] + coeffs[..., m + n]) * scale


def _odd_operator(coeffs: jnp.ndarray, nmax: int) -> jnp.ndarray:
    """Return the convolution matrix acting on orthonormal sine harmonics."""
    m, n = onp.meshgrid(onp.arange(1, nmax + 1), onp.arange(1, nmax + 1), indexing="ij")
    return coeffs[..., abs(m - n)] - coeffs[..., m + n]


def on_gpu() -> bool:
    """Return whether JAX runs on a GPU, where solving many layers at once pays off."""
    return jax.default_backend() == "gpu"


def _map(fn: Callable[[jnp.ndarray], Any], xs: jnp.ndarray, vectorized: bool) -> Any:
    """Apply `fn` along the first axis, at once or one element at a time."""
    return jax.vmap(fn)(xs) if vectorized else jax.lax.map(fn, xs)


def _upward_sqrt(q_squared: jnp.ndarray) -> jnp.ndarray:
    """Return the square root having nonnegative imaginary part."""
    q = jnp.sqrt(q_squared)
    return jnp.where(q.imag < 0, -q, q)


def _source_profile(spec: Spec) -> onp.ndarray:
    """Return the official smoothed-aperture source profile."""
    dim = spec.grid_shape[0]
    x = onp.arange(0.5, dim) / dim * spec.width
    inside = (x > spec.source_offset) & (x < spec.width - spec.source_offset)
    sigma = spec.source_smoothing_fwhm / (2 * onp.sqrt(2 * onp.log(2)))
    return ndimage.gaussian_filter1d(inside.astype(float), sigma / spec.grid_spacing)


def layer_permittivities(density: jnp.ndarray, spec: Spec, num_layers: int) -> jnp.ndarray:
    """Return permittivity slices, shape `(num_layers, nx)`, top slice first."""
    interior = jnp.asarray(density, jnp.float64)[:, 1:-1]
    sliced = transforms.resample(interior, (interior.shape[0], num_layers))
    return transforms.interpolate_permittivity(
        permittivity_solid=jnp.asarray(spec.permittivity_metalens),
        permittivity_void=jnp.asarray(spec.permittivity_ambient),
        density=sliced,
    ).T


def _focus_intensity(
    eps_layers: jnp.ndarray,
    wavelength: jnp.ndarray,
    layer_thickness: float,
    spec: Spec,
    sim: FastSimParams,
) -> jnp.ndarray:
    """Return the enhancement of `|Ex|^2` at the focus for one wavelength."""
    nmax = sim.num_terms // 2
    k0 = 2 * jnp.pi / wavelength
    k = jnp.arange(nmax + 1) * wavelength / spec.width
    eye = jnp.eye(nmax + 1)

    eps_a, eps_s = spec.permittivity_ambient, spec.permittivity_substrate
    q_a, q_s = _upward_sqrt(eps_a - k**2 + 0j), _upward_sqrt(eps_s - k**2 + 0j)
    z_a, z_s = q_a / eps_a, q_s / eps_s

    norm = jnp.where(jnp.arange(nmax + 1) == 0, 1.0, 2**0.5)
    source = _cosine_coefficients(jnp.asarray(_source_profile(spec)), nmax) * norm
    incident = 0.5 * (source + source / jnp.sqrt(eps_s) / z_s)

    # Row vector mapping `h` at the ambient interface to `Ex` at the focus. Sine
    # harmonics, and hence `Ez`, vanish on the mirror axis.
    focus_distance = spec.focus_offset + spec.grid_spacing
    to_focus = norm * z_a * jnp.exp(1j * k0 * q_a * focus_distance)
    bare = to_focus @ (2 * z_s * incident / (z_a + z_s))

    def general_modes(eps: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
        m_inv = _even_operator(_cosine_coefficients(1 / eps, 2 * nmax), nmax)
        e_odd = _odd_operator(_cosine_coefficients(eps, 2 * nmax), nmax)
        inner = k[1:, None] * jnp.linalg.inv(e_odd) * k[None, 1:]
        b = (eye + 0j).at[1:, 1:].add(-inner)
        # Differentiable because the result is invariant to eigenvector gauge and the
        # even-harmonic eigenvalues are distinct, also in uniform layers.
        q_squared, w = jax.lax.linalg.eig(
            jnp.linalg.solve(m_inv, b),
            compute_left_eigenvectors=False,
            enable_eigvec_derivs=True,
        )
        q = _upward_sqrt(q_squared)
        return q, w, m_inv @ w * q

    def general_step(carry, modes):
        """Move impedance `z` and focus map `row` down through one layer."""
        z, row = carry
        q, w, v = modes
        a = jnp.linalg.solve(v, z @ w)
        r = jnp.linalg.solve(eye + a, eye - a)
        x = jnp.exp(1j * k0 * q * layer_thickness)
        xrx = x[:, None] * r * x[None, :]
        denom = w @ (eye + xrx)
        # Right-division by `denom` for both quantities with one factorisation.
        numer = jnp.concatenate([v @ (eye - xrx), ((row @ w @ (eye + r)) * x)[None]])
        out = jnp.linalg.solve(denom.T, numer.T).T
        return (out[:-1], out[-1]), None

    def symmetric_modes(eps: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
        """Return `q`, H-modes `w` and E-modes `v`, with `v.T @ w = diag(q)`.

        Loss is so small (`k = 1e-4`) that the operators are taken real symmetric, and
        loss is restored as a uniform shift of the eigenvalues.
        """
        eps_real = eps.real
        m_inv = _even_operator(_cosine_coefficients(1 / eps_real, 2 * nmax), nmax)
        e_odd = _odd_operator(_cosine_coefficients(eps_real, 2 * nmax), nmax)
        half = solve_triangular(jnp.linalg.cholesky(e_odd), jnp.diag(k[1:]), lower=True)
        b = eye.at[1:, 1:].add(-half.T @ half)
        g = jnp.linalg.cholesky(m_inv)
        left = solve_triangular(g, b, lower=True)
        q_squared, u = jnp.linalg.eigh(solve_triangular(g, left.T, lower=True))
        q = _upward_sqrt(q_squared + 1j * jnp.mean(eps.imag))
        return q, solve_triangular(g.T, u, lower=False), g @ u

    def symmetric_step(carry, modes):
        """Move impedance `z` and focus map `row` down through one layer."""
        z, row = carry
        q, w, v_over_q = modes
        a = (w.T @ z @ w) / q[:, None]
        r = jnp.linalg.solve(eye + a, eye - a)
        x = jnp.exp(1j * k0 * q * layer_thickness)
        xrx = x[:, None] * r * x[None, :]
        # Right-division by `eye + xrx` for both quantities with one factorisation.
        numer = jnp.concatenate([q[:, None] * (eye - xrx), (row @ w @ (eye + r) * x)[None]])
        out = jnp.linalg.solve((eye + xrx).T, numer.T).T
        w_inv = v_over_q.T
        return (v_over_q @ out[:-1] @ w_inv, out[-1] @ w_inv), None

    layer_modes, step = {
        "general": (general_modes, general_step),
        "symmetric": (symmetric_modes, symmetric_step),
    }[sim.solver]
    modes = _map(layer_modes, eps_layers, sim.vectorized)
    (z, row), _ = jax.lax.scan(step, (jnp.diag(z_a), to_focus), modes)

    distance = spec.thickness_substrate + spec.grid_spacing
    arriving = incident * jnp.exp(1j * k0 * q_s * distance)
    h_bottom = jnp.linalg.solve(z + jnp.diag(z_s), 2 * z_s * arriving)
    return jnp.abs(row @ h_bottom) ** 2 / jnp.abs(bare) ** 2


def enhancement_ex(
    density: jnp.ndarray,
    sim: FastSimParams = FastSimParams(),
    spec: Spec = metalens_challenge.METALENS_SPEC,
) -> jnp.ndarray:
    """Return the Ex focal intensity enhancement at each wavelength.

    Args:
        density: Array of shape `(800, nz)` in `[0, 1]`, ambient side first. It is
            implicitly symmetrised about the lens axis.
        sim: Numerical settings.
        spec: Physical spec, which must have `width_pml == 0`.

    Returns:
        Enhancements, shape `(num_wavelengths,)`.
    """
    if spec.width_pml != 0:
        raise ValueError("The reduced solver requires a spec without PML.")
    eps = layer_permittivities(density, spec, sim.num_layers)
    thickness = (density.shape[1] - 2) * spec.grid_spacing / sim.num_layers
    return _map(
        lambda wl: _focus_intensity(eps, wl, thickness, spec, sim),
        jnp.asarray(sim.wavelengths),
        sim.vectorized,
    )


def loss_from_enhancement(enhancement: jnp.ndarray) -> jnp.ndarray:
    """Return the official challenge loss for the given enhancements."""
    return metalens_challenge.soft_amax(-enhancement, scale=10.0)
