"""Independent finite-element check of a metalens design.

Solves `div(1/eps grad Hy) + k0^2 Hy = 0` with quadratic elements on a mesh aligned to the
20 nm design pixels, so the exact binary geometry is modelled: no Fourier truncation and no
z-slicing. By mirror symmetry and periodicity, half a cell with natural boundaries suffices.
The top and bottom boundaries are transparent: fields there are matched to plane waves.

It shares only the problem definition (geometry, source, focus and normalisation) with the
RCWA solvers. It is a cross-check; the official score always comes from the challenge.

Example:
    python -m invrs_solutions.metalens.fem_check --refine 1 2 3 --output fem.json design.csv
"""

import argparse
import json
import pathlib
import time

import numpy as onp
import skfem
from invrs_gym.challenges.metalens import challenge as metalens_challenge
from scipy import ndimage, sparse
from scipy.sparse import linalg
from skfem.helpers import dot, grad

SPEC = metalens_challenge.METALENS_SPEC
WAVELENGTHS = (0.45, 0.55, 0.65)
NUM_MODES = 200
# Thickness in um of the air and the substrate added around the design, so that the near
# fields of its edges decay before the transparent boundaries.
BUFFER = 0.1


def _modes(x: onp.ndarray) -> onp.ndarray:
    """Return orthonormal cosine modes on the half cell, shape `(NUM_MODES, *x.shape)`."""
    half = SPEC.width / 2
    order = onp.arange(NUM_MODES).reshape((-1,) + (1,) * x.ndim)
    norm = onp.where(order == 0, 1, onp.sqrt(2)) / onp.sqrt(half)
    return norm * onp.cos(order * onp.pi * x / half)


def _source_coefficients() -> onp.ndarray:
    """Return mode coefficients of the smoothed aperture that defines the source."""
    fine = 0.002
    x = onp.arange(fine / 2, SPEC.width, fine)
    inside = (x > SPEC.source_offset) & (x < SPEC.width - SPEC.source_offset)
    sigma = SPEC.source_smoothing_fwhm / (2 * onp.sqrt(2 * onp.log(2))) / fine
    profile = ndimage.gaussian_filter1d(inside.astype(float), sigma)
    right = x > SPEC.width / 2
    return _modes(x[right] - SPEC.width / 2) @ profile[right] * fine


def _wave(eps: complex, k0: float) -> tuple[onp.ndarray, onp.ndarray]:
    """Return vertical wavenumbers over `k0`, and impedances, of all modes."""
    kx = onp.arange(NUM_MODES) * onp.pi / (SPEC.width / 2) / k0
    q = onp.sqrt(eps - kx**2 + 0j)
    q = onp.where(q.imag < 0, -q, q)
    return q, q / eps


def _build_basis(density: onp.ndarray, refine: int) -> tuple[skfem.Basis, onp.ndarray]:
    """Return the quadratic basis of the half cell and the permittivity per element."""
    half = density[density.shape[0] // 2 :]
    spacing = SPEC.width / density.shape[0]
    rows = round(BUFFER / spacing)
    half = onp.pad(half, ((0, 0), (rows, 0)), constant_values=0)
    half = onp.pad(half, ((0, 0), (0, rows)), constant_values=1)
    x = onp.linspace(0, half.shape[0] * spacing, half.shape[0] * refine + 1)
    z = onp.linspace(0, half.shape[1] * spacing, half.shape[1] * refine + 1)
    mesh = skfem.MeshQuad.init_tensor(x, z).with_boundaries(
        {"bottom": lambda p: p[1] < 1e-9, "top": lambda p: p[1] > z[-1] - 1e-9}
    )
    centre = mesh.p[:, mesh.t].mean(axis=1)
    column = (centre[0] / spacing).astype(int)
    row = half.shape[1] - 1 - (centre[1] / spacing).astype(int)
    solid = half[column, row]
    index = onp.sqrt(SPEC.permittivity_metalens) * solid + onp.sqrt(
        SPEC.permittivity_ambient
    ) * (1 - solid)
    return skfem.Basis(mesh, skfem.ElementQuad2()), index**2


def _boundary_projection(basis: skfem.Basis, name: str) -> onp.ndarray:
    """Return integrals of basis functions times modes, shape `(dofs, NUM_MODES)`."""
    facets = basis.boundary(name)
    modes = _modes(facets.global_coordinates().value[0])
    matrix = onp.zeros((basis.N, NUM_MODES))
    for local, dofs in enumerate(facets.element_dofs):
        shape = onp.broadcast_to(facets.basis[local][0].value, facets.dx.shape)
        onp.add.at(matrix, dofs, onp.einsum("eq,meq->em", shape * facets.dx, modes))
    return matrix


def _mode_response(system: sparse.csc_matrix, modes: onp.ndarray) -> onp.ndarray:
    """Return `modes.T @ inv(system) @ modes`, factorising only the sparse system."""
    factor = linalg.splu(
        system, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )
    batches = onp.array_split(onp.arange(modes.shape[1]), max(1, modes.shape[1] // 40))
    return onp.hstack(
        [modes.T @ factor.solve(modes[:, batch].astype(complex)) for batch in batches]
    )


def fem_enhancement(
    density: onp.ndarray, refine: int = 1, wavelengths: tuple[float, ...] = WAVELENGTHS
) -> list[float]:
    """Return the Ex focal enhancement at each wavelength.

    Args:
        density: Binary, mirror-symmetric design, ambient side first. Its pixels are
            square and span the unit cell, 20 nm for the challenge.
        refine: Number of elements along each side of a pixel.
        wavelengths: Wavelengths in um.
    """
    basis, eps = _build_basis(density, refine)
    inverse_eps = basis.with_element(skfem.ElementQuad0()).interpolate(1 / eps)
    stiffness = skfem.BilinearForm(
        lambda u, v, w: w["c"] * dot(grad(u), grad(v)), dtype=complex
    ).assemble(basis, c=inverse_eps)
    mass = skfem.BilinearForm(lambda u, v, w: u * v).assemble(basis)
    modes = onp.hstack([_boundary_projection(basis, name) for name in ("bottom", "top")])
    edge = skfem.BilinearForm(lambda u, v, w: u * v).assemble(basis.boundary(["bottom", "top"]))
    source, on_axis = _source_coefficients(), _modes(onp.zeros(1))[:, 0]

    results = []
    for wavelength in wavelengths:
        k0 = 2 * onp.pi / wavelength
        q_a, z_a = _wave(SPEC.permittivity_ambient, k0)
        q_s, z_s = _wave(SPEC.permittivity_substrate, k0)
        # The buffers are part of the mesh, so the analytic propagation is shorter.
        incident = 0.5 * (source + source / onp.sqrt(SPEC.permittivity_substrate) / z_s)
        arriving = incident * onp.exp(1j * k0 * q_s * (SPEC.thickness_substrate - BUFFER))
        # A plain impedance keeps the sparse part well conditioned. The modes then replace
        # it by the exact transparent condition, a low-rank change solved in mode space.
        system = (stiffness - k0**2 * mass - 1j * k0 * edge).tocsc()
        response = _mode_response(system, modes)
        change = 1j * k0 * (onp.concatenate([z_s, z_a]) - 1)
        drive = onp.concatenate([-2j * k0 * z_s * arriving, onp.zeros(NUM_MODES)])
        amplitudes = onp.linalg.solve(
            onp.eye(2 * NUM_MODES) - response * change, response @ drive
        )
        focus = on_axis * z_a * onp.exp(1j * k0 * q_a * (SPEC.focus_offset - BUFFER))
        # As in the challenge, the reference is an interface without any lens, one pixel
        # further from the focus.
        distance = SPEC.focus_offset + SPEC.grid_spacing
        bare = on_axis * z_a * onp.exp(1j * k0 * q_a * distance)
        reference = bare @ (2 * z_s * incident / (z_a + z_s))
        results.append(float(abs(focus @ amplitudes[NUM_MODES:]) ** 2 / abs(reference) ** 2))
    return results


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("designs", type=pathlib.Path, nargs="+")
    parser.add_argument("--refine", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--wavelengths", type=float, nargs="+", default=list(WAVELENGTHS))
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Imported here so that the solver above stays independent of the RCWA modules.
    from invrs_solutions.metalens import optimize

    rows: list[dict[str, object]] = []
    for path in args.designs:
        density = optimize.load_density(path)
        for refine in args.refine:
            start = time.time()
            values = fem_enhancement(density, refine, tuple(args.wavelengths))
            row = {"design": path.stem, "element_nm": 20 / refine, "enhancement_ex": values}
            rows = [*rows, {**row, "min": min(values), "seconds": round(time.time() - start, 1)}]
            print(json.dumps(rows[-1]), flush=True)
            args.output.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
