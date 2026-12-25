"""Transmission of a library's atoms at one wavelength from the challenge's solver.

Writes an npz file with the zeroth-order transmissions for light polarized along x and
y, and all that another solver needs: geometry, thickness and permittivities. Raising
the number of Fourier terms shows how far the evaluation is from convergence.
"""

import argparse
import pathlib

import jax
import numpy as np
from invrs_gym.utils import materials

from invrs_solutions.meta_atom_library import evaluate, lock, parallel_adjoint, problem


def transmissions(
    params: problem.Params, num_terms: int, wavelength: float
) -> tuple[np.ndarray, float]:
    """Return complex (atom, polarization) transmissions and the largest cross term."""
    solver = parallel_adjoint.AtomSolver((num_terms, (wavelength,)))
    height = params["thickness"].array
    atoms = np.asarray(params["density"].array)
    parts = np.stack([solver.transmit([(a, height, wavelength)])[0] for a in atoms])
    fields = parts[..., 0] + 1j * parts[..., 1]
    conserved, converted, converted_l, conserved_l = fields.T
    # Linear polarizations do not mix if both circular ones transmit alike.
    cross = max(abs(conserved - conserved_l).max(), abs(converted - converted_l).max())
    linear = np.stack([conserved + converted, conserved - converted], axis=-1)
    return linear, float(cross)


def main() -> None:
    """Simulate one design at one wavelength from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--num-terms", type=int, default=evaluate.EVAL_NUM_TERMS)
    parser.add_argument("--wavelength", type=float, required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    params = evaluate.binarize(problem.load_params(args.design))
    spec = problem.build_challenge().component.spec
    solid = materials.permittivity(
        spec.material_metasurface_solid,
        args.wavelength,
        spec.background_extinction_coeff,
    )
    with lock.simulation_lock():
        linear, cross = transmissions(params, args.num_terms, args.wavelength)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        transmission=linear,
        cross=cross,
        num_terms=args.num_terms,
        wavelength=args.wavelength,
        atoms=np.asarray(params["density"].array) > 0.5,
        thickness=float(params["thickness"].array),
        pitch=spec.pitch,
        solid=complex(solid),
        substrate=complex(materials.permittivity(spec.material_substrate, args.wavelength)),
    )
    print(f"{args.output} largest cross term {cross:.1e}")


if __name__ == "__main__":
    main()
