"""Faster direct solves for the ceviche simulations of the search.

FDFD matrices have a symmetric pattern, so a minimum-degree ordering of `A + A^T` gives
less fill-in than SciPy's default, and the adjoint can reuse the forward factorisation.
The equations are unchanged. Official scores do not use this module.
"""

import collections
import hashlib
from concurrent import futures

import ceviche.primitives
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

PIVOT_THRESHOLD = 1e-3
MAX_RESIDUAL = 1e-8


class CachedSolver:
    """Solves sparse systems, and keeps the most recent factorisations.

    All work is done on one thread, because memory leaks when a SuperLU object is freed on
    another thread than the one that made it.
    """

    def __init__(self, capacity: int) -> None:
        """Keep up to `capacity` factorisations."""
        self._capacity = capacity
        self._entries: collections.OrderedDict[str, spl.SuperLU] = collections.OrderedDict()
        self._thread = futures.ThreadPoolExecutor(max_workers=1)
        self.num_factorisations = 0

    def __call__(
        self, matrix: sp.spmatrix, rhs: np.ndarray, iterative_method: bool = False
    ) -> np.ndarray:
        """Return the solution, with the signature that ceviche expects."""
        if iterative_method:
            raise ValueError("Iterative solves are not supported.")
        return self._thread.submit(self._solve, matrix, rhs).result()

    def _solve(self, matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
        matrix, rhs = _canonical(matrix), np.asarray(rhs, complex)
        key, mirrored = _digest(matrix), _digest(_canonical(matrix.T))
        if key in self._entries:
            solution = self._entries[key].solve(rhs)
        elif mirrored in self._entries:
            solution = self._entries[mirrored].solve(rhs, "T")
        else:
            while len(self._entries) >= self._capacity:
                self._entries.popitem(last=False)
            options = {"SymmetricMode": True}
            self._entries[key] = spl.splu(
                matrix, "MMD_AT_PLUS_A", diag_pivot_thresh=PIVOT_THRESHOLD, options=options
            )
            self.num_factorisations += 1
            solution = self._entries[key].solve(rhs)
        residual = np.linalg.norm(matrix @ solution - rhs)
        if not residual <= MAX_RESIDUAL * np.linalg.norm(rhs):
            raise RuntimeError(f"The FDFD solve is inaccurate: residual {residual}.")
        return solution


def install(num_wavelengths: int) -> CachedSolver:
    """Make ceviche use a new `CachedSolver`, and return it."""
    solver = CachedSolver(num_wavelengths)
    ceviche.primitives.solve_linear = solver
    return solver


def _canonical(matrix: sp.spmatrix) -> sp.csc_matrix:
    canonical = sp.csc_matrix(matrix, copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    return canonical


def _digest(matrix: sp.csc_matrix) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()
