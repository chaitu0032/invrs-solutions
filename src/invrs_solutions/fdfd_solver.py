"""Faster direct solver for the FDFD systems assembled by `ceviche`.

Without MKL, `ceviche` calls `scipy.sparse.linalg.spsolve`, which uses an ordering that
suits general matrices and factorises again for the adjoint solve. FDFD matrices have a
symmetric sparsity pattern, so a minimum-degree ordering of `A + A^T` gives much less
fill-in, and the adjoint system `A^T y = v` can reuse the forward factorisation.

The linear systems solved are unchanged; only the factorisation strategy differs.
"""

import hashlib
import os
from concurrent import futures
from typing import Any, Callable

import ceviche.primitives
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from invrs_solutions import gpu_solver

SOLVER_VARIABLE = "INVRS_SOLVER"
PIVOT_THRESHOLD = 1e-3
MAX_RELATIVE_RESIDUAL = 1e-8


# Maps a canonical CSC matrix to an object with the `solve(rhs, transpose)` method of `SuperLU`.
Factorizer = Callable[[sp.csc_matrix], Any]


class FactorizationCache:
    """Solves sparse systems, reusing the last factorisation for the same or transposed `A`.

    Only one factorisation is kept, as each can take more than a gigabyte. All work is
    done on one thread: memory leaks when a SciPy SuperLU object is freed on a different
    thread from the one that made it, and `ceviche_challenges` starts new threads for
    every simulation.

    Attributes:
        num_factorizations: The number of factorisations computed so far.
    """

    def __init__(self, factorizer: Factorizer | None = None) -> None:
        self._factorizer = factorizer or _superlu
        # The number of right-hand sides to solve together, if the solver has a preference.
        self.block_size: int | None = getattr(self._factorizer, "block_size", None)
        self.num_factorizations = 0
        self._entries: dict[str, tuple[Any, str]] = {}
        self._thread = futures.ThreadPoolExecutor(max_workers=1)

    def solve(self, matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
        """Return `x` satisfying `matrix @ x = rhs`."""
        return self._thread.submit(self._solve, matrix, rhs).result()

    def _solve(self, matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
        matrix = _canonical_csc(matrix)
        rhs = np.asarray(rhs, dtype=complex)
        key = _digest(matrix)
        if key in self._entries:
            factorization, transpose = self._entries[key]
        else:
            factorization, transpose = self._factorize(matrix, key), "N"
        x = factorization.solve(rhs, transpose)
        _check_residual(matrix, x, rhs)
        return x

    def _factorize(self, matrix: sp.csc_matrix, key: str) -> Any:
        self._entries = {}  # Free the old factorisation before computing a new one.
        factorization = self._factorizer(matrix)
        self.num_factorizations += 1
        self._entries = {
            _digest(_canonical_csc(matrix.T)): (factorization, "T"),
            key: (factorization, "N"),
        }
        return factorization


def install() -> FactorizationCache:
    """Make `ceviche` use a new `FactorizationCache`, and return the cache.

    Factorisations run on the CPU, or on a GPU if the environment variable `INVRS_SOLVER` is
    `cudss`, which needs the `gpu` extra of this package.
    """
    name = os.environ.get(SOLVER_VARIABLE, "superlu")
    if name not in ("superlu", "cudss"):
        raise ValueError(f"{SOLVER_VARIABLE} must be superlu or cudss, got {name!r}.")
    cache = FactorizationCache(gpu_solver.CudssFactorizer() if name == "cudss" else _superlu)

    def solve_linear(matrix, rhs, iterative_method=False):  # type: ignore[no-untyped-def]
        if iterative_method:
            raise ValueError("Iterative solves are not supported by this solver.")
        return cache.solve(matrix, rhs)

    ceviche.primitives.solve_linear = solve_linear
    return cache


def _superlu(matrix: sp.csc_matrix) -> spl.SuperLU:
    return spl.splu(
        matrix,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=PIVOT_THRESHOLD,
        options={"SymmetricMode": True},
    )


def _canonical_csc(matrix: sp.spmatrix) -> sp.csc_matrix:
    canonical = sp.csc_matrix(matrix, copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    return canonical


def _digest(matrix: sp.csc_matrix) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _check_residual(matrix: sp.csc_matrix, x: np.ndarray, rhs: np.ndarray) -> None:
    scale = np.linalg.norm(rhs)
    residual = np.linalg.norm(matrix @ x - rhs)
    if not np.isfinite(residual) or residual > MAX_RELATIVE_RESIDUAL * scale:
        raise RuntimeError(f"FDFD solve is inaccurate: residual {residual}, |b| {scale}.")
