"""The GPU solver's algebra is tested without a GPU; the cuDSS test needs one."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from ceviche.constants import C_0, EPSILON_0, MU_0
from ceviche.derivatives import compute_derivative_matrices

from invrs_solutions import fdfd_solver, gpu_solver

SHAPE = (31, 26)


def _matrix(seed, wavelength_nm=1270.0):
    omega = 2 * np.pi * C_0 / (wavelength_nm * 1e-9)
    epsilon = np.random.default_rng(seed).uniform(2.0, 12.0, SHAPE).ravel()
    dxf, dxb, dyf, dyb = compute_derivative_matrices(omega, SHAPE, [8, 8], 40e-9)
    curl = -1 / MU_0 * (dxf @ dxb + dyf @ dyb)
    matrix = sp.csc_matrix(curl - sp.diags(EPSILON_0 * omega**2 * epsilon))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _rhs(columns=1):
    rng = np.random.default_rng(9)
    return rng.normal(size=(np.prod(SHAPE), columns)) + 1j * rng.normal(
        size=(np.prod(SHAPE), columns)
    )


class _CpuSystem:
    """Stands in for cuDSS: rebuilds the symmetric matrix from its lower triangle."""

    def __init__(self, pattern, width):
        self.pattern = pattern

    def factorize(self, values):
        n = self.pattern.indptr.size - 1
        lower = sp.csr_matrix((values, self.pattern.indices, self.pattern.indptr), (n, n))
        assert abs(sp.triu(lower, 1)).nnz == 0
        self.lu = spl.splu(sp.csc_matrix(lower + sp.tril(lower, -1).T))

    def solve(self, columns):
        return self.lu.solve(columns)


def _check(cache, columns):
    rhs = _rhs(columns)
    for seed, wavelength in ((0, 1270.0), (1, 1270.0), (1, 1290.0)):
        matrix = _matrix(seed, wavelength)
        for system in (matrix, matrix.T):  # The cache checks both residuals too.
            x = cache.solve(system, rhs[:, 0] if columns == 1 else rhs)
            expected = spl.splu(sp.csc_matrix(system)).solve(rhs).reshape(x.shape)
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert cache.num_factorizations == 3


@pytest.mark.parametrize("columns", [1, 3, gpu_solver.BLOCK + 5])
def test_one_symmetric_factorization_solves_both_systems(monkeypatch, columns):
    monkeypatch.setattr(gpu_solver, "_GpuSystem", _CpuSystem)
    _check(fdfd_solver.FactorizationCache(gpu_solver.CudssFactorizer()), columns)


@pytest.mark.parametrize("columns", [1, gpu_solver.BLOCK + 5])
def test_cudss(columns):
    pytest.importorskip("cupy")
    pytest.importorskip("nvmath")
    _check(fdfd_solver.FactorizationCache(gpu_solver.CudssFactorizer()), columns)


def test_matrix_that_cannot_be_made_symmetric_is_rejected():
    matrix = _matrix(0)
    changed = matrix.copy()
    changed.data = matrix.data * np.random.default_rng(0).uniform(1, 2, matrix.nnz)
    with pytest.raises(ValueError, match="cannot be made symmetric"):
        gpu_solver.CudssFactorizer()(changed)


def test_only_the_gpu_solver_prefers_a_block_size():
    assert fdfd_solver.FactorizationCache().block_size is None
    gpu = fdfd_solver.FactorizationCache(gpu_solver.CudssFactorizer())
    assert gpu.block_size == gpu_solver.BLOCK


def test_unknown_solver_is_rejected(monkeypatch):
    monkeypatch.setenv(fdfd_solver.SOLVER_VARIABLE, "magic")
    with pytest.raises(ValueError, match="superlu or cudss"):
        fdfd_solver.install()
