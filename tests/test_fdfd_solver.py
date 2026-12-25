"""Tests for the cached FDFD solver."""

import threading

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from invrs_solutions import fdfd_solver


def _matrix(shift: float = 0.0) -> sp.csc_matrix:
    n = 12
    line = sp.diags([1.0, -2.0, 1.3], [-1, 0, 1], shape=(n, n))
    laplacian = sp.kron(line, sp.eye(n)) + sp.kron(sp.eye(n), line)
    return sp.csc_matrix(laplacian + (0.7 + 0.2j + shift) * sp.eye(n * n))


def _rhs() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(size=144) + 1j * rng.normal(size=144)


def test_matches_scipy_and_reuses_factorization_for_transpose():
    cache = fdfd_solver.FactorizationCache()
    a, b = _matrix(), _rhs()
    np.testing.assert_allclose(cache.solve(a, b), spl.spsolve(a, b), rtol=1e-9)
    np.testing.assert_allclose(cache.solve(a.T, b), spl.spsolve(a.T.tocsc(), b), rtol=1e-9)
    assert cache.num_factorizations == 1


def test_changed_matrix_is_factorized_again():
    cache = fdfd_solver.FactorizationCache()
    b = _rhs()
    cache.solve(_matrix(), b)
    np.testing.assert_allclose(
        cache.solve(_matrix(0.1), b), spl.spsolve(_matrix(0.1), b), rtol=1e-9
    )
    assert cache.num_factorizations == 2


def test_only_newest_factorization_is_kept():
    cache = fdfd_solver.FactorizationCache()
    b = _rhs()
    for shift in (0.0, 0.1, 0.2):
        cache.solve(_matrix(shift), b)
    cache.solve(_matrix(0.2).T, b)
    assert cache.num_factorizations == 3
    assert len({id(lu) for lu, _ in cache._entries.values()}) == 1


def test_factorizations_are_made_and_freed_on_one_thread(monkeypatch):
    """SciPy leaks a factorisation that is freed on a thread other than its own."""
    made, freed = [], []

    class Factorization:
        def __init__(self, matrix):
            made.append(threading.get_ident())
            self._matrix = matrix

        def solve(self, rhs, transpose):
            return spl.spsolve(self._matrix if transpose == "N" else self._matrix.T.tocsc(), rhs)

        def __del__(self):
            freed.append(threading.get_ident())

    monkeypatch.setattr(fdfd_solver.spl, "splu", lambda matrix, **_: Factorization(matrix))
    cache = fdfd_solver.FactorizationCache()
    for shift in (0.0, 0.1, 0.2):
        thread = threading.Thread(target=cache.solve, args=(_matrix(shift), _rhs()))
        thread.start()
        thread.join()
    assert len(made) == 3 and len(freed) == 2
    assert len({*made, *freed}) == 1
