"""Factorise ceviche's matrices on an NVIDIA GPU with cuDSS.

Ceviche's Ez matrix `A` is not symmetric, but `W A` is, for a diagonal `W` that comes from its
absorbing layers. One symmetric factorisation of `S = W A` therefore solves both systems:

    A x = b    ->  x = S^-1 (W b)
    A^T y = b  ->  y = W S^-1 b

The ordering depends only on the pattern of nonzeros, so it is kept between factorisations.
"""

import dataclasses
import functools
import hashlib
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

MAX_ASYMMETRY = 1e-9
MAX_SCALINGS = 32  # More than the number of wavelengths of any challenge.
BLOCK = 64  # Right-hand sides solved together when there are many.


@dataclasses.dataclass(frozen=True)
class Pattern:
    """The nonzeros of a square, structurally symmetric matrix in canonical CSC form."""

    row: np.ndarray
    column: np.ndarray
    lower: np.ndarray  # Mask of stored entries with row <= column.
    indptr: np.ndarray  # With `indices`, the lower triangle of the scaled matrix in CSR form.
    indices: np.ndarray
    parent: np.ndarray  # Each unknown's parent in a tree that spans the matrix.
    down: np.ndarray  # Stored position of the entry (parent, child).
    up: np.ndarray  # Stored position of the entry (child, parent).
    transposed: np.ndarray  # Stored position of each entry's mirror image.


def make_pattern(matrix: sp.csc_matrix) -> Pattern:
    n = matrix.shape[0]
    row = matrix.indices.astype(np.int64)
    column = np.repeat(np.arange(n), np.diff(matrix.indptr))
    positions = sp.csc_matrix(
        (np.arange(1, matrix.nnz + 1), matrix.indices, matrix.indptr), matrix.shape
    )
    mirrored = positions.T.tocsc()
    mirrored.sort_indices()
    if not (
        np.array_equal(mirrored.indptr, matrix.indptr)
        and np.array_equal(mirrored.indices, matrix.indices)
    ):
        raise ValueError("The nonzeros of the matrix are not symmetric.")
    transposed = mirrored.data - 1

    structure = sp.csr_matrix((np.ones(matrix.nnz), matrix.indices, matrix.indptr), matrix.shape)
    order, parent = csgraph.breadth_first_order(structure, 0, directed=False)
    if order.size != n:
        raise ValueError("The matrix couples separate groups of unknowns.")
    parent = np.where(np.arange(n) == 0, 0, parent).astype(np.int64)
    # Entries are sorted by column, then row, so a pair can be found by its combined index.
    combined = column * n + row
    down = np.searchsorted(combined, np.arange(n) * n + parent)
    lower = row <= column
    return Pattern(
        row=row,
        column=column,
        lower=lower,
        indptr=np.concatenate([[0], np.cumsum(np.bincount(column[lower], minlength=n))]).astype(
            np.int32
        ),
        indices=row[lower].astype(np.int32),
        parent=parent,
        down=down,
        up=transposed[down],
        transposed=transposed,
    )


def symmetric_scaling(data: np.ndarray, pattern: Pattern) -> np.ndarray:
    """Return `w` such that `w[i] * A[i, j]` is symmetric, by multiplying ratios along the tree."""
    ratio = data[pattern.down] / data[pattern.up]
    ratio[0] = 1.0
    parent = pattern.parent
    while parent.any():  # Every pass doubles the distance covered towards the root.
        ratio, parent = ratio * ratio[parent], parent[parent]
    scaled = ratio[pattern.row] * data
    asymmetry = np.abs(scaled - scaled[pattern.transposed]).max() / np.abs(scaled).max()
    if not asymmetry <= MAX_ASYMMETRY:
        raise ValueError(f"The matrix cannot be made symmetric: relative asymmetry {asymmetry}.")
    return ratio


class CudssFactorizer:
    """Makes factorisations. Only the most recent one is valid, as they share GPU memory."""

    block_size = BLOCK

    def __init__(self) -> None:
        self._patterns: dict[str, Pattern] = {}
        self._scalings: dict[str, np.ndarray] = {}
        self._solvers: dict[tuple[str, int], _GpuSystem] = {}

    def __call__(self, matrix: sp.csc_matrix) -> "Factorization":
        key = _digest(matrix.indptr, matrix.indices)
        if key not in self._patterns:
            self._solvers = {}
            self._patterns = {key: make_pattern(matrix)}
        pattern = self._patterns[key]
        w = self._scaling(matrix.data, pattern, key)
        values = (w[pattern.row] * matrix.data)[pattern.lower]
        scale = np.abs(values).max()  # Raw entries are near 1e22.
        return Factorization(values / scale, w, scale, functools.partial(self._system, key))

    def _scaling(self, data: np.ndarray, pattern: Pattern, key: str) -> np.ndarray:
        off_diagonal = np.where(pattern.row == pattern.column, 0, data)  # Free of the design.
        name = key + _digest(off_diagonal)
        if name not in self._scalings:
            kept = self._scalings if len(self._scalings) < MAX_SCALINGS else {}
            self._scalings = {**kept, name: symmetric_scaling(data, pattern)}
        return self._scalings[name]

    def _system(self, key: str, width: int) -> "_GpuSystem":
        if (key, width) not in self._solvers:
            self._solvers = {**self._solvers, (key, width): _GpuSystem(self._patterns[key], width)}
        return self._solvers[key, width]


class Factorization:
    """A factorised matrix, with the interface of SciPy's `SuperLU`."""

    def __init__(self, values: np.ndarray, w: np.ndarray, scale: float, system: Any) -> None:
        self._values, self._w, self._scale, self._system = values, w, scale, system
        self._ready: set[int] = set()

    def solve(self, rhs: np.ndarray, transpose: str = "N") -> np.ndarray:
        columns = rhs.reshape(rhs.shape[0], -1)
        w = self._w[:, np.newaxis]
        columns = columns if transpose == "T" else w * columns
        width = 1 if columns.shape[1] == 1 else BLOCK
        blocks = [
            self._solve_block(columns[:, start : start + width], width)
            for start in range(0, columns.shape[1], width)
        ]
        x = np.concatenate(blocks, axis=1) / self._scale
        return (w * x if transpose == "T" else x).reshape(rhs.shape)

    def _solve_block(self, columns: np.ndarray, width: int) -> np.ndarray:
        system = self._system(width)
        if width not in self._ready:
            system.factorize(self._values)
            self._ready = {*self._ready, width}
        padding = ((0, 0), (0, width - columns.shape[1]))
        return system.solve(np.pad(columns, padding))[:, : columns.shape[1]]


class _GpuSystem:
    """A cuDSS solver for one pattern of nonzeros and one number of right-hand sides."""

    def __init__(self, pattern: Pattern, width: int) -> None:
        self._pattern, self._width = pattern, width
        self._solver: Any = None

    def factorize(self, values: np.ndarray) -> None:
        import cupy as cp

        if self._solver is None:
            self._start(values)
        self._lhs.data[...] = cp.asarray(values)
        self._solver.factorize()

    def solve(self, columns: np.ndarray) -> np.ndarray:
        import cupy as cp

        self._rhs[...] = cp.asarray(columns)
        return cp.asnumpy(self._solver.solve())

    def _start(self, values: np.ndarray) -> None:
        import cupy as cp
        import cupyx.scipy.sparse as csp
        from nvmath.sparse import advanced

        n = self._pattern.indptr.size - 1
        arrays = [cp.asarray(a) for a in (values, self._pattern.indices, self._pattern.indptr)]
        self._lhs = csp.csr_matrix(tuple(arrays), shape=(n, n))
        self._rhs = cp.zeros((n, self._width), complex, order="F")
        options = advanced.DirectSolverOptions(
            sparse_system_type=advanced.DirectSolverMatrixType.SYMMETRIC,
            sparse_system_view=advanced.DirectSolverMatrixViewType.LOWER,
            blocking=True,
        )
        self._solver = advanced.DirectSolver(self._lhs, self._rhs, options=options)
        self._solver.plan()


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()
