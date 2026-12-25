"""Cross-check of the finite-element and RCWA solvers on a coarse design."""

import numpy as onp

from invrs_solutions.metalens import fast_solver, fem_check

BLOCK_PX = 5


def _stepped_zone_plate() -> onp.ndarray:
    """Return a focusing design of 100 nm blocks, shape `(160, 10)`, ambient side first.

    Each solid zone stands on a base that is one block wider on both sides. The design is
    therefore different from top to bottom, and no two blocks touch only at a corner, where
    singular fields make both solvers converge slowly.
    """
    x = (onp.arange(160) - 79.5) * 0.1
    focus, wavelength = 2.4, 0.55
    phase = (onp.sqrt(x**2 + focus**2) - focus) / wavelength
    upper = (phase % 1 < 0.5) & (abs(x) < 5)
    base = upper | onp.roll(upper, 1) | onp.roll(upper, -1)
    void, solid = onp.zeros_like(upper), onp.ones_like(upper)
    rows = [void, *[upper] * 5, *[base] * 3, solid]
    return onp.stack(rows, axis=1).astype(float)


def test_fem_agrees_with_rcwa() -> None:
    """Two independent solvers agree on a design that focuses."""
    coarse = _stepped_zone_plate()
    fine = onp.kron(coarse, onp.ones((BLOCK_PX, BLOCK_PX)))
    sim = fast_solver.FastSimParams(num_terms=400, num_layers=48, solver="symmetric")
    rcwa = onp.asarray(fast_solver.enhancement_ex(fine, sim))
    fem = onp.asarray(fem_check.fem_enhancement(coarse, refine=4))
    print("rcwa", rcwa, "fem", fem)
    assert rcwa.max() > 2, "The comparison needs a design with a clear focus."
    onp.testing.assert_allclose(fem, rcwa, rtol=0.05)
