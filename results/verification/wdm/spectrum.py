"""Port powers against wavelength: ceviche at 10 nm and 5 nm, and finite elements.

One task is one curve section; each writes its own rows, so a stopped run keeps what it has.
"""
import os
for n in ("NPROC","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NGS_NUM_THREADS"): os.environ[n] = "1"
import csv, dataclasses, multiprocessing, sys, time
from concurrent import futures
import numpy as np
sys.path.insert(0, "scripts/fem")
OFFICIAL = (1265.0, 1270.0, 1275.0, 1285.0, 1290.0, 1295.0)
SCAN = tuple(float(w) for w in range(1260, 1301))

def fine_model(factory, x, grid):
    """The official device on a finer grid: same domain, ports, absorber and shapes in nm."""
    coarse = factory().component.ceviche_model
    if grid == 10:
        return coarse, x
    factor = 10 // grid
    model = factory(grid_spacing_nm=grid).component.ceviche_model
    fine_x = np.kron(x, np.ones((factor, factor)))
    spec = dataclasses.replace(coarse.spec, pml_width=coarse.pml_width * factor)
    from ceviche_challenges import wdm
    model = wdm.model.WdmModel(params=model.params, spec=spec)
    grown = np.kron(np.asarray(coarse.density(x)), np.ones((factor, factor)))
    assert np.array_equal(np.asarray(model.density(fine_x)), grown)
    assert model.pml_width * grid == coarse.pml_width * 10 == 200
    for p, q in zip(model.ports, coarse.ports):
        assert (p.x * grid, p.y * grid, p.width * grid) == (q.x * 10, q.y * 10, q.width * 10)
        assert min(p.x, model.shape[0] - p.x) > model.pml_width  # The absorber does not reach it.
        print("port", p.x * grid, p.y * grid, "nm, monitor offset", p.signed_offset() * grid, "against", q.signed_offset() * 10)
    return model, fine_x

def ceviche_task(design, grid, wavelength):
    from invrs_gym import challenges
    from invrs_solutions import fdfd_solver
    fdfd_solver.install()
    x = np.load(f"designs/{design}/params_binary.npz")["leaf_0"].astype(float)
    model, x = fine_model(challenges.BY_NAME["ceviche_wdm"], x, grid)
    s, _ = model.simulate(x, wavelengths_nm=np.array([wavelength]), max_parallelizm=1)
    return [(wavelength, np.abs(np.asarray(s).reshape(-1)) ** 2)]

def fem_task(design, geometry, wavelengths):
    import fem_check, outlines, solver, problem as problems
    from pathlib import Path
    problem = problems.load("ceviche_wdm", Path(f"designs/{design}/params_binary.npz"))
    level = solver.Level(*fem_check.LEVELS[2])
    solve = lambda p, g: (lambda d: [d.solve(w) for w in wavelengths])(solver.Discretisation(p, g, level, solver.Absorber()))
    reference = solve(problems.straight_reference(problem), outlines.STAIRCASE)
    out = []
    for w, a, r in zip(wavelengths, solve(problem, geometry), reference):
        incident = abs(r.waves[0].entering) ** 2 * r.waves[0].unit_power
        out.append((w, np.array([abs(v.leaving) ** 2 * v.unit_power / incident for v in a.waves])))
    return out

def run(task):
    start = time.time(); kind, design, option, where = task
    try:
        rows = ceviche_task(design, option, where) if kind == "ceviche" else fem_task(design, option, where)
    except Exception as error:  # Reported in the log; the other curves are still useful.
        return task, None, f"{type(error).__name__}: {error}"
    return task, rows, f"{time.time() - start:.0f}s"

def main():
    workers, quick = int(sys.argv[1]), len(sys.argv) > 2
    chunks = [SCAN[i::7] for i in range(7)]
    fem = [("fem", d, g, c) for d in ("ours", "published") for g in ("staircase", "smooth") for c in chunks]
    fine = [("ceviche", d, 5, w) for d in ("ours", "published") for w in OFFICIAL]
    coarse = [("ceviche", d, 10, w) for d in ("ours", "published") for w in SCAN]
    fine = [("ceviche", d, 5, w) for d in ("ours", "published") for w in (1262.0, *OFFICIAL, 1273.0, 1293.0)]
    fem, coarse = [], []  # Done by invrs-solve-all-wdm-spectrum.
    tasks = [("ceviche", "ours", 10, 1265.0)] if quick else [*fine, *fem, *coarse]
    os.makedirs("results", exist_ok=True)
    failed = 0
    with open("results/spectrum.csv", "w", newline="") as f, futures.ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        out = csv.writer(f); out.writerow(["solver", "design", "option", "wavelength_nm", "port", "power"])
        for future in futures.as_completed([pool.submit(run, t) for t in tasks]):
            task, rows, note = future.result()
            print(*task[:3], str(task[3])[:30], note, flush=True); failed += rows is None
            for w, p in rows or []:
                out.writerows([*task[:3], w, i + 1, float(v)] for i, v in enumerate(p))
            f.flush()
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
