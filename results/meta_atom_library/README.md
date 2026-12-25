# meta_atom_library

Design 8 TiO2 meta-atoms (400 nm pitch, on SiO2) that, with optimal 90 degree
rotations, form a metagrating with high relative diffraction efficiency for both
circular polarisations. The eval metric is the lowest relative efficiency over
450-650 nm and both polarisations; higher is better.

## Status

**0.9795 at 12/13 px**, above all 42 published entries: the best one scores 0.9514 and
measures 10/11 px, and the best that measures at least 12 px scores 0.9237. The result is
confirmed by the leaderboard's own scorer. A different solver, Meep, supports the ranking
but is not fully converged, see below.

| | Our design |
|---|---|
| Eval metric (300 terms, 11 wavelengths) | 0.9795 |
| Eval metric at the challenge's default simulation settings | 0.9795 |
| Measured width/spacing | 12/13 px (12 px required) |
| The same without tolerance for edge pixels | 12/12 px (published record: 9/9 px) |
| Mean relative efficiency | 0.9822 |
| Mean absolute efficiency | 0.8129 |
| Thickness | 0.638 um |

The leaderboard's unmodified scorer (commit `ed27c5c`)
gives 0.979532 at 12/13 px, the same as our evaluator to within 1e-8. Our evaluator
scores the published record design at 0.951385, against 0.951393 on the leaderboard.

The margin over the record is 0.028. The solver's own error is smaller: for atoms this
symmetric, both circular polarisations should give the same efficiency, and its values at
300 terms differ by up to 0.0008.

Files: `design.json`, `design.png`, `summary.json`. How the design was made, on cloud
CPUs:

1. `pool.py` (seeds 2000-2019, 3000-3019 and 4000-4019) simulated random
   atoms at 100 terms, 11 wavelengths and 11 thicknesses, in three jobs of about an hour
   with 20 processes. With seed 1013 from an earlier job, there are 14,896 distinct atoms.
2. `select_atoms.py` (seed 0) searched the 14,398 atoms that pass the size
   check without tolerance for the best 8 and their thickness, in 7 minutes. Evaluated at
   the leaderboard's settings, all 20 libraries we tried beat the published record, with
   0.9604 to 0.9709.
3. `polish.py` refined two that share no atom, with 0.9697 and 0.9707, and
   continued with the second: each round, the adjoint gradient proposes small edits of each
   atom, and a combination is accepted only if it raises the simulated metric and passes the
   12 px check. It took 19 rounds at 100 terms, 13 at 200 and 7 at 300. The whole job, with
   evaluation, took 58 minutes with 18 processes.

The leaderboard's check tolerates notches of 1-2 px at edges. Our edits have to pass
without any tolerance, because an earlier design (0.9524) exploited it and had rough
edges.

## Cross-check with a different solver

`crosscheck_fdtd.py` simulates each atom with the time-domain solver Meep and computes
the metagrating from its transmissions with separate code. The lowest relative efficiency
over the 11 wavelengths, with the mean in brackets:

| Solver and setting | Our design | Published record |
|---|---|---|
| Challenge's solver, 300 terms | 0.9795 (0.982) | 0.9522 (0.974) |
| Challenge's solver, 600 terms | 0.9796 (0.982) | 0.9522 (0.974) |
| Meep, 50 cells per um | 0.9386 (0.976) | 0.9222 (0.959) |
| Meep, 80 cells per um | 0.9734 (0.982) | 0.9430 (0.969) |
| Meep, extrapolated from both grids | 0.9514 (0.980) | 0.9041 (0.964) |

These values average the two circular polarisations, so they are up to 0.001 above the
eval metric. Our design leads at every setting, and at 80 cells per um Meep is within
0.007 of the challenge's solver at each wavelength for our design. The limits:

- Meep is not converged. For a plain film, whose transmission is known exactly, its error
  at 80 cells per um is 0.07 (median over wavelengths) and up to 0.18.
- The extrapolation assumes errors that fall smoothly with the grid spacing. That fails near
  sharp resonances, such as that of one of our atoms at 650 nm, which sets our 0.9514.
- The ranking on the coarse grid is not reliable: our previous design (0.9734 by the
  leaderboard's scorer) got 0.8881 there, below the record, but 0.9586 on the finer grid.

## Target: the invrs-io leaderboard

Source: `challenges/meta_atom_library/leaderboard.txt` in
[invrs-io/leaderboard](https://github.com/invrs-io/leaderboard), commit `ed27c5c`
(42 entries, all submitted by @mfschubert). Metrics are rounded to four decimals.
"Declared" is the minimum width/spacing stored in the solution file, "measured" is
the leaderboard's own measurement; 1 px is 5 nm.

| Rank | Solution | Eval metric | Declared px | Measured width/spacing px |
|---|---|---|---|---|
| 1 | `241024_mfschubert_a522d59b...` | 0.9514 | 9 | 10/11 |
| 2 | `241024_mfschubert_81b52336...` | 0.9504 | 9 | 10/11 |
| 3 | `241024_mfschubert_a5cc9f3c...` | 0.9493 | 9 | 9/14 |
| 4 | `241024_mfschubert_f2b78c5e...` | 0.9464 | 9 | 10/12 |
| 5 | `241024_mfschubert_d3330fbf...` | 0.9457 | 9 | 10/12 |
| 14 | `240812_mfschubert_finetuned_chen_00` | 0.9183 | 12 | 9/10 |

The challenge itself declares 12 px. The best entry that also does so scores 0.9237,
which is the like-for-like target for a 12 px design.

Methods, from section 3.3 of the invrs-gym paper
([arXiv 2410.24132](https://arxiv.org/abs/2410.24132)):

- `240812` entries: designs from Chen et al. "were fine-tuned using a level-set method".
- Other designs made for the paper: "topology optimization, random initialization, and
  length scale constraints from 50 nm to 120 nm".
- The optimiser name, beta, step count, number of seeds and training loss are not
  stated for this challenge.

The gym defines no pass/fail criterion for this challenge, so we report the metric and
its rank rather than "solved". The title of the paper behind the challenge
([Chen et al. 2023](https://www.nature.com/articles/s41467-023-38185-2)) claims
"broadband 90% relative diffraction efficiency", a natural informal threshold.

## Method

The atoms are simulated independently of each other, so our design starts from a
search over single atoms: `pool.py` generates and simulates atoms that meet 12 px, and
`select_atoms.py` chooses the best 8 and their thickness. `polish.py` can
refine it: the adjoint gradient proposes small edits of each atom, and only compliant
combinations that raise the simulated metric are accepted.

Searches run on cloud CPUs. We measured 0.252 s per design-step (100 terms, 6
wavelengths) with 34 processes on an E5-2697 v4 machine, against 4.0 s on an RTX 3090.

Gradient-based search over whole libraries:

1. `sweep.py`: random seeds, Adam on a filtered latent density with a
   rising projection strength. The `relative` loss is a p-norm of the shortfall in
   relative efficiency, because the default gym loss targets absolute efficiency.
2. `levelset.py`: level-set L-BFGS-B polish at all 11 evaluation wavelengths, simulated
   one at a time and recomputed in the backward pass to limit GPU memory.
3. `evaluate.py`: leaderboard settings (300 Fourier terms, 11 wavelengths, 64-bit) on
   the binarised design, with length scales measured by `imageruler`.

`optimize.py` (single-stage invrs-opt baselines) and `continuation.py` (L-BFGS-B with
staged beta) serve smaller local runs. No published design is used as a starting point.

## Running

- CPU: the settings of our jobs, with `PYTHONPATH=src` and `JAX_DEFAULT_MATMUL_PRECISION=highest`. The time limits
  depend on the machine.

  ```sh
  M=invrs_solutions.meta_atom_library
  # One process per core, each with its own seed
  python -m $M.pool --output pools/pool_2000.npz --num-random 1300 --seed 2000 --workers 1 \
    --batch-size 4 --num-terms 100 --num-thicknesses 11 --max-seconds 3000
  python -m $M.select_atoms pools/pool_*.npz --output-dir select --strict --starts 1024 \
    --exchanges 24 --workers 11 --top 20
  # Then again from the result, with 200 terms and 1800 s, and with 300 terms and 3600 s
  python -m $M.polish --init <library>.json --output-dir coarse --num-terms 100 --score-terms 100 \
    --steps 1 --penalties 0.1 --levelset-seconds 1 --rounds 500 --patience 5 --edits-per-atom 36 \
    --refine-seconds 2700 --workers 18
  python -m $M.evaluate coarse/params.json --output metrics.json
  # Cross-check for every wavelength; the second command needs Meep, for atoms bare, film and 0 to 7
  python -m $M.crosscheck_rcwa design.json --num-terms 300 --wavelength 0.45 --output data/rcwa_300_0.45.npz
  python -m $M.crosscheck_fdtd data/rcwa_300_0.45.npz --atom 0 --resolution 80 --output data/fdtd_80_0.45_0.npz
  python -m $M.crosscheck_compare data --output crosscheck.json
  ```

- GPU: `notebooks/meta_atom_library.ipynb` runs the same steps (pool, selection,
  refinement, evaluation) with embedded copies of the modules; `build_notebook.py`
  generates it. It first checks that the evaluator reproduces the published 0.9514 within
  0.001, and estimates its duration. We ran it end to end only with tiny settings
  (`MAL_QUICK=1`, 10 minutes on an RTX 2080 Ti), never in full. From that run we expect
  about 4 hours for the full one: 67 minutes for the pool, at most 135 for the refinement
  and 17 for evaluations, plus selection and setup. Its pool uses another seed, so it will
  give a different design.
- Local: `src/invrs_solutions/meta_atom_library/run.sh <module> --help`. Threads are
  capped and a lock allows only one simulation at a time. Do not run `levelset`
  locally on a machine with little free memory.
