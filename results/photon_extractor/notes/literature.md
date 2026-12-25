# Photon extractor: literature and settings

Read on 2026-12-25. Quoted numbers are as published; lines marked **Inference** are ours.

## Sources

- [P] Chakravarthi et al., Optica 7, 1805 (2020), read as arXiv v3 with supplement: https://arxiv.org/pdf/2007.12344
- [G] invrs-gym paper: https://arxiv.org/pdf/2410.24132
- [C] Gym challenge code: https://github.com/invrs-io/gym/blob/main/src/invrs_gym/challenges/extractor/challenge.py
- [L] Leaderboard scores: https://github.com/invrs-io/leaderboard/blob/main/challenges/photon_extractor/leaderboard.txt
- [O] invrs-opt (commit 49c2d76): https://github.com/invrs-io/opt
- [N1] Gym density example: https://github.com/invrs-io/gym/blob/main/docs/notebooks/optimization/basic_optimization.ipynb
- [N2] Gym levelset example: https://github.com/invrs-io/gym/blob/main/docs/notebooks/optimization/levelset.ipynb

## Original design method [P]

- In-house 3D FDFD solver for optimisation; MEEP (FDTD) for spectra.
- Design region 1.5 x 1.5 x 0.25 um; dipole 100 nm below the diamond-GaP interface; 637 nm.
- Objective: **minimax**. Maximise t, where t is below the flux of each of the x, y and z dipoles.
- Flux surface: 1.5 um square, 0.4 um above the device.
- Density and binarisation filters (Sigmund 2007) hold features to "around 50 nm".
- Not stated: optimiser algorithm, step count, filter radius, projection strength, continuation
  schedule, initial design.
- A full GaP slab gives 1.2x LDOS but 15% lower collection efficiency, so about the same collected
  flux as bare diamond.
- At 100 nm depth the gain is mainly collection efficiency, not LDOS. Larger footprints than
  1.5 um "show diminishing increase".

## Published values

| Quantity | Value | Source |
|---|---|---|
| Simulated NV enhancement, NA 0.7, (100) diamond, 100 nm depth | 15.7 (1.4x LDOS, 11x collection) | [P] |
| Best measured ZPL enhancement, single NV | 14-fold | [P] |
| Collected share of NV radiation: bare / slab / design | 1.8% / 1.6% / 20% | [P] |
| Gym eval metric, design from [P] | 11.3 | [G] sec. 3.7 |
| Gym eval metric, gym authors' design with 80 nm limits | 12.1 | [G] sec. 3.7 |
| Best leaderboard entry (`94f96099...`) | 13.931, width 10 px, spacing 10 px | [L] |
| All nine leaderboard entries | 11.338 to 13.931, all binarization_degree 1.0 | [L] |

Per-dipole flux enhancement (x / y / z) of the design from [P], from [G] Table 4:

| Solver | x | y | z |
|---|---|---|---|
| Meep, from [P] | 10.9 | 10.9 | 352 |
| FMMAX N=1200 | 8.37 | 8.72 | 182 |
| FMMAX N=2400 | 10.4 | 10.6 | 257 |
| FMMAX N=3000 | 10.7 | 10.8 | 274 |

## Metric definitions differ

- Gym metric [C]: sum of collected power over x, y, z dipoles divided by the same sum for bare
  diamond. The monitor is 1.5 um square, 0.4 um above the **oxide**.
- Gym loss [C]: minus the mean collected power. It is a sum objective, not the minimax of [P].
- The 15.7 in [P] is for an NV-oriented emitter seen through NA 0.7, so it is **not comparable**
  with the gym metric. Compare with 11.3, 12.1 and [L].
- The gym has no pass/fail target for this challenge: `metrics` in [C] returns values only.
- Fidelity matters: Table 4 shows lower N under-reports enhancement for that design. Score at the
  default 1200 terms before quoting against [G] or [L].

## Optimiser settings found

| Setting | Value | Source |
|---|---|---|
| `density_lbfgsb` example | beta=4, 65 steps (metagrating) | [N1] |
| `levelset_wrapped_optax` example | adam(0.1), penalty=1.0, 50 steps, routed binary start (power splitter) | [N2] |
| L-BFGS-B defaults | maxcor=20, line search max 100, ftol=0, gtol=0 | [O] `optimizers/lbfgsb.py` |
| Levelset defaults | init 50 steps of adam(0.1); constraint factor 1.15; smoothing 2 | [O] `parameterization/gaussian_levelset.py` |
| Values used in invrs-opt tests | density beta 2 or 4; adam 0.01 or 0.1; levelset penalty 1.0 | [O] `tests/` |
| Challenge initial density | mean 0.5, noise amplitude 0.1, four reflection symmetries | [C] |
| Gradient step time, N=1200 | 54.00 s single; 59.60 s for a batch of 4 (RTX 4090) | [G] Table 5 |

- [N1] warns that `density_lbfgsb` "generally does not" give binary designs and that a different
  optimiser is needed for those.
- [O] docstring: levelset gradients exist only at feature edges and the topology generally does not
  change, so the starting topology matters.
- No published step count, beta or optimiser for the gym's own extractor designs was found. [G]
  says only "topology optimization with 80 nm minimum length scale constraints".

## Traps in the filter-project code [O]

- The latent density is Gaussian-filtered (FWHM = mean of minimum width and spacing), then passed
  through tanh(beta x).
- `init` inverts only the tanh, **not the filter**. **Inference:** each new beta stage started from
  the previous density blurs it again, so expect a loss jump at every stage change. Passing latents
  forward avoids this; otherwise use few stages.

## Published designs, by inspection (no simulation)

Measured from the nine [L] files over the 1.5 um design region:

- All nine have the full four-reflection symmetry and solid GaP at the centre.
- GaP fill fraction is 0.30 to 0.46; the best entry has 0.316.
- Common shape: a compact central island, roughly 0.5 to 0.6 um across by eye, often with small
  holes or a scalloped edge, then a gap, then outer pieces near the ring or corners.
- **Inference:** a central island plus an outer ring or corner blocks is a sensible levelset start.
  Starting from a leaderboard file would make the result a refinement of published work; say so if
  that is ever done.

## Not verified

- Optica's typeset version (only arXiv v3 was read).
- Whether the authors used beta continuation or several seeds; nothing found states it.
