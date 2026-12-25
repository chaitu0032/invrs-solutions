# Neural methods for the photon extractor

Read on 2026-12-25. Nothing here has been run. **Judgement** marks our own inference.

| Method | Spend GPU budget? | Why |
|---|---|---|
| CNN reparameterisation (Hoyer) | Yes, a few runs | Keeps the exact simulator gradient; adds almost no cost per step |
| Small shared-generator population | Only if a step costs under about 15 s | Several starts share the steps, so each gets few |
| Full GLOnets | No | Published runs used about 100,000 device evaluations per target |
| PINN / hPINN | No | No evidence it beats adjoint; hard in 3D at high index |
| PEDS surrogate | No, for now | Needs about 1,000 solver runs to train, for about 10 inputs |

## Why not a PINN or hPINN

- The best photonic case is one 2D problem, where hPINN only matched the solvers: objective 0.0517
  to 0.0528 over three starts, against 0.0523 (FDFD) and 0.0528 (FEM) [1].
- Its multipliers "could be expensive and inefficient for large-scale problems" [1]. Ours is 3D.
- In SNAP-DDM, PINN accuracy "rapidly deteriorates" as index and domain grow [2]. GaP is 3.31.
- **Judgement:** we already have an exact gradient from one differentiable simulation. A PINN would
  replace it with an approximate field that needs retraining as the design changes.

## Why not PEDS

- PEDS trains a network plus a coarse solver on accurate solver results. The hard Maxwell case is a
  2D unit cell with **10** hole widths as inputs. With about 1,000 training points and active
  learning its error was 19%, and its coarse solver alone was 124% wrong [3].
- **Judgement:** our design has thousands of free pixels. At the published 54 s per gradient step
  [4], 1,000 training runs would take about 15 hours, enough for about eight 120-step optimisations.
- A 19% error exceeds the 15% gap between the paper's 12.1 design and the 13.93 record.
- Our coarse solver is poor too: at 193 to 401 terms, two published designs score 36% to 58% of
  their published values (`../fidelity.json`).

## What we use instead (`sweeps/neural.py`)

**CNN reparameterisation.** In 116 structural problems, the CNN's best designs were best or near-best
in 99, against 66 for pixel MMA. The gain was mainly on large grids (at least 2^15 points); on small
ones it only equalled MMA. It used L-BFGS, which beat stochastic gradient descent [5]. Our design
region has 300 x 300 = 90,000 pixels, but four-way symmetry leaves about 11,000 independent ones.
The benchmark is structural stiffness, not resonant optics, so the gain may not carry over.

**Small population.** GLOnets used 100 devices per iteration for 1,000 iterations, and found that a
batch of 10 undersampled the space. 90% of its best devices matched or beat topology optimisation
given the same budget [6]. Our version has 4, then 2, then 1 members, so it is **not** a GLOnet:
it is a few coupled starts with early elimination.

**When the population stops being worthwhile (judgement).** It needs about 400 simulator calls:

| Cost per call | 1 s | 5 s | 15 s | 54 s |
|---|---|---|---|---|
| 400 calls | 0.1 h | 0.6 h | 1.7 h | 6.0 h |
| 100,000 calls (GLOnet size) | 28 h | 139 h | 417 h | 1,500 h |

Above about 15 s per call, spend the calls on three independent CNN or density runs instead.

## What would change this

- **PINN or PEDS:** a step cost that stays above 54 s, *and* a need to design many similar devices.
- **PEDS:** a coarse model that ranks our own near-optimal designs correctly to within about 2%.
- **More CNN runs:** beats density at equal steps in 2 of 3 seeds, as binary 1200-term scores.
- **Stop CNN runs:** all three seeds end below the density median on the same scores.

## Sources

1. Lu et al., hPINN: https://arxiv.org/abs/2102.04626
2. SNAP-DDM: https://arxiv.org/abs/2405.02351, quoted from our literature review, not re-read
3. Pestourie et al., PEDS: https://arxiv.org/abs/2111.05841 (extended data table 3)
4. invrs-gym paper, table 5, RTX 4090: https://arxiv.org/abs/2410.24132
5. Hoyer et al.: https://arxiv.org/abs/1909.04240 (code: google-research/neural-structural-optimization)
6. Jiang & Fan, GLOnets: https://arxiv.org/abs/1906.07843
