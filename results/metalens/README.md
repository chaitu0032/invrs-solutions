# Metalens

Design a 10 µm wide, 1 µm thick 1D lens (n = 2.4) that focuses 450, 550 and 650 nm light
2.4 µm above its surface. The eval metric is the smallest of the three focal intensity
enhancements for Ex polarisation; higher is better.

## Result

**Beats the leaderboard.** Official eval metric **28.636** with 100 nm minimum width and
spacing, against 19.955 for the best of the 21 leaderboard entries. It would rank first. It has
not been submitted.

![Design, response and leaderboard standing](metalens.png)

| Design | Official, default settings | RCWA, highest resolution | Finite elements | Width / spacing (px) | Floating solid islands |
|---|---|---|---|---|---|
| **Ours**, `design.csv` (seed 2, 6 px filter) | **28.636** | **26.81** | **27.04** | 5 / 5 | 7 |
| Ours, seed 6, 5 px filter | 28.648 | 24.50 | 25.07 | 5 / 5 | 6 |
| Ours, seed 0, 6 px filter | 28.522 | 26.52 | 27.20 | 5 / 5 | 5 |
| Ours, first record (`candidates/refine/min5px.npz`) | 27.921 | 26.52 | 26.80 | 5 / 5 | 5 |
| Leaderboard `230307_raelch_070nm` (listed as 19.955) | 20.146 | 20.56 | 20.52 | 3 / 4 | 10 |
| Leaderboard `240709_mfschubert_2b839ac4…` (listed as 18.801) | 19.139 | 17.94 | 18.05 | 5 / 5 | 8 |

**Why the main design is not the one with the highest official score.** Seed 6 scores 0.011
more, but part of that comes from the coarse default settings: both accurate methods put it near
25. Seed 2 gives up 0.04% of the official score and keeps about 27. `design.csv` is therefore
the seed 2 design.

- *Official* is the unmodified `challenges.metalens()` of invrs-gym 1.6.2 with its own
  `eval_metric`, in 64 bit, run remotely on 2026-12-25 (`official/scores.json`, and
  `official/first_record/` for the last three rows).
- *RCWA, highest resolution* uses 700 Fourier terms and one layer per pixel row, with the
  reduced solver's `symmetric` option.
- *Finite elements* is `fem_check.py` with 10 nm elements, or 6.7 nm for the first record.
- All columns give the worst of the three wavelengths. The official enhancements of our design
  are 30.14 / 30.00 / 28.64 at 450 / 550 / 650 nm.
- Width and spacing use the leaderboard's own `imageruler` call.

### Does the score depend on the simulation settings?

Somewhat. Worst-wavelength enhancement of our design, `symmetric` option:

| Fourier terms / layers | Score |
|---|---|
| 200 / 25 (below the default) | 25.73 |
| 280 / 25 (default) | 28.66 |
| 400 / 25 | 28.66 |
| 280 / 48 | 27.03 |
| 560 / 48 | 26.97 |
| 700 / 48 | 26.81 |
| 384 / 25, cell 22 µm wide instead of 16 µm | 27.93 |

The physical value is near 27, so the default settings flatter this design by about 6%, mainly
because 25 layers average pairs of pixel rows. The wider cell shows that the design does not rely
on the simulation's periodic copies of the lens. An early design optimised with 160 terms fell
from 28.9 to 11.8 at 280 terms and was discarded, so do not optimise below the default.

### Does an independent solver agree?

Yes. `fem_check.py` solves the same problem with finite elements (scikit-fem 12.0.2, quadratic
elements aligned to the pixels), so it has no Fourier truncation. It shares only the problem
definition with the RCWA solvers. For our design it gives 27.38 / 28.82 / 27.04 at
450 / 550 / 650 nm, against 26.81 / 28.66 / 27.02 from RCWA at the highest resolution. Over all
six designs in the table, the worst-wavelength values of the two methods differ by at most 2.6%.
Raw data is in `fem/`.

### How the design was made

1. `optimize` with `density_lbfgsb` from the challenge's own noisy initialiser, seed 2, on an
   RTX A4000: 209 s with three runs sharing the GPU. It gave 28.53 once binarised.
2. `refine --min-px 5` searched pixel moves for 150 s: 28.66 with the fast solver, 28.636
   officially.

```
python -m invrs_solutions.metalens.optimize --loss softmin --solver symmetric \
  --minimum-width 6 --betas 4 8 16 32 64 --steps 50 30 30 30 30 \
  --length-weights 0.005 0.02 0.05 0.15 0.4 --seed 2 --output s2.npz
python -m invrs_solutions.metalens.refine --input s2.npz --output refined.npz --min-px 5 \
  --max-seconds 150
python -m invrs_solutions.metalens.official_score --output scores.json design.csv
```

Versions: Python 3.12, jax 0.12.2, fmmax 1.7.1, invrs_gym 1.6.2, invrs_opt 0.12.1, imageruler
0.3.0. Refinement stops on a time limit, so a rerun may differ slightly from `design.csv`; the
scores of `design.csv` itself are reproducible.

The first record came from seed 0 with steps 40 25 25 25 25 and up to 240 s of refinement, all
run locally.

### Which methods work best?

A sweep over up to 8 random seeds, scored after binarisation and before the pixel refinement
with the `symmetric` option, which reads 27.95 for the first record:

| Method | Finished seeds | Best | Median |
|---|---|---|---|
| L-BFGS-B, 100 nm penalty, 6 px filter | 7 | 28.53 | 28.10 |
| L-BFGS-B, 100 nm penalty, 5 px filter | 7 | 28.46 | 28.22 |
| L-BFGS-B, no size limit | 4 | 28.53 | 28.39 |
| L-BFGS-B, doubled penalty | 7 | 27.31 | 26.40 |
| L-BFGS-B, challenge's own loss | 2 | 26.82 | 25.86 |
| Adam (rate 0.02), 100 nm penalty, 6 px filter | 8 | 26.84 | 26.45 |
| Neural reparameterisation, rate 0.005 | 3 | 17.65 | 13.33 |
| Neural reparameterisation, rate 0.002 | 3 | 17.73 | 6.27 |

- L-BFGS-B beat Adam on each of the seven seeds that both finished, with the same start, steps
  and penalty. Only one Adam learning rate was tried, so a tuned Adam could do better.
- The challenge's own loss raises the best wavelength at the expense of the worst one, which is
  the one that counts.
- The neural runs had two learning rates and one schedule, and were not tuned further.
- With the penalty, 25 of 37 designs already meet the 100 nm rule here. The others miss it by one
  pixel, which refinement repairs. Without the penalty, features shrink to one pixel.

Rankings: `candidates/sweep/ranking.json` and `ranking_adam.json`. The Adam rows in
`ranking.json` come from runs that a bug had cut short, so use `ranking_adam.json` instead.

### Limits

- Seven solid pieces of the design do not touch the substrate. The challenge does not forbid
  this, and the leaderboard designs above have 10 and 8 such pieces, but a real lens would
  need them supported.
- The design is tuned to the three target wavelengths; enhancement drops steeply between them.
- Without the length-scale limit, refinement reached 28.92 with the fast solver and 1 px
  features. That is not a valid record.
- Optimising with more layers would probably give a better physical lens. We kept the default
  settings because the benchmark is scored with them.

## Target: the invrs-gym leaderboard

Source: [`challenges/metalens/leaderboard.txt`](https://github.com/invrs-io/leaderboard/blob/main/challenges/metalens/leaderboard.txt),
read on 2026-12-25; 21 entries. Length scale is the smaller of minimum width and spacing,
at 20 nm per pixel. Top entries:

| Rank | Entry | Eval metric | Width / spacing (px) | Length scale |
|---|---|---|---|---|
| 1 | `230307_raelch_070nm` | 19.955 | 3 / 4 | 60 nm |
| 2 | `240709_mfschubert_2b839ac4…` | 18.801 | 5 / 5 | 100 nm |
| 3 | `240709_mfschubert_c38ec086…` | 18.377 | 5 / 5 | 100 nm |
| 4 | `240709_mfschubert_931bd1ee…` | 18.168 | 5 / 5 | 100 nm |
| 5 | `240709_mfschubert_42d5c870…` | 17.277 | 5 / 5 | 100 nm |

The challenge's default minimum width and spacing are 5 px (100 nm), so 18.801 is the mark
for a design that meets the length scale and 19.955 the mark for any design. The challenge
code defines `INTENSITY_ENHANCEMENT_LOWER_BOUND = 15.0` but does not use it, so there is no
official "solved" threshold.

Methods behind the entries:

- `raelch` and `mochen4` designs come from the
  [photonics-opt-testbed](https://github.com/NanoComp/photonics-opt-testbed/tree/main/RGB_metalens)
  (Chen et al., [JOSA B 41, A161, 2024](https://math.mit.edu/~stevenj/papers/ChenCh24.pdf)):
  filter-and-project topology optimisation with an epigraph maximin objective, starting from
  a uniform density of 0.5. Rasmus (`raelch`) used FEM. Mo (`mochen4`) used Meep, with beta
  starting at 8 and doubling each epoch, and length-scale constraints in the last two epochs.
- `mfschubert` designs were "generated by topology optimization using the FMMAX-backed
  metalens challenge" ([invrs-gym paper](https://arxiv.org/html/2410.24132)). We found no
  published optimiser settings for them.

No leaderboard or testbed design is used as a starting point for our runs.

## Published values and the reduced solver

Enhancement at 450 / 550 / 650 nm for the Rasmus 70 nm design:

| Source | 450 | 550 | 650 |
|---|---|---|---|
| Comsol, Table 3 of the invrs-gym paper | 21.1 | 20.2 | 21.2 |
| Meep, same table | 21.8 | 23.7 | 24.2 |
| FMMAX, same table | 20.0 | 21.2 | 22.8 |
| Official simulator, invrs-gym 1.6.2, our run | 20.15 | 21.06 | 22.45 |
| Our reduced solver, 280 terms, 25 layers | 20.15 | 21.06 | 22.45 |

## Method

With the official default spec there is no PML, incidence is normal and the lens is mirror
symmetric. The Ex problem then involves only even Hy harmonics, which shrinks the matrices
from 562 to 141 rows (`src/invrs_solutions/metalens/fast_solver.py`). It matches the official
simulator to within 0.001 on three designs at the default settings. The
`symmetric` option treats the tiny material loss approximately and agrees to about 0.1%.

| Loss and gradient, one design, full resolution | Time |
|---|---|
| Official challenge, RTX 4090, 32 bit (Table 5 of the invrs-gym paper) | 23.93 s |
| Reduced solver, this Mac, 64 bit, 2 threads | 7.3 CPU-s |
| Same with `symmetric`, during optimisation | 2 to 5 s elapsed, depending on load |
| `symmetric`, one cloud CPU thread (`bench/`) | 2.85 to 3.64 s elapsed |
| `symmetric`, RTX 5060 Ti (`bench/`) | 0.27 s, or 0.18 s per design in batches of 16 |

The official loss softens the minimum so much that it is close to a mean, and it stops the
gradient through its weights. Our runs therefore use a log-sum-exp loss with a scale of 1.

## Reproduce

Run `notebooks/metalens.ipynb` on a Colab GPU runtime, or `sweep.py` on any machine with a GPU or
many cores. The notebook is generated by `src/invrs_solutions/metalens/build_notebook.py`;
rebuild it after changing any module. It runs the same sweep that produced this result, but the
notebook itself has not been run on Colab. Expect about 2.5 hours: 2 hours of sweep, set by
`MINUTES`, plus installation, tests and official scoring. That is an estimate.
