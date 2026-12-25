# Diffractive splitter

Split a normally incident plane wave (632.8 nm) into 7 x 7 equal beams with a patterned
silica layer: 7.2 µm period, minimum feature 400 nm (10 px).

**Result: 0.7415.** The best published design scores 0.5964, so ours would rank first of
25. The leaderboard's own scorer, simulations with up to 1800 terms and an independent FDTD
solver confirm the lead. The gym defines no threshold for a solution.

![Pattern and transmitted orders of the best design](design.png)

## Results

All scores come from the unmodified challenge in 64-bit. All designs are binary and meet
the 10 px minimum width and spacing with periodic boundaries.

| Design | Start | Eval metric, 1000 terms (leaderboard) | Eval metric, 800 terms (gym default) | Total efficiency | Uniformity error |
|---|---|---|---|---|---|
| `polish_seed2_rank01` | polished sweep design, seed 2 | **0.7415** | 0.7333 | 0.7668 | 0.0331 |
| `polish_seed2_rank03` | polished sweep design, seed 2 | 0.7389 | 0.7312 | 0.7709 | 0.0415 |
| `sweep_seed2_rank01_minimax` | sweep, seed 2 | 0.7381 | 0.7335 | 0.7673 | 0.0380 |
| `sweep_seed2_rank03` | sweep, seed 2 | 0.7379 | 0.7339 | 0.7708 | 0.0426 |
| `sweep_seed1_rank05` | sweep, seed 1 | 0.7378 | 0.7273 | 0.7727 | 0.0451 |
| `sweep_seed1_rank07` | sweep, seed 1 | 0.7364 | 0.7293 | 0.7741 | 0.0487 |
| `sweep_seed3_rank08_minimax` | sweep, seed 3 | 0.7332 | 0.7207 | 0.7605 | 0.0359 |
| `sweep_seed4_rank08_minimax` | sweep, seed 4 | 0.7329 | 0.7272 | 0.7676 | 0.0452 |
| `sweep_seed3_rank07_minimax` | sweep, seed 3 | 0.7286 | 0.7196 | 0.7861 | 0.0731 |
| `sweep_seed4_rank05_minimax` | sweep, seed 4 | 0.7227 | 0.7167 | 0.7759 | 0.0685 |
| `pilot_seed0_rank01` | global search, seed 0 | 0.7069 | 0.7179 | 0.7660 | 0.0772 |
| `pilot_seed0_rank02` | global search, seed 0 | 0.7028 | 0.7178 | 0.7734 | 0.0913 |
| `neural_seed0` | neural, seed 0 | 0.6692 | 0.6796 | 0.7330 | 0.0870 |
| `neural_seed1` | neural, seed 1 | 0.6617 | 0.6745 | 0.7348 | 0.0995 |
| published best (40b6a186) | - | 0.5964 | 0.6082 | 0.6405 | 0.0689 |

Efficiency and uniformity error are at 1000 terms. The files are in `designs/`, the
complete metrics in `summary.json` and `logs/`.

The leaderboard's unmodified scorer (repository `invrs-io/leaderboard`, commit `ed27c5c`,
fresh environment, CPU) gives the same scores in one run for all rows except
sweeps 3 and 4, which it has not scored:
`logs/official_scores.json`. To repeat it, see
[the main README](../../README.md#score-a-design-yourself).

The lead does not come from too few Fourier terms (64-bit):

| Fourier terms | Best design | Before polishing | `pilot_seed0_rank01` | Published best | Lead of the best design |
|---|---|---|---|---|---|
| 1000 | 0.7415 | 0.7381 | 0.7069 | 0.5964 | 0.1451 |
| 1200 | 0.7339 | 0.7326 | 0.7054 | 0.5905 | 0.1433 |
| 1400 | 0.7346 | 0.7333 | 0.7042 | 0.5892 | 0.1455 |
| 1500 (separate runs without our modules) | 0.7357 | - | 0.7040 | 0.5890 | 0.1468 |
| 1600 | 0.7365 | 0.7349 | 0.7039 | 0.5892 | 0.1473 |
| 1800 | 0.7360 | 0.7344 | 0.7029 | 0.5884 | 0.1476 |

The best design was optimised with 1000 terms, so part of its score belongs to that
setting: it loses 0.0055 at 1800 terms, less than the published design (0.0080).
Polishing gained 0.0034 at 1000 terms and 0.0015 at 1800, but nothing at 800.

Another formulation of the solver (`POL_FOURIER`, 1000 terms) gives 0.7386 for the best
design and 0.7068 for `pilot_seed0_rank01`. The published design and
`sweep_seed2_rank01_minimax` could not be scored with it, because the GPU's eigenvalue
solver failed with an internal error.

An independent solver (Meep, finite-difference time-domain) also confirms the lead. The
values are extrapolated to zero grid spacing, from two grids (40 and 20 nm) for our designs
and from three (also 13 nm) for the published one, where the third grid changed the metric
by only 0.0001. The estimated errors of the metric are 0.003 (ours) and 0.0002 (published),
far below the lead (`logs/fdtd_*.json`):

| | Best design | `pilot_seed0_rank01` | Published best | Lead of the best design |
|---|---|---|---|---|
| Eval metric, FDTD | 0.725 | 0.690 | 0.587 | 0.138 |
| Eval metric, gym with 1800 terms | 0.736 | 0.703 | 0.588 | 0.148 |
| Total efficiency, FDTD | 0.7661 | 0.7656 | 0.6382 | 0.128 |
| Total efficiency, gym with 1800 terms | 0.7665 | 0.7658 | 0.6382 | 0.128 |

The total efficiencies agree. The metric is about 0.01 lower in FDTD for both of our designs,
and 0.002 lower for the published one. The difference is in the uniformity error, which
depends only on the weakest and the strongest order.

## Method

1. `methods/global_search.py`: 6144 designs from random starts, optimised with a fast
   slice model that is calibrated with a few full simulations.
2. `methods/minimax.py`: improves the weakest orders without the size limits. Sweeps 1 and
   2 also ran this for two of their eight starts, sweeps 3 and 4 for all eight.
3. `methods/boundary_search.py`: makes the design manufacturable, then moves its edges
   with a linear program on the derivatives of all 49 orders (reverse mode), and keeps
   only changes that improve the simulated metric. First 4 minutes at 800 terms for eight
   designs, then 20 minutes at 1000 terms for the best two.
4. Polishing: six cycles of a few minimax steps and a new
   boundary search. A cycle counts only if the manufacturable design is better.

All designs come from our own random starts. The best one is from seed 2, whose
commands are below. One sweep takes about 2 h and
the polishing half an hour per design on an RTX 3090. The best designs of the four sweeps score
0.7378, 0.7381, 0.7332 and 0.7329. The pilot run used 1024 designs, no minimax and no
polishing; it took 16 minutes on a TITAN RTX.

The commands of the best design, with the settings we used on a GPU. Each minimax step writes `best_any.json`, and each
boundary search `best_feasible.json`:

```sh
M=invrs_solutions.diffractive_splitter.methods
python -m $M.global_search --seed 2 --num-designs 6144 --rounds 4 --evals-per-round 16 --top-k 24 \
  --max-seconds 2100 --out run/search
# For the best starts of the search, here rank01
python -m $M.minimax --init run/search/candidates/rank01.json --max-seconds 240 --out run/minimax
python -m $M.boundary_search --init run/minimax/best_any.json --out run/screen --num-terms 800 \
  --iterations 2000 --max-seconds 240 --seed 2
python -m $M.boundary_search --init run/screen/best_feasible.json --out run/final --num-terms 1000 \
  --iterations 2000 --max-seconds 1200 --seed 2
# Polishing, cycles 1 to 6 with 3, 6, 12, 3, 6, 12 minimax iterations; each starts from the best design so far
python -m $M.minimax --init run/final/best_feasible.json --num-terms 1000 --iterations 3 \
  --max-seconds 300 --out run/cycle1/minimax
python -m $M.boundary_search --init run/cycle1/minimax/best_any.json --out run/cycle1 --num-terms 1000 \
  --iterations 2000 --max-seconds 240 --seed 1
```

What did not work: density optimisation without a penalty on partly filled pixels. It
reached up to 0.79 with such pixels, but 0.02 or less once made binary; the best
design of that sweep reached 0.279 after level-set refinement and was not feasible.

## Target

`eval_metric = total_efficiency * (1 - uniformity_error)`. The gym (1.6.2) defines no
threshold for a solution, so we compare with the
[leaderboard](https://github.com/invrs-io/leaderboard/tree/main/challenges/diffractive_splitter)
(24 designs, all by one author, methods not described). The top five are:

| Rank | Design | Eval metric | Total efficiency | Uniformity error | Min. feature |
|---|---|---|---|---|---|
| 1 | 40b6a186 | 0.5964 | 0.6405 | 0.0689 | 400 nm |
| 2 | f2e31f79 | 0.5868 | 0.6653 | 0.1181 | 400 nm |
| 3 | 40a0afd0 | 0.5840 | 0.6790 | 0.1399 | 400 nm |
| 4 | 6ebeb726 | 0.5829 | 0.6823 | 0.1458 | 480 nm |
| 5 | 101ce97d | 0.5801 | 0.6169 | 0.0597 | 400 nm |
| 24 | ad716b6f | 0.4990 | 0.6624 | 0.2466 | 600 nm |

The leaderboard scores binary designs with 1000 Fourier terms in 64-bit; only results at
these settings are comparable. `reference/notes.md` has the analysis of all 24 designs.
Published designs were studied for ideas only, and no run starts from one.

## Calibration

Our setup reproduces the published best score: 0.596398 at 1000 terms in 64-bit.
The same design in 32-bit with fewer terms:

| Fourier terms | Eval metric |
|---|---|
| 200 | 0.150 |
| 300 | 0.352 |
| 400 | 0.537 |
| 500 | 0.584 |

Below about 500 terms a simulation is therefore not a usable proxy for the score.

## Notes

- The gym documentation says TM, but its code (`POLARIZATION = "TE"`) and the
  [paper](https://arxiv.org/abs/2410.24132) use TE. We follow the code.
- `notebooks/diffractive_splitter.ipynb` contains steps 1 and 3. Its preset `reproduce`
  repeats the run that found `pilot_seed0_rank01`. On a TITAN RTX it took 30 minutes and
  gave 0.7054 (11 and 10 px). It is not identical to 0.7069, because rounding differs
  between runs on a GPU. The preset `wide` has the settings of the sweeps; it was not run
  as a notebook. With `SEED = 2` they gave `sweep_seed2_rank03` (0.7379).
- `levelset_lbfgsb` needs about 14 GB for this challenge. `levelset_memory.py` replaces
  the responsible function by a separable one that gives the same values and gradients.
  Only the baseline and the `minimax` method use it.
