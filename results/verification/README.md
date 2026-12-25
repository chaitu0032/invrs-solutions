# Record designs and their verification

Five of our full-size designs score above every entry of the leaderboard. They are the ones we submit to it, and they
are in [../ceviche](../ceviche/README.md). All scores come from the leaderboard's unmodified `eval.py`, commit
`ed27c5c`, and all sizes are measured with **nothing ignored**:

| Challenge | Ours | Width/spacing | Best published | Its width/spacing | Entry |
|---|---|---|---|---|---|
| ceviche_waveguide_bend | **0.93852** | 10/10 px | 0.65479 | 10/10 px | `220608_mfschubert_waveguide_bend_schubert_00` (archived) |
| ceviche_mode_converter | **0.93108** | 8/8 px | 0.90951 | 6/6 px | `230115_ianwilliamson_converter_generator_circle_6_x47530832_w65_s909` (current) |
| ceviche_beam_splitter | **0.46074** | 10/10 px | 0.10311 | 10/10 px | `220608_mfschubert_beam_splitter_schubert_00` (archived) |
| ceviche_power_splitter | **0.09425** | 8/8 px | 0.00904 | 2/7 px | `240812_mfschubert_gym_levelset_example` (current) |
| ceviche_wdm | **0.57677** | 10/10 px | 0.15059 | 10/10 px | `220608_mfschubert_wdm_schubert_00` (archived) |

This file covers the first four. The wdm has its own page: [wdm/README.md](wdm/README.md).

"Best published" is the best score the leaderboard has ever listed. For the mode converter, that entry's 6 px features
are below the challenge's minimum of 8 px. The best published one that meets the minimum,
`230115_ianwilliamson_converter_generator_circle_8_x47530832_w50_s956`, scores 0.85359.

The independent finite-element solver agrees. Each range covers edges as drawn and smoothed:

| Challenge | Ours, official | Ours, finite elements | Best published, official | Best published, finite elements |
|---|---|---|---|---|
| ceviche_waveguide_bend | 0.9385 | 0.9327 to 0.9335 | 0.6548 | 0.6182 to 0.6199 |
| ceviche_mode_converter | 0.9311 | 0.9229 to 0.9275 | 0.9095 | 0.9116 to 0.9119 |
| ceviche_mode_converter, 8 px entry | - | - | 0.8536 | 0.8403 to 0.8670 |
| ceviche_beam_splitter | 0.4607 | 0.4423 to 0.4447 | 0.1031 | 0.1023 to 0.1320 |
| ceviche_power_splitter | 0.0942 | 0.0933 to 0.0941 | 0.0090 | not possible, grey pixels |

- The mode converter's lead over the 6 px entry is small: 0.022 officially, and 0.011 to 0.016 with finite elements.
- All 105 trust checks passed. The power splitter with smoothed edges is judged "mixed": a weak back-reflection
  is 8.9 dB higher, as in its rough version.
- Our designs are binary and keep every fixed pixel and the required symmetry. The published bend and beam
  splitter break the symmetry in a few pixels; the published beam splitter and power splitter also break fixed ones.
- The leaderboard's power splitter has 470 grey pixels, so the finite-element solver, which needs sharp
  outlines, could not check it.
- Two other full-size demultiplexers of ours score 0.85 and 0.87 but are not claimed: see [wdm/README.md](wdm/README.md).
- The comparison covers the leaderboard's current and archived entries, not every published design.

Data: [clean/official_eval.txt](clean/official_eval.txt), [clean/design_checks.txt](clean/design_checks.txt)
(`length_none` is the size with nothing ignored, and `ours_clean` our design), [fem_check/clean](fem_check/clean).

## Rough versions

The submitted designs were made from earlier ones, which score higher but have one-pixel roughness at their edges. The
challenge's own check ignores such roughness at the edges of large features and gives 8/8 px. With nothing ignored,
they measure 1/1 px. **We do not claim these scores.** The submitted designs were made by enforcing the stricter rule at
every step. Three start from the rough design here, and the bend from the design before it, `be0d`.

| Challenge | Rough | Submitted |
|---|---|---|
| ceviche_waveguide_bend | 0.97675 | **0.93852** |
| ceviche_mode_converter | 0.93776 | **0.93108** |
| ceviche_beam_splitter | 0.47245 | **0.46074** |
| ceviche_power_splitter | 0.09468 | **0.09425** |

The rough versions are in the `rough` folders of [../ceviche](../ceviche/README.md#rough-versions). Other runs named below
are not included. Their scores: [refined_official_scores.csv](refined_official_scores.csv) and
[beam_splitter_official_scores.csv](beam_splitter_official_scores.csv). The rest of this page is about them and the
designs before them.

## How the rough designs were made

All four designs come from pixel-by-pixel refinement of earlier designs of ours, with seed 0:

| Challenge | Refined run | SHA-256 of `params_binary.npz` | Starting design | Score of the start |
|---|---|---|---|---|
| waveguide_bend | `refine-s0-1224-230435-9d14` | `e34633742f9e0ea4...` | `generator_circle8-s0-1225-024424-be0d` | 0.8877 |
| mode_converter | `refine-s0-1224-231927-dc86` | - | `generator_circle8-s0-1224-221200-418c` | 0.6489 |
| mode_converter, continued | `refine-s0-1225-020027-7af0` | `d8326a3daa96deba...` | `refine-s0-1224-231927-dc86` | 0.8554 |
| power_splitter | `refine-s0-1224-232357-3a0b` | - | `generator_circle8-s0-1225-030416-3aeb` | 0.0422 |
| power_splitter, continued | `refine-s0-1225-020641-1d9d` | `013231dfed38fce5...` | `refine-s0-1224-232357-3a0b` | 0.0889 |
| beam_splitter | `refine-s0-1225-021454-559a` | `417ada7ab451ae76...` | `generator_circle8-s2-1225-003857-dfd4` | 0.4485 |

```
python -m invrs_solutions.refine ceviche_<device> --init-from <starting design>/params_binary.npz \
  --max-simulations <n>
```

`<n>` is 5 for the bend, 5 then 10 for the mode converter, 3 then 6 for the power splitter, and 7 for
the beam splitter. The bend ran on a CPU; the others used the GPU solver (`INVRS_SOLVER=cudss`) and
stopped on a time limit after those rounds. These
commands have not been rerun yet. The mode converter's start came from
`generator ceviche_mode_converter --brush-size 8 --plan 20@10 --patience 8 --kick 0.03 --objective auto
--max-flip 0.01`, run on the GPU from `generator_circle8-s0-1225-030129-0b8a`.

The beam splitter's start is one of 18 runs of one sweep: the command below with
`--seed 2`. With `--seed 0` it gives the best design before refinement,
`generator_circle8-s0-1225-001618-f768` (0.44984, 9/10 px). These runs used the GPU and started from
our refined lightweight design `refine-s0-1224-231507-1312`, which scores 0.4607 on the lightweight
challenge. All 18 runs of that sweep beat the leaderboard's best, with scores from 0.31 to 0.45.

```
INVRS_SOLVER=cudss python -m invrs_solutions.generator ceviche_beam_splitter --brush-size 8 \
  --plan 150@10 --patience 8 --kick 0.03 --objective auto --max-flip 0.01 --beta 8 --seed 0 \
  --init-from <refined lightweight design>/params_binary.npz
```

The published code does not repeat these runs exactly. A later change made the limit on
changed pixels shrink with the learning rate, which alters any run that rewinds, as the `--seed 0` run does.

# First record designs

The refinements above started from these two. On 2026-12-25 these full-size designs scored above the best leaderboard entries, with the
leaderboard's own scoring function applied to its designs and ours in the same job:

| Challenge | Ours | Width/spacing | Leaderboard best | Width/spacing | Entry |
|---|---|---|---|---|---|
| ceviche_waveguide_bend | **0.88766** | 9/8 px | 0.65479 | 10/10 px | `220608_mfschubert_waveguide_bend_schubert_00` (archived) |
| ceviche_power_splitter | **0.04221** | 8/8 px | 0.00904 | 9/8 px | `240812_mfschubert_gym_levelset_example` (current) |

All four are fully binary. The challenge's minimum width and spacing are 8 px. Higher is better:
the leaderboard's README and the gym's `eval_metric` documentation both say so. The best bend on
the current leaderboard scores -1.2504; the archived one is the harder comparison.

**Limits of the claim.** The comparison covers the leaderboard repository's current and archived
entries, not every published design. The
power splitter's margin is small: losing about 0.018 of the power in one port would remove it.

## Evidence

- [like_for_like_waveguide_bend.csv](like_for_like_waveguide_bend.csv),
  [like_for_like_power_splitter.csv](like_for_like_power_splitter.csv): scoring function of
  invrs-io/leaderboard at commit `b86a712`, unchanged; invrs-gym 1.6.2, ceviche 0.1.3,
  ceviche-challenges 1.0.2, imageruler 0.3.0, jax 0.12.2, 64-bit, default simulation settings.
- The same function gives these leaderboard bests for the other three full-size challenges, which
  ours do not beat yet: mode_converter 0.85359 (8/8 px), wdm 0.15059 (10/10 px) and beam_splitter
  0.10311 (10/10 px). See the `like_for_like_*.csv` files.
- [stock_solver_rescore.txt](stock_solver_rescore.txt): a second scoring from the saved files with
  the original ceviche solver, on Linux. It also covers mode_converter (0.5209, below the 0.8536
  record) and five designs for the lightweight challenges.

## Independent finite-element check

The submitted designs are covered above. This table holds the four rough ones, an earlier 10/10 px beam
splitter of ours and the leaderboard's best one (all 90 trust checks passed):

| Design | Pixel edges | Largest change in a main port's power | Official metric | From finite elements | Verdict |
|---|---|---|---|---|---|
| waveguide_bend | as drawn | 0.0005 | 0.9767 | 0.9725 | agrees |
| waveguide_bend | smoothed | 0.0002 | 0.9767 | 0.9753 | agrees |
| mode_converter | as drawn | 0.0003 | 0.9378 | 0.9352 | agrees |
| mode_converter | smoothed | 0.0007 | 0.9378 | 0.9311 | agrees |
| power_splitter | as drawn | 0.0001 | 0.0947 | 0.0945 | agrees |
| power_splitter | smoothed | 0.0004 | 0.0947 | 0.0939 | mixed |
| beam_splitter | as drawn | 0.0018 | 0.4724 | 0.4573 | agrees |
| beam_splitter | smoothed | 0.0014 | 0.4724 | 0.4593 | agrees |
| beam_splitter, 10/10 px | as drawn | 0.0021 | 0.4463 | 0.4269 | agrees |
| beam_splitter, 10/10 px | smoothed | 0.0017 | 0.4463 | 0.4408 | agrees |
| beam_splitter, leaderboard's best | as drawn | 0.0031 | 0.1031 | 0.1320 | agrees |
| beam_splitter, leaderboard's best | smoothed | 0.0039 | 0.1031 | 0.1023 | agrees |

The power splitter's second verdict is mixed because smoothing the edges raises a weak back-reflection by 8.8 dB at
one wavelength, to 0.0009 of the input power. All values of ours stay above the leaderboard's best. For the beam
splitter this holds within the finite-element solver too: 0.427 or more against at most 0.132. Data:
[fem_check/refined](fem_check/refined),
[fem_check/refined_beam_splitter](fem_check/refined_beam_splitter) and
[fem_check/published_beam_splitter](fem_check/published_beam_splitter).

### First record designs

A separate solver (NGSolve 6.2.2608, high-order finite elements, own mesh, sources and monitors)
agrees with Ceviche on both designs. The last column applies the challenge's formula to the
finite-element powers. It is a cross-check, not an official score.

| Design | Pixel edges | Largest change in a main port's power | Official metric | From finite elements |
|---|---|---|---|---|
| waveguide_bend | as drawn | 0.0008 | 0.8877 | 0.8909 |
| waveguide_bend | smoothed | 0.0005 | 0.8877 | 0.8924 |
| power_splitter | as drawn | 0.0015 | 0.0422 | 0.0394 |
| power_splitter | smoothed | 0.0041 | 0.0422 | 0.0348 |

All values stay above the leaderboard's best (0.6548 and 0.0090). Powers changed by at most 0.00002
between the two finest meshes, and all trust checks passed, such as energy balance and a straight
waveguide. The leaderboard's bend and power splitter were not run through this solver. Data:
[metric.csv](fem_check/metric.csv), [power.csv](fem_check/power.csv),
[trust.csv](fem_check/trust.csv), [levels.csv](fem_check/levels.csv). Code: `scripts/fem/`.

## How to reproduce

Seed 0 throughout. No published design was used as a starting point.

| | waveguide_bend | power_splitter |
|---|---|---|
| Design | `generator_circle8-s0-1225-024424-be0d` | `generator_circle8-s0-1225-030416-3aeb` |
| SHA-256 of `params_binary.npz` | `b656de7ffecc5b38...` | `78a8ff99ec693249...` |
| 1. Density run, 40 nm | `density_lbfgsb-s0-1225-014839` | `density_lbfgsb-s0-1225-015112` |
| 2. Refinement, 40 nm | `refine-s0-1225-021358-fed6` | `refine-s0-1225-020902-73da`, then `refine-s0-1225-022058-4aa2` |
| 3. Generator, 10 nm | 4 steps | 9 steps (6, then 3 from a checkpoint) |

```
D=waveguide_bend   # or power_splitter
python -m invrs_solutions.run ceviche_lightweight_$D --steps 120
python -m invrs_solutions.refine ceviche_lightweight_$D --init-from <run 1>/params.npz \
  --max-simulations 12 --steps 300
python -m invrs_solutions.generator ceviche_$D --brush-size 8 --plan 200@10 --max-hours 0.028 \
  --patience 8 --kick 0.03 --objective auto --init-from <run 2>/params_binary.npz
```

- The power splitter was refined twice (`--max-simulations 3`, then 12 from the first result), and
  its generator run used `--plan 300@10 --max-flip 0.01`.
- The generator stopped on wall-clock time. Without `--max-hours`, `--plan 9@10` gives the same
  power splitter, pixel for pixel ([reproduction.txt](reproduction.txt), [reproduced_runs.csv](reproduced_runs.csv)).
- **The bend's commands do not give exactly the saved design with the current code.** The warm start
  changed after that run. `--plan 4@10` now gives 0.88298, still above the leaderboard's best, with
  14 of 25,600 pixels different. The recorded score belongs to the saved file, which
  was scored again independently.
- The mode converter design that scored 0.52091 also reproduces pixel for pixel (`--plan 12@10`).

## Solver cost

[adjoint_cost.txt](adjoint_cost.txt): with 1,600 pixels on one thread, a gradient takes 0.625 s
with our solver, which reuses the forward factorisation for the adjoint, and 1.823 s with the
original. The gradients agree to 1.2e-11, and `tests/test_objective.py` compares ours with a finite
difference.

[solver_bench_cpu.csv](solver_bench_cpu.csv), [solver_bench_gpu.csv](solver_bench_gpu.csv): seconds for
one factorisation and two solves, without matrix assembly.

| Unknowns | One CPU core (ten busy) | RTX 5060 Ti, 64-bit, six wavelengths together |
|---|---|---|
| 96,320 (mode converter) | 1.79 | 0.034 |
| 161,280 (beam splitter) | 4.36 | 0.060 |
| 626,240 (wdm) | 24.4 | 0.306 |
