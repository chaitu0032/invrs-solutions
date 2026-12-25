# Our designs, scored by the leaderboard's own tool

We scored our best design for each challenge with the unmodified `scripts/eval.py` of
[invrs-io/leaderboard](https://github.com/invrs-io/leaderboard) (commit `ed27c5c`), which is how
the leaderboard scores a submission.

**All nine designs are confirmed records.** No difference from a recorded score is left unexplained.

| Challenge | Recorded score | Leaderboard tool | Difference (relative) | Width/spacing, limit (px) | Leaderboard best now | Best ever listed | Verdict |
|---|---|---|---|---|---|---|---|
| `ceviche_beam_splitter` | 0.46074 | 0.46074 | +1.7e-13 (+3.7e-13) | 10/10, 8/8 | none listed | 0.10311 (10/10 px, archived) | confirmed record |
| `ceviche_mode_converter` | 0.93108 | 0.93108 | -1.6e-14 (-1.8e-14) | 8/8, 8/8 | 0.90951 (6/6 px) | 0.90951 (6/6 px) | confirmed record |
| `ceviche_power_splitter` | 0.09425 | 0.09425 | -6.3e-14 (-6.7e-13) | 8/8, 8/8 | 0.00904 (9/8 px) | 0.00904 (9/8 px) | confirmed record |
| `ceviche_waveguide_bend` | 0.93852 | 0.93852 | -4.1e-12 (-4.3e-12) | 10/10, 8/8 | -1.25043 (9/7 px) | 0.65479 (10/10 px, archived) | confirmed record |
| `ceviche_wdm` | 0.57677 | 0.57677 | +1.1e-13 (+1.8e-13) | 10/10, 8/8 | none listed | 0.15059 (10/10 px, archived) | confirmed record |
| `diffractive_splitter` | 0.74148 | 0.74148 | -1.1e-09 (-1.4e-09) | 10/10, 10/10 | 0.59640 (10/10 px) | 0.59640 (10/10 px) | confirmed record |
| `meta_atom_library` | 0.97953 | 0.97953 | -8.9e-10 (-9.1e-10) | 12/13, 12/12 | 0.95139 (10/11 px) | 0.95139 (10/11 px) | confirmed record |
| `metalens` | 28.63629 | 28.40659 | -2.3e-01 (-8.0e-03) **!** | 5/5, 5/5 | 19.95455 (3/4 px) | 19.95455 (3/4 px) | confirmed record |
| `photon_extractor` | 15.04192 | 15.04192 | +7.6e-09 (+5.1e-10) | 12/12, 10/10 | 13.93145 (10/10 px) | 13.93145 (10/10 px) | confirmed record |

- **!** marks a relative difference above 1e-4.
- *Confirmed record*: above every entry the leaderboard lists or has ever listed, both as listed and as
  rescored here, with the challenge's minimum width and spacing met and all its limits respected.
- *Archived* entries were removed from the leaderboard on 2025-10-21 or 2025-10-22. They matter: two of the
  ceviche leaderboards are empty now, and the bend's only current entry scores -1.25.

The five ceviche designs were scored in two separate runs of the same script, with the same versions of the
gym, ceviche and JAX: [the first four](../verification/clean/official_eval.txt), named `ours_clean` there, and
[`ceviche_wdm`](../verification/wdm/robust/official_eval.txt).

The metalens, and a rough version of the mode converter, were also scored with the photonics-opt-testbed's scripts: see [`TESTBED.md`](TESTBED.md).

## The flagged design

The metalens score was recorded with the gym's default settings. The leaderboard uses finer ones: 340
Fourier terms and 30 layers instead of 280 and 25. The same tool at the default settings gives the
recorded score again:

| Challenge | Design | Recorded or listed | Tool, gym default | Tool, leaderboard |
|---|---|---|---|---|
| `metalens` | `251225_ours_metalens` | 28.636295 | 28.636295 | 28.406586 |
| `metalens` | `230307_raelch_070nm` | 19.954547 | 20.145944 | 20.017256 |

**Quote 28.407, not 28.636.** The lead over the best entry (19.95) is hardly affected.
Finite elements put the physical value near 27.0 ([`results/metalens`](../metalens/README.md)).

## Published designs, as a check of the setup

| Challenge | Published design | Listed | Rescored | Relative difference | Width/spacing (px) | Outside today's limits |
|---|---|---|---|---|---|---|
| `bayer_sorter` | `240325_mfschubert_02d89d3df06fee343a4fb01652` | 0.53121 | 0.53121 | -8.8e-08 | 8/8 | - |
| `bayer_sorter` | `240325_mfschubert_49ca0bd2450f982c7980208fb1` | 0.55110 | 0.55110 | -1.3e-07 | 8/8 | ['offset_monitor_substrate']: 2.799999952316284 is outside 2.0 to 2.5 |
| `ceviche_beam_splitter` | `220608_mfschubert_beam_splitter_schubert_00` (archived) | 0.10311 | 0.10311 | +1.1e-12 | 10/10 | 8 fixed_solid pixels differ; 8 fixed_void pixels differ; 92 pixels break the symmetry |
| `ceviche_mode_converter` | `230115_ianwilliamson_converter_generator_cir` | 0.85359 | 0.85359 | +1.5e-13 | 8/8 | - |
| `ceviche_mode_converter` | `230115_ianwilliamson_converter_generator_cir` | 0.90951 | 0.90951 | -3.8e-14 | 6/6 | feature size |
| `ceviche_power_splitter` | `240812_mfschubert_gym_levelset_example` | 0.00904 | 0.00904 | +1.6e-12 | 9/8 | not binary; 10 fixed_solid pixels differ |
| `ceviche_waveguide_bend` | `220608_mfschubert_waveguide_bend_schubert_00` (archived) | 0.65479 | 0.65479 | +2.7e-13 | 10/10 | 12 pixels break the symmetry |
| `ceviche_waveguide_bend` | `240630_rahulkpadhy_waveguide_bend_Aadi_Rahul` | -1.25043 | -1.25043 | +1.2e-12 | 9/7 | 80 fixed_solid pixels differ; 31 fixed_void pixels differ; 8910 pixels break the symmetry; feature size |
| `ceviche_wdm` | `220608_mfschubert_wdm_schubert_00` (archived) | 0.15059 | 0.15059 | +2.0e-12 | 10/10 | 16 fixed_solid pixels differ; 16 fixed_void pixels differ |
| `diffractive_splitter` | `240413_mfschubert_40b6a186a2ad09fe4a4a9e8fbc` | 0.59640 | 0.59640 | +2.7e-07 | 10/10 | - |
| `meta_atom_library` | `241024_mfschubert_5bf2b099f06a1e800f27a4f9c9` | 0.92371 | 0.92368 | -2.4e-05 | 12/12 | ['density']: 1512 pixels break the symmetry |
| `meta_atom_library` | `241024_mfschubert_a522d59bd3da6f788398482bf5` | 0.95139 | 0.95138 | -8.4e-06 | 10/11 | ['density']: 3732 pixels break the symmetry; feature size |
| `metagrating` | `240710_mfschubert_f86277871e4c38c9e6209938ac` | 0.99603 | 0.99603 | -2.4e-10 | 5/5 | - |
| `metalens` | `240709_mfschubert_2b839ac48f77ac3fa9730c66ff` | 18.80053 | 18.81758 | +9.1e-04 **!** | 5/5 | - |
| `metalens` | `230307_raelch_070nm` | 19.95455 | 20.01726 | +3.1e-03 **!** | 3/4 | missing or of another shape; feature size |
| `photon_extractor` | `240118_mfschubert_94f960998a248fbf49015f5085` | 13.93145 | 13.94795 | +1.2e-03 **!** | 10/10 | - |

- Eleven of the sixteen agree to 3e-7 or better, and the two meta-atom libraries to 3e-5.
- The metalenses and the photon extractor differ by 0.09 to 0.3%. Our setup reproduces our own recorded
  scores of these challenges, so the listed values probably come from older package versions. We did not test this.
  The leads are far larger.
- The last column compares each file with the current gym's limits, which the leaderboard does not enforce.
  All of our designs respect them. `230307_raelch_070nm` has 53 rows instead of 50.

## How it was done

`tools/leaderboard_rescore/` holds the code; [`summary.json`](summary.json) holds all metrics and file hashes.

1. `prepare.py` makes one scratch copy of the leaderboard per design. It contains that design under
   `challenges/<name>/solutions/`, and the challenge's `leaderboard.txt` without a row for it.
2. `score_task.py` runs `scripts/eval.py` there, in 64-bit on the CPU, to which the script pins itself. The score
   is the row that the script appends.
3. `check_design.py` compares the design with the gym's limits: shape, symmetry, fixed pixels, value ranges.
4. `report.py` writes `summary.json` and the tables.

**Conversions.** The five ceviche designs and the photon extractor are saved as npz arrays of 0 and 1. We
wrote the same arrays as csv, which the leaderboard loads as a density. All other files were used as they are.

**A problem in `eval.py`.** With the current packages it stops with a type error on every Bayer sorter and
meta-atom library, also the published ones. It imports `invrs_leaderboard.utils` before it enables 64-bit, so
the wavelengths set there stay 32-bit. For these two challenges we set `JAX_ENABLE_X64=1` in the environment, which
leaves the script unchanged. Two other designs scored both ways agree to 5e-9.

Versions: invrs-gym 1.6.2, fmmax 1.7.1, jax 0.12.2, imageruler 0.3.0, numpy 2.5.5, ceviche 0.1.3
(`requirements.txt`). To repeat, follow [the steps in the main README](../../README.md#score-a-design-yourself).
Run `check_design.py work/<task>` too, and copy its `check.json` to `out/<task>.check.json` before you run `report.py`.
