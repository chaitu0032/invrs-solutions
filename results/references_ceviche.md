# Published references: ceviche challenges

Compiled 2026-12-25 by reading only; nothing was simulated or re-scored.
Eval metric: invrs-gym definition (arXiv 2410.24132, Eq. 8); positive = spec met.
Length scales are minimum width / minimum spacing in design pixels, as the leaderboard reports them.
Full challenges: 10 nm pixels, target 8/8 px. Lightweight: 40 nm pixels, target 3/3 px.

## 1. invrs-gym challenges

"Current" = `invrs-io/leaderboard` main at `ed27c5c` (identical to the live files on the compile date).
"Archived" = entries scored on that leaderboard and removed on 2025-10-22 (commits `74381f1`, `d52a3af`; PRs #78-#85).
PR #85 gives "the updated contribution workflow" as the reason; I found no statement that the scores were wrong.
Archived values are read from `43ede06`, e.g.
<https://github.com/invrs-io/leaderboard/blob/43ede06/challenges/ceviche_wdm/leaderboard.txt>.

| Challenge | Best current | Best archived | Width/spacing (px) | Entry | Notes |
|---|---|---|---|---|---|
| beam_splitter | none (empty file) | **0.1031** | 10/10 | `220608_mfschubert_beam_splitter_schubert_00` | Schubert 2022 design. Scored 0.0864 before gym PR #145 corrected the waveguide separation (1040 to 1120 nm); 0.1031 is the corrected value. |
| mode_converter, any length scale | **0.9095** | same | 6/6 | `230115_ianwilliamson_converter_generator_circle_6_x47530832_w65_s909` (line 68) | Below the 8 px target. |
| mode_converter, min(w, s) >= 8 | **0.8536** | same | 8/8 | `230115_ianwilliamson_converter_generator_circle_8_x47530832_w50_s956` (line 77) | Best of 77 qualifying entries out of 92. At >= 10 px the best is 0.7617. |
| power_splitter | **0.0090** | same | 9/8 | `240812_mfschubert_gym_levelset_example` | Only entry. The metric cannot exceed about 0.0964 (derivation D1). |
| waveguide_bend | **-1.2504** | **0.6548** | current 9/7; archived 10/10 | current `240630_rahulkpadhy_waveguide_bend_Aadi_Rahul`; archived `220608_mfschubert_waveguide_bend_schubert_00` | The current entry fails the spec; the archived one meets it. |
| wdm | none (empty file) | **0.1506** | 10/10 | `220608_mfschubert_wdm_schubert_00` | Schubert 2022 design. |
| lightweight_beam_splitter | none published | none published | - | - | SurCo treats a related 40 nm problem but gives no per-device number. |
| lightweight_mode_converter | not on leaderboard | - | 3/3 | `eshipton/invrs-wakis` README, "Round-2 pilot" | **+0.381**, third party, self-reported. +0.315 on the 10 nm grid. |
| lightweight_power_splitter | not on leaderboard | - | 4/4 | same | **+0.052**, third party, self-reported. +0.045 on the 10 nm grid. |
| lightweight_waveguide_bend | not on leaderboard | - | 3/3 | same | **+0.675**, third party, self-reported. +0.462 on the 10 nm grid. |
| lightweight_wdm | no directory | **-1.1324** | 2/1 | `230719_ferber_00` (SurCo design) | Fails the spec and the 3 px target. |

The invrs-wakis repo (<https://github.com/eshipton/invrs-wakis>, commit `6bcbe56`) is not peer reviewed.
It says these scores come from the official gym backend. It publishes no beam splitter or WDM score.

### Other archived entries (Arrieta et al., arXiv 2507.16108; `250902_riarrieta_*`)

| Challenge | s (4 px target) | m (8 px target) | l (16 px target) |
|---|---|---|---|
| beam_splitter | -0.4937 (4/5) | -0.5334 (9/11) | -0.4572 (11/14) |
| mode_converter | 0.3666 (4/5) | 0.2883 (8/8) | 0.1754 (15/13) |
| wdm | 0.0539 (4/4) | 0.0361 (7/6) | 0.0438 (11/13) |

All three beam splitters fail the gym spec although the paper's own stopping rule was met.
That rule tests a wavelength-averaged loss, not the worst-case eval metric.

### Published S-parameters without an eval metric

- invrs-gym paper, Appendix E, Fig. 12: curves only for the Fig. 7 designs. No numbers in text or tables, so none are quoted.
- NanoComp photonics-opt-testbed, `waveguide_mode_converter/README.md`: worst-case reflection / transmission over 1260-1300 nm.
  `circle_6..._w65_s909`: -41.95 / -0.04 dB. `circle_8..._w50_s956`: -28.26 / -0.06 dB. This is a wider band than the gym's.
- PhoTOS (arXiv 2407.00845), Figs. 11-13: curves only, on a 20 nm grid (80 x 80). Its goals are insertion loss above -0.5 dB and reflection below -20 dB (Sec. 3).
  The text says they are met, but both uploaded designs fail the gym metric (bend -1.2504; mode converter -0.6216 at 8/5 px).
- Hypersphere optimisation (arXiv 2209.02129, Secs. 3.1-3.2), two wavelengths, no reflection or measured length scale given:
  binarised bend 97.81% at 1270 and 1290 nm; binarised mode converter 95.90% / 94.90%.
- SurCo (arXiv 2210.12547, Sec. 5.2, Fig. 3): bar chart of failed-instance rates on randomised geometries at 40 nm. Not comparable, not read off.
- GenCO (arXiv 2310.02442, Table 6), the SurCo follow-up: average solution loss 0 for the variants trained on the objective.
  Zero means that paper's own spec loss is satisfied. It is not an eval metric, and the challenge variant is not named.

### Our derivations (not published values)

- **D1, power splitter ceiling.** Lower bound l = 10^(-0.35) = 0.44668, upper bound 1. Two equal outputs of a passive device give at most T = 0.5,
  so metric <= (0.5 - 0.44668) / (1 - 0.44668) = **0.0964**. Bounds from gym `defaults.py`; same for full and lightweight.
- **D2, beam splitter ceiling.** Window [0.44668, 0.55332], so metric <= (0.5 - 0.44668) / 0.10663 = **0.5**.
- **D3, what the best scores imply at every wavelength** (T >= l + m(1 - l), except beam splitter; reflection and crosstalk <= 0.01(1 - m)):
  - wdm, m = 0.1506: T >= 0.576, leakage <= 0.0085.
  - mode_converter, m = 0.8536: T >= 0.984, reflection <= 0.00146.
  - waveguide_bend, m = 0.6548: T >= 0.962, reflection <= 0.00345.
  - beam_splitter, m = 0.1031: each output within [0.4577, 0.5423], leakage <= 0.0090.

## 2. Schubert et al. 2022 and the Google prefabs

Source: arXiv 2201.12965v2 (16 pages including Supporting Information). The ACS page returned HTTP 403, so the journal version is **not verified**.

**The paper publishes no numeric transmission, reflection or loss for any device.** Those appear only as curves. The table quotes its text.

| Component | Target window (Table I) | S-parameters | Loss curves | Steps to first meet target, 100 nm circular brush |
|---|---|---|---|---|
| Waveguide bend | S11 <= -20 dB, S21 >= -0.5 dB | plots: Fig. 5 (circular), Fig. S4a (notched) | Figs. 8, 9 | 28; lowest loss at step 122 of 160 (Sec. III.B) |
| Mode converter | S11 <= -20 dB, S21 >= -0.5 dB | plots: Fig. 7a, Fig. S4b | Figs. 8, 9 | "fewer than 40" (Sec. III.B, also said of the bend) |
| Beam splitter | S11, S41 <= -20 dB; S21, S31 >= -3.5 dB | plots: Fig. 7b, Fig. S4c | Figs. 8, 9 | "approximately 100" (Sec. III.B, also said of the demultiplexer) |
| Demultiplexer | S11 <= -20 dB; wanted port >= -3 dB; other port <= -20 dB | plots: Fig. 7c, Fig. S4d | Figs. 8, 9 | "approximately 100" |

All four are stated to meet Table I with the 100 nm circular brush (Sec. III.B) and the 100 nm notched-square brush (Sec. III.C).
The notched-square brush strictly satisfies an 80 nm width and spacing rule on the 10 nm grid (Sec. III.C).

**Success over seeds** (Sec. III.D, Fig. 10): 20 random initialisations x 500 steps, circular and notched-square brushes of 60, 80, 100 and 130 nm.
Exact fractions are plotted only. What the text says:

| Brush | All components | Beam splitter and demultiplexer |
|---|---|---|
| 60 nm | target met consistently, mostly within a few tens of steps | same |
| 80 nm | met consistently, more steps, "some outlier examples" fail | demultiplexer with circular brush needs about as many steps as at 60 nm |
| 100 nm | met consistently, more steps and more failed outliers | same |
| 130 nm | bend and mode converter still met consistently | "approximately half or fewer" runs succeed |

The Fig. 10 demultiplexer curve for the 130 nm circular brush looks well above one half, which disagrees with that last statement. I did not resolve this.

### Which specs match

| | Schubert 2022 | gym full | gym lightweight | Google prefabs |
|---|---|---|---|---|
| Resolution | 10 nm | 10 nm | 40 nm | bend and mode converter 50 nm; pico splitter and wdm 40 nm |
| Wavelengths (nm) | two 10 nm bands at 1270 and 1290; centre and edges | 1265, 1270, 1275, 1285, 1290, 1295 | 1270, 1290 | 1550; wdm 1270, 1290 |
| Core / cladding permittivity | 12.25 / 2.25 | same | same | 12.25 / **1.0**; wdm 12.25 / 2.25 |
| Waveguide width | 400 nm | 400 nm | 400 nm | bend 200; pico 160; converters 200/400 (12), 200/700 (13), 400/700 (23); wdm 400 |
| Bend region (um) | 1.6 x 1.6 | same | same | 1 x 1, 2 x 2, 3 x 3 |
| Beam splitter region (um) | 3.2 x 2.0 | same | same | 2.0 x 1.4 (pico) |
| Mode converter region (um) | 1.6 x 1.6 | same | same | 1.5 x 1.5 |
| Mode orders | 1 to 2 | same | same | 1 to 2, 1 to 3, 2 to 3 |
| WDM region (um) | 6.4 x 6.4 | same | 3.2 x 3.2 | 3.2 x 3.2 |
| Power splitter | not in the paper | 1.6 x 1.6 | 1.6 x 1.6 | no prefab |

- **Paper vs gym full: match** for the four shared devices on every property above and on the Table I limits.
  The gym's extra beam splitter upper bound (1 - 10^(-0.35)) follows from power conservation when the other output meets its lower bound.
  The paper does not state PML, padding or port positions, so those are unverified, except the splitter separation, which gym PR #145 says it matched to the paper.
- **Paper vs prefabs: no prefab matches.** The bend, pico splitter and mode converter prefabs differ in size, waveguide width, cladding, wavelength and resolution. Paper results are not a reference for them.
- **The wdm prefab is closest to gym lightweight_wdm**: same region size, materials, waveguide width, wavelengths and resolution. It still differs in
  output offset from centre (760 vs 1000 nm), PML (10 vs 20 cells) and padding, so scores do not carry over.
- **Google repo** (README, code, issues at `6352656`): no performance numbers and no targets for any prefab. The README shows only an example loss (mean |S11| - mean |S21|).
  In issue #2 a maintainer says the module has no optimisers or design constraints; in issue #8 he points to the paper's loss functions.
  Any target we apply to a prefab is therefore our own choice.

## 3. Tricks

**Always-feasible generator with straight-through gradients** (Schubert 2022, Secs. II.C-D). It produced the best archived beam splitter, WDM and bend designs.
- Reward = tanh(beta x (latent convolved with brush)), beta fixed in the range 2-8. No schedule.
- Adam, learning rate 0.01, b1 = 0.667, b2 = 0.9. The authors suggest decaying the rate late (untested there).
- Random latent, biased so that the first design is fully solid.
- Keep the best design seen, not the last; the loss is noisy. Symmetrise the reward for symmetric devices.
- For large brushes, launch several seeds.

**Unconstrained first, then geometric constraints** (Arrieta 2026, Sec. 6, Tables 5 and 8, D1, D2). CCSAQ; filter radius = target length scale.
- WDM beta: 4, 8, 16, 30 (25 iterations each), 60, 90 (50 each), infinity (100).
- Beam splitter beta: 8, 16, 30, 60 (20 each), infinity (100).
- Mode converter beta: 8, 16, 30 (20 each), infinity (100).
- Constraint settings: c = 64 R^2, threshold 1e-8. If stuck, lower the threshold.
- The 8 px constrained stage took 72 iterations (CCSAQ) or 50 (Ipopt) for the beam splitter, and 92 or 124 for the WDM.
  The WDM still ended at 7/6 and 8/7 px, so check it with imageruler. Constraints became feasible in under 20 iterations; the rest recovered performance.

**Repair plus straight-through** (invrs-wakis README and `configs/round2.json`; third party, 2-4 seeds, lightweight only).
- Conic filter, L-BFGS-B at beta 4, 8, 16, then about 100 Adam steps at beta 16, learning rate 0.005, simulating the repaired binary design.
- Repair alternates opening and closing with imageruler's own brushes, so every design simulated in the last stage is feasible.
- Eroded/dilated robust stages did not reduce the loss of performance at repair.
- `density_lbfgsb` at beta <= 8 did not control feature size after thresholding, and the level-set penalty often left 1-2 px features.
- At 40 nm, ceviche's reflection estimate has a floor near -31 dB. Re-check lightweight designs at 10 nm; one splitter fell from +0.038 to -0.423.

**Level set from a routed start** (gym `levelset.ipynb`; source of the 0.0090 power splitter). Skeletonised waveguide routing as the start, Adam 0.1, penalty 1.0, 50 steps.

**Worst-case objective** (testbed `mode_converter_meep_opt.py`). Epigraph min-max over six wavelengths with MMA, uniform 0.5 start, beta 8 to 256 doubling
(80, 80, 100, 120, 120, 100 evaluations), length-scale constraint only in the last stage. This targets the worst case, as the eval metric does.

**Mode converter seed spread** (computed from the leaderboard file, 10 designs per brush size): 8 px 0.683-0.854, 10 px 0.409-0.762, 12 px -0.127-0.672.
These are uploaded designs; whether they were pre-selected is not stated.

## 4. Not verified

- ACS journal version of Schubert 2022 (HTTP 403).
- Archived scores were not re-run on gym v1.6.2. The gym's last geometry fix (2024-09-29) predates the archived file used here, but later commits were checked by title only.
- invrs-wakis scores are self-reported.
- No success rate is published for any method on the exact gym eval metric.
