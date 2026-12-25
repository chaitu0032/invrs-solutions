# Diffractive splitter: what the published designs show

Labels: **[P]** published number, **[A]** our own arithmetic or parsing of the design files, **[I]** inference.
No simulation was run for these notes. Published designs are studied for ideas only; our runs start from our own designs.

## 1. The 24 designs

Full table: `leaderboard_table.csv`. Metrics are copied from the [leaderboard](https://github.com/invrs-io/leaderboard/tree/main/challenges/diffractive_splitter) [P].
The remaining columns are parsed from the design files [A]:

- `agree_*`: best fraction of equal pixels between the pattern and its transformed copy, over all periodic shifts. 1.0 is exact symmetry.
- `closest_agreement`: the same measure against the most similar other design, over shifts, reflections and transposition.
- Component counts are periodic and 4-connected. "Solid" is SiO2 (density 1). One pixel is 40 nm.

| Group | n | Mean eval | Best eval | Grating thickness (um) |
|---|---|---|---|---|
| asymmetric, 10 px (400 nm) | 12 | 0.5748 | 0.5964 | 0.690-0.797 |
| asymmetric, 12 px | 4 | 0.5728 | 0.5829 | 0.693-0.785 |
| asymmetric, 15 px | 3 | 0.5334 | 0.5736 | 0.696-0.712 |
| all four reflections, 17-22 px | 5 | 0.5176 | 0.5389 | 0.677-0.683 |

Best design (40b6a186) [P]: eval 0.5964, total efficiency 0.6405, uniformity error 0.0689.

## 2. What goes with a high metric

n = 24, one author, related designs: these are associations, not causes. Correlations are Spearman [A].

- **Uniformity error matters most.** Correlation with eval is -0.85 (-0.72 among the 19 asymmetric designs). Total efficiency correlates at -0.47.
- **There is a clear trade-off.** Among the twelve 10 px designs, total efficiency and uniformity error correlate at +0.98. The winner is a middle point (0.64 / 0.07), not either end: 0.73 / 0.22 gives 0.573 and 0.61 / 0.05 gives 0.580.
- **Symmetry.** The 19 asymmetric designs have no hidden symmetry (best agreement 0.61-0.74). The 5 symmetric ones have exact 180-degree, 90-degree and mirror symmetry and score 0.505-0.539. They also have larger features, so the two effects cannot be separated.
- **Thickness.** The half-wave thickness is 0.6328 / (2 x 0.46) = 0.688 um [A]. All asymmetric designs are thicker (1.003-1.159 times); all symmetric ones are thinner (0.985-0.994). The top seven are at 1.02-1.10 times, and the best is 0.726 um. Within the asymmetric group thickness barely predicts eval (+0.19), but thicker designs have lower uniformity error (-0.57) and lower efficiency (-0.58).
- **Cap and spacer have no optical effect.** The cap is SiO2 against an SiO2 ambient and the spacer is air against an air substrate ([source](https://github.com/invrs-io/gym/blob/main/src/invrs_gym/challenges/diffract/splitter_challenge.py)). They are zero in all asymmetric designs.
- **Fill fraction.** 0.35-0.47, always below one half; correlation with eval is 0.03. Scalar theory at the half-wave thickness needs 0.44 or 0.56 to balance the zeroth order [A]. Thicker designs use less solid. For 9060aca2 (1.159 times, fill 0.35) the scalar estimate of the zeroth order is 0.14 against 0.013 published, so those designs rely on non-scalar effects.
- **Small round holes.** Several top designs contain isolated holes of about the minimum size inside large solid areas. The best has 13 void components. Number of void components correlates with eval at +0.63 overall, but only +0.24 within the 10 px group.
- **Zeroth order.** It is an extreme order in 10 of 24 designs. Removing it from the uniformity error would lift 8a5f32b5 from 0.505 to 0.567 and f2e31f79 from 0.587 to 0.595, but would not change the best design [A].

### How they were probably made [I]

- Neither the leaderboard nor the [paper](https://arxiv.org/abs/2410.24132) describes the optimiser, start or step count for these entries.
- Filter-and-project density optimisation is likely: the files are exactly two-level with smooth contours. The levelset parameterisation entered [invrs-opt](https://github.com/invrs-io/opt) in August 2024 [P], after the designs' April 2024 date, so post-binarisation levelset refinement was probably not used.
- Some are continuations of a shared start. Pairs agree at 0.93 (effdfe05 / 430934d8), 0.88 and 0.85, against roughly 0.7 for unrelated designs. In the 0.93 pair, eval is 0.573 against 0.554, thickness 0.702 against 0.690 um, and zeroth-order error -0.14 against +0.29. Small edge and thickness changes are therefore worth about 0.02.
- The gym loss may explain why many designs stop near 0.14-0.19 uniformity error. Its window is 0.6/49 to 0.8/49 per order [P], and the full width of that window is an error of 0.143 [A]. Inside it, the loss penalises non-uniformity only weakly.

## 3. How far is 0.5964 from the limit?

No published rigorous upper bound was found for this exact problem (2D, 7x7, binary, 11.4 wavelength period, 400 nm features).

| Reference | Published value | Implied eval [A] |
|---|---|---|
| Best leaderboard design | 0.6405 total, 0.0689 error | 0.596 |
| [Vasara et al. 1992](https://opg.optica.org/ao/abstract.cfm?uri=ao-31-17-3320), Table II: scalar non-separable binary 7x7 | 79.0 %, uniformity 0.5 %, phase 2.893 rad | about 0.76 after 3.5 % Fresnel loss |
| [Kim et al. 2020](https://arxiv.org/abs/2001.04943): RCWA-optimised fused-silica 7x7 | 79.71 % total, 16.35 % error | 0.667 |
| [Krackhardt et al. 1992](https://opg.optica.org/ao/abstract.cfm?uri=ao-31-1-27): bounds for 1D fan-out above 5 | 83-84 % (0, pi); 87-88 % (0, non-pi) | not a 2D bound |

- 0.5964 is about 79 % of the scalar 0.76 reference [A]. That 0.76 is an achieved scalar design, not a bound. It has no 400 nm feature limit, and the paper's uniformity definition was not checked.
- Kim et al. is the most relevant sign of headroom, but it is a different problem: 940 nm, 5 um period (5.3 wavelengths), 1.18 um depth, 100 nm pixels. It is unclear whether its total includes reflection loss.
- Rigorous efficiency can exceed the scalar value. In the [LightTrans deck](https://www.lighttrans.com/fileadmin/shared/UseCases/Application_UC_Rigorous%20Analysis%20of%20Non-paraxial%20Diffractive%20Beam%20Splitter.pdf), design 1 goes from 66.1 % (thin element) to 70.5 % (FMM).
- To beat 0.5964, uniformity error must be below 0.068 at 0.64 total, 0.123 at 0.68, 0.148 at 0.70 or 0.183 at 0.73 [A].

**Evaluation caution.** The [gym notebook](https://invrs-io.github.io/gym/notebooks/challenges/diffractive_splitter.html) prints 0.6472 total and 0.0602 error for the same best design [P], which is 0.608 [A] against 0.5964 on the leaderboard. The gym default is 800 terms; the [leaderboard](https://github.com/invrs-io/leaderboard/blob/main/src/invrs_leaderboard/utils.py) uses 1000 terms and 64-bit. Library versions may also differ, so the cause is not isolated. A lead of about 0.01 at 800 terms is not a win.

## 4. Ranked tricks

The order is our judgement [I]; none has been tested here.

1. **Optimise the metric, not the gym loss.** Use the smooth log-metric already in `core.py`, raising the exponent in stages (8, 16, 32, 64). Basis: the window argument in section 2.
2. **Many asymmetric thin-element starts, ranked by full-wave eval after a thickness scan.** LightTrans runs many IFTA designs and filters them; their thin-element errors (28.7, 41.3, 27.1 %) became 82.8, 56.8, 42.4 % under FMM, so thin-element rank alone is unreliable.
3. **Aim for high efficiency first, then trade it for uniformity.** Keep starts with total above 0.70, then raise the exponent. Kim et al. cut error from 63.79 to 16.35 % while total only moved from 79.96 to 79.71 %.
4. **Start away from the half-wave thickness and optimise thickness throughout.** Try 0.70-0.76 um. Vasara's 2.893 rad is equivalent in scalar theory to 2 pi - 2.893, or 0.742 um here [A], close to the best design's 0.726 um. Include some starts near 0.63 um, the thinner equivalent.
5. **Refine after binarising.** Use a levelset or boundary-pixel search on the exact eval metric, with thickness free. The levelset method is documented in the [gym example](https://invrs-io.github.io/gym/notebooks/optimization/levelset.html).
6. **Do the last refinement at 1000 terms, 64-bit,** and compare candidates only there.
7. **Add minimum-size holes, then re-optimise.** Levelset cannot change topology by itself, so test 400 nm holes in large solid areas and pillars in large voids, chosen by the density gradient.
8. **Epigraph minimax for the final stage.** Maximise total efficiency subject to per-order limits, with MMA/CCSA ([Meep tutorial](https://meep.readthedocs.io/en/latest/Python_Tutorials/Adjoint_Solver)). It avoids tuning an exponent, but needs all 49 order gradients.
9. **Final thickness scan on the binary design.** Cheap, but a clean-up only: LightTrans scaling cut error from 56.8 to 47.0 % for design 2, and barely helped designs 1 and 3.
10. **Late length-scale enforcement.** Optimise with a weak filter, binarise, then impose 10 px in the last stage (Meep tutorial). Stay at 10 px or above for comparability.

Avoid:

- **Imposed symmetry.** A real two-level (0, pi) mask already gives equal efficiency in opposite orders without any pattern symmetry [A]. Imposing it mainly removes the phase freedom that raises efficiency [I].
- **Cap and spacer thickness.** Fix both at zero.

## 5. Not obtained

- Kim et al., Optics Express 28, 22321 (2020): the EPFL copy returned HTTP 429 and the publisher page did not load.
- Army Research Laboratory report ADA322029 on 2D non-separable array generators: HTTP 403.
- A numerical 2D bound for this fan-out (maximise the mean absolute signal over order phases): not run because local compute is on hold.
