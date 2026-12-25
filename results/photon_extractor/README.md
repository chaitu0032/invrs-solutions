# Photon extractor results

**Status (2026-12-25): our design scores 15.042, above the best leaderboard entry (13.931).** The score comes
from the unmodified challenge at its default settings, in 64-bit, and the design is legal at 60 nm
minimum width and spacing. Meep, an independent solver, also ranks it first, by 6.5% on its finest grid. We have not
submitted it to the leaderboard.

**The official scores are too high for both designs.** Meep gives 13.3 for ours and 12.5 for the published one,
because the official solver's default settings are inaccurate (see below). Some of our designs score up to
15.83 officially but lose to the published one in Meep, so we do not count them.

![Design, optimisation history and response](design_and_response.png)

| Unmodified challenge, default settings, 64-bit | Our design | `94f96099`, best entry |
|---|---|---|
| Eval metric, published | – | 13.931 |
| **Eval metric, scored by us in the same run** | **15.042** | **13.948** |
| Eval metric in Meep, 80 cells per µm | **13.23** | 12.52 |
| Eval metric in Meep, 100 cells per µm | **13.34** | 12.53 |
| Flux enhancement, x / y / z dipole | 8.63 / 8.63 / 262.0 | 9.96 / 9.96 / 167.4 |
| Minimum width / spacing (official `imageruler` check) | 60 / 60 nm | 50 / 50 nm |

- **Where the lead comes from:** only the z dipole. The published design is better for x and y.
  Meep agrees on both points ([data](winner_meep_100.json)).
- **How it was made:** Adam on a filtered, projected density from the gym's noisy grey start (seed
  1; learning rate 0.03; beta 2, 4, 8, 16; 120 steps), then 80 steps of level-set fine-tuning with a
  rising 50 nm penalty, then the pattern shrunk by 2%. All steps used 1200 terms on a 5 nm grid in 32-bit.
  Optimisation took 22 minutes on one RTX A4000. No published design was used as a start.
- **What the last step did:** shrinking lowered the official score from 15.263 to 15.042 and raised the
  Meep score, at 50 cells per µm, from 11.68 to 13.54.
- **Files:** [`summary.json`](summary.json) and [`best_design.npz`](best_design.npz). The settings of our searches are in
  [`plans`](../../src/invrs_solutions/photon_extractor/plans), for `python -m invrs_solutions.photon_extractor.campaign`.

The challenge has no pass/fail criterion in invrs-gym; designs are compared by eval metric alone:
collected power summed over x, y and z dipoles, divided by the same sum for bare diamond.

## Does the recipe reproduce?

Yes. We ran [the notebook](../../notebooks/photon_extractor.ipynb) from scratch for seed 1 on another GPU model
([data](notebook_run.json)). It gave a different legal design (60/60 nm) that scores **14.687** in 64-bit, against
13.948 for the published one, and 13.26 in Meep at 80 cells per µm against 12.52 ([data](final_meep_80.json)). So it wins
in both solvers too. GPU rounding makes each run take a
slightly different path, so scores vary by a few percent. The run took 20 minutes on one RTX 3090. The notebook's default
is three seeds: about 1 hour there, and we estimate about 3 hours on a Colab T4 (not measured).

## Independent check with Meep

The leaderboard score comes from the gym's own solver. Meep, an unrelated finite-difference solver,
tests whether a lead is physical. For our first design (seed 0, before shrinking) it said no
([data](meep_check.json)):

| Eval metric | Our first design | `94f96099` |
|---|---|---|
| Meep, 40 cells per µm | 10.92 | 12.45 |
| Meep, 60 cells per µm | 11.47 | 12.75 |
| Meep, 80 cells per µm | 11.72 | 12.52 |
| Meep, 100 cells per µm | 11.77 | 12.53 |
| Gym, default settings, 64-bit | 14.49 | 13.95 |

Both scores have settled: from 80 to 100 cells per µm ([data](meep_100.json)) they move by less than 0.5%.
Repeating the 80-cell runs with a wavelength scan ([data](meep_80.json)) gave the same scores. Our design's
response still climbs from 637 to 657 nm (11.7 to 14.9), so its position does not depend on the grid.

A rerun at 50 cells per µm ([data](meep_ranking.json)) ranked more designs, and scanned wavelengths:

| Design | Gym, 64-bit | Meep at 637 nm | Meep at 657 nm |
|---|---|---|---|
| `94f96099`, best entry | 13.95 | 13.07 | 14.33 |
| Ours, noise start, seed 2 | 14.63 | 12.49 | 16.28 |
| Ours, fine-tuned from the unrepaired design | 14.24 | 12.35 | 15.34 |
| Ours, first design (seed 0) | 14.49 | 11.94 | 15.51 |
| Ours, noise start, seed 1 | 15.26 | 11.68 | 15.10 |
| Ours, density with ring start | 13.12 | 11.55 | 14.05 |
| **Ours, best official score (ring start, wide filter)** | **15.83** | 11.33 | 14.93 |
| Ours, neural | 11.20 | 10.42 | 12.32 |

These designs, made before we shrank any, are all legal, and none beats the published one in Meep at 637 nm. A higher official score does
not predict a higher Meep score.

**Why the solvers disagree:** they put the same resonance at different wavelengths. Our first design
peaks at 642 nm in the gym, but in Meep its score still rises at 657 nm. Shifting the gym by 16 nm
nearly removes the disagreement: interpolated to 621 nm, the gym gives 11.9 for our design and 12.8 for
the published one, close to Meep's 11.94 and 13.07 at 637 nm. The published design's response is flatter, so
the shift costs it less. Most of the shift appears to come from the gym (see below).

**The first Meep pass** ([data](meep_first_pass.json)) drew the patterns on a pixel grid without averaging
the permittivity at edges. At 50 cells per µm it gave 12.70 for our design, against 11.94 with averaged
edges, so the drawing accounts for part of the misfit. It made no difference to the published design (13.08
and 13.07). The rest is grid scatter: with averaged edges, both designs still score 0.2 to 1.0 higher at 50
cells per µm than at 40, 60 or 80.

### Which solver is wrong?

For bare diamond the answer is known: [`bare_reference.py`](../../src/invrs_solutions/photon_extractor/bare_reference.py)
adds up plane waves with Fresnel transmission ([data](bare_reference.json)). The exact z/x power ratio is
0.0505, and Meep approaches it steadily. The gym does not:

| Fourier terms | Gym's error, x dipole | Gym's error, z dipole |
|---|---|---|
| 793 | −9.5% | +0.8% |
| 997 | −11.2% | +0.4% |
| **1201 (default)** | **−2.5%** | **+0.2%** |
| 1405 | +2.9% | +0.1% |
| 1605 | −8.0% | −0.2% |
| 2001 | −8.7% | 0.0% |

So even without a pattern, the gym's x-dipole power is off by up to 11%, and more terms do not help.
That is enough to hide or invent a 4% lead.

**The cause is the gym's "vector" formulation**, which treats fields along and across material edges
separately, guided by a computed tangent field. We varied one numerical setting at a time ([data](solver_check.json),
32-bit). "Fixed" scores divide by the exact bare-diamond power, which removes the error in the reference:

| Gym setting | Bare x error | Our design, eval / fixed | `94f96099`, eval / fixed |
|---|---|---|---|
| Default (`JONES_DIRECT_FOURIER`, 1200 terms) | −2.5% | 14.50 / 14.14 | 13.95 / 13.61 |
| Default, 2400 terms | −10.6% | 14.08 / 12.63 | 14.01 / 12.56 |
| Default, 2800 terms | −11.1% | 14.24 / 12.70 | 14.32 / 12.77 |
| Default, 3200 terms | −8.9% | 14.11 / 12.89 | 13.82 / 12.63 |
| Absorbing border twice as wide, same resolution | −3.8% | 15.23 / 14.66 | 14.17 / 13.64 |
| **Plain formulation (`FFT`), 1200 terms** | **+0.1%** | **11.65 / 11.66** | **12.16 / 12.17** |
| Meep, 80 cells per µm | – | 11.72 | 12.52 |

- The plain formulation gets bare diamond right and comes within 3% of Meep on both designs.
- With more terms the default formulation also drops towards Meep, once its reference error is removed.
- The absorbing border is not the cause.

**Conclusion:** the official score is too high for both designs, and more so for ours. The finest Meep
runs put the published design at 12.5 and our first design at 11.8, so the published one is better. Shrinking
our designs reverses that.

### A cheap stand-in for Meep

The plain formulation is converged: from 1200 to 2800 terms its scores move by at most 1.5%
([data](surrogates.json), 32-bit). It ranks the designs as Meep does, except the last two, which are not
settled in Meep: at 80 cells per µm it lowers the ring design from 11.33 to 10.45. At 2800
terms the plain formulation is within 2% of Meep's finest runs for the first two designs (12.31 against
12.52 for the published one, 11.70 against 11.77 for our first), and 5% low for the ring design.

| Design | Official setting | Plain, 1200 terms | Plain, 2800 terms | Meep, 50 per µm |
|---|---|---|---|---|
| `94f96099`, best entry | 13.95 | 12.16 | 12.31 | 13.07 |
| Ours, fine-tuned from the unrepaired design | 14.24 | 11.96 | 12.07 | 12.35 |
| Ours, first design | 14.50 | 11.64 | 11.70 | 11.94 |
| Ours, density with ring start | 13.12 | 11.43 | 11.54 | 11.55 |
| Ours, neural | 11.20 | 10.48 | 10.42 | 10.42 |
| Ours, ring start, wide filter | 15.83 | 9.95 | 9.88 | 11.33 |

Reading the official setting at a shorter wavelength works for some designs but not for the ring design (13.6
at 622 nm). Fine-tuning that design at 621 and 637 nm together also failed: its official score fell to 11.50. From here on, searches average the loss over the official and the plain formulation, so
that a design cannot win on the errors of one.

### Shrinking our designs by 2%

In Meep our designs' resonances sit beyond 637 nm, so slightly smaller copies should do better. They do.
All are legal at 55 nm or wider ([64-bit scores](scaled_claims.json) and
[more](scaled_claims_2.json), [plain scores](scaled_gym.json),
[Meep](scaled_meep.json)).

| Design, shrunk by 2% | Official score, 64-bit | Plain formulation | Meep, 50 per µm | Meep, 80 per µm |
|---|---|---|---|---|
| **Noise start, seed 1** | **15.042** | 12.83 | **13.54** | **13.23** |
| Noise start, seed 0 (our first design) | 14.204 | 13.05 | **13.44** | **13.20** |
| Noise start, seed 2 | 14.047 | 13.02 | **13.64** | **13.55** |
| Noisy ring start, seed 1 | 13.574 | 13.32 | 14.09 | – |
| Noisy ring start, seed 2 | 13.387 | 12.78 | 13.82 | – |
| Ring start | 13.139 | 12.98 | 13.50 | – |
| `94f96099`, best entry | 13.948 | 12.16 | 13.07 | 12.52 |

**All three noise seeds lead in both solvers.** At 80 cells per µm ([data](scaled_meep_80.json)) the leads of seeds
0, 1 and 2 are 5.4, 5.7 and 8.2%. From 80 to 100 cells, the scores of the two designs we tested moved by less than 0.5%. Shrinking further raises the Meep score, to 15.7 at 5%, and lowers the
official one below the published design's.

The ring designs lose too much official score at 2%. Shrunk by 1.5%, the two noisy ones lead in both gym
formulations (14.33 and 14.19 officially, in 32-bit), but neither reaches seed 1's scores. Seed 1 shrunk by
2.5% scores 14.387 officially.

The design with our best official score (ring start, wide filter) gets worse when shrunk: 8.3 to 10.4 in Meep.

**Unstable fields in Meep:** one run (seed 2, shrunk by 3.5%) stopped because its fields grew without limit,
long after the light had left. A coarse copy of that run does the same, at the same moment for Courant
numbers of 0.45, 0.5 and 0.55, so a smaller time step is no cure. **The cause is Meep's averaging of the
permittivity across slanted edges:** in a coarse test on another design, the fields grew with averaging on and died
away with it off. We keep it on, because accuracy needs it. It does not affect the scores: in the
coarse run the flux at 637 nm stayed within 0.15% from time 22 to 442, and the growth began after that. All runs
reported here had converged and stopped by time 166. The script now stops when the energy grows, and
keeps the flux from the quietest moment if it had settled to 0.5%. A shorter light pulse gives the same flux to
within 0.02% on a stable design, but did not rescue the two designs we tried it on.

### Fine-tuning for both formulations

Three of our fine-tuned designs, fine-tuned again for 60 steps on the mean of the official and plain scores
([data](dual_finish.json)). All are legal at 60 nm or wider. In Meep at 80 cells per µm ([data](dual_meep_80.json)), seed 1 scores **13.85**, 10.7% above
the published design. The other two hit the instability described above, also with a shorter pulse, so they have no Meep score.

| Design | Official score, 64-bit | Plain formulation, before | Plain formulation, after |
|---|---|---|---|
| Noise start, seed 0, filter 13 px | 14.774 | 11.41 | 13.36 |
| Noise start, seed 1 | 14.648 | 11.45 | 13.85 |
| Noise start, seed 2 | 14.100 | 11.61 | 13.70 |
| Our record design (seed 1, shrunk by 2%) | 15.042 | – | 12.83 |
| `94f96099`, best entry | 13.948 | – | 12.16 |

Enlarging these designs a little trades physical performance for official score ([scan](dual_scan.json),
[64-bit scores](dual_claims.json), [Meep](final_meep_80.json)):

| Design | Official score, 64-bit | Plain formulation | Meep, 80 per µm | Min. width / spacing |
|---|---|---|---|---|
| Seed 1, enlarged by 1.5% | 15.271 | 12.48 | 12.41 | 55 / 60 nm |
| Seed 1, enlarged by 1% | 15.066 | 13.02 | 12.75 | 55 / 60 nm |
| Seed 0, filter 13 px, enlarged by 1% | 14.864 | 12.67 | – | 65 / 75 nm |
| **Our record design** | **15.042** | 12.83 | **13.23** | 60 / 60 nm |
| Seed 1, not enlarged | 14.648 | 13.85 | **13.85** | 60 / 60 nm |
| `94f96099`, best entry | 13.948 | 12.16 | 12.52 | 50 / 50 nm |

**How we chose:** among designs with both scores, we took the one whose smaller lead over the published design
is largest. Our record design leads by 7.8% officially and 5.7% in Meep. Seed 1 tuned for both formulations
leads by 5.0 and 10.7%, and is probably the better device to make.

**Searching for both formulations from the start did not work.** Six such searches ([data](dual_searches.json))
gave legal designs of at most 12.98 officially, though one reached 16.59 in the plain formulation. Copies of
the four best, enlarged by 1 to 3% ([data](enlarge_scan.json)), stayed below 13.6 officially.

## Does the lead depend on the number of Fourier terms?

Within the gym's solver, only its size does. Our first design, before shrinking, scores higher at all six term counts, though it was optimised only at
1200 (gym solver, 5 nm grid, 32-bit; [data](convergence.json)):

| Fourier terms | Our first design | `94f96099` | Lead |
|---|---|---|---|
| 793 | 13.58 | 10.93 | 24% |
| 997 | 15.97 | 13.31 | 20% |
| **1201 (default)** | **14.49** | **13.95** | **4%** |
| 1405 | 14.24 | 12.90 | 10% |
| 1605 | 15.44 | 13.37 | 15% |
| 2001 | 14.21 | 13.86 | 3% |

The scores swing by about 10% without settling, so neither design's converged value is known better
than that. These runs all use one solver, so they do not replace the Meep check.

## Target: the invrs-gym leaderboard

Values are as published in
[`leaderboard.txt`](https://github.com/invrs-io/leaderboard/blob/ed27c5c872940658e637ef37b6554e01785bd04c/challenges/photon_extractor/leaderboard.txt),
rounded to two decimals. That file gives sizes in pixels; one pixel is 5 nm.

| Rank | Design | Eval metric | Min. width | Min. spacing |
|---|---|---|---|---|
| 1 | `94f96099` | 13.93 | 50 nm | 50 nm |
| 2 | `d6d223a4` | 13.09 | 50 nm | 55 nm |
| 3 | `fcdbc228` | 12.99 | 50 nm | 80 nm |
| 4 | `ce21636d` | 12.86 | 50 nm | 50 nm |
| 5 | `92aac5ee` | 12.52 | 50 nm | 80 nm |
| 6 | `70cd37dc` | 12.24 | 50 nm | 80 nm |
| 7 | `8569349c` | 12.09 | 80 nm | 85 nm |
| 8 | `13894a93` | 11.59 | 80 nm | 85 nm |
| 9 | `1dda77f3` | 11.34 | 80 nm | 80 nm |

- **Our design would rank first**, with 15.04 at 60 nm width and spacing. A binary design must score above 13.93. The challenge asks for 50 nm
  minimum width and spacing.
- **Methods:** all nine were submitted by the gym's author, @mfschubert. The leaderboard does not
  say how they were made. The [gym paper](https://arxiv.org/abs/2410.24132) (section 3.7) says only
  that its design came from topology optimisation with 80 nm minimum length scale constraints. It
  quotes 12.1 for that design and 11.3 for the original design of
  [Chakravarthi et al.](https://arxiv.org/abs/2007.12344).
- **What the designs share:** four-way symmetry, solid GaP at the centre, and a GaP fill of 0.30 to
  0.46. We use this only to choose generic ring and pillar starts. No published design is used as
  a starting point.

More sources and settings are in [`notes/literature.md`](notes/literature.md).

## Checks on a GPU

One NVIDIA TITAN RTX, default settings (1200 terms, 5 nm grid) unless stated, full-precision
matrix products.

| Design | Published | Ours, 64-bit | Ours, 32-bit |
|---|---|---|---|
| `94f96099` (best entry) | 13.931 | 13.948 | 13.952 |
| `8569349c` | 12.089 | 12.103 | 12.106 |

- Our scores of the published designs are about 0.1% above the published ones. A design of ours
  therefore counts as better only if it beats 13.931 and also our own 64-bit score of `94f96099`.
- A step (loss and gradient) takes 6.8 s and 5.3 GB of GPU memory at the defaults, 2.8 s at 800
  terms and 1.6 s at 600 terms on a 10 nm grid.
- We tried a solver that splits the eigenproblem by symmetry. It was only 1.5 times faster, and on
  a binary design its gradient had a cosine similarity of 0.45 with the standard one, so we
  removed it.

### Memory and speed of the adjoint steps

| | Stock | Ours |
|---|---|---|
| Level-set fine-tuning, peak memory on the 5 nm grid | about 61 GB (estimated) | 1.48 GB (measured with few terms, CPU) |

`invrs_opt.levelset_lbfgsb` stores its whole basis for the reverse pass, so it cannot run at full resolution on a
24 GB GPU. We replaced the basis with two small matrices. We found no safe way to speed up the simulation itself.

### Gradients

Every design gradient is a reverse-mode (adjoint) gradient. fmmax holds its tangent field fixed
when it differentiates. With the field held fixed, central differences agree with our gradient to
better than 1 part in 10 million (40 terms, 64-bit). When the field may move, the gap was 2.5% along
one random direction at 40 terms, and much larger at 20 terms. At 1200 terms (64-bit, RTX 3090) our
gradient predicts the real change to within 1 to 6%, on a soft and on a binary test design. That is
good enough to optimise with.

On those two test designs, 32-bit gradients had a cosine similarity of 0.95 and 0.98 with 64-bit
ones, and 32-bit scores were 6% and 16% too low. The best designs are far less sensitive (14.508
against 14.490), but only 64-bit scores count here. A 64-bit step takes about 12 times as long.

## Reduced simulations are not comparable with the leaderboard

We scored two published designs at reduced settings (10 nm grid, 32-bit). The data up to
401 terms are in [`fidelity.json`](fidelity.json).

| Fourier terms | `8569349c` | `94f96099` |
|---|---|---|
| 193 | 4.32 | 5.65 |
| 293 | 5.59 | 8.12 |
| 401 | 4.57 | 6.60 |
| 593 | 9.33 | 9.56 |
| 793 | 10.63 | 10.46 |
| Published | 12.09 | 13.93 |

The scores do not rise steadily, and at 793 terms the two designs come out in the wrong order.
At 293 terms the bare-diamond flux for the z dipole even
comes out negative, which is unphysical. Low term counts can also be exploited: in a four-step
test at 193 terms, the optimiser reached 35.9 before binarising and 6.0 after. The notebook
therefore ranks and refines designs at the challenge's default 1200 terms and 5 nm grid.
