# A modified Born series solver, tested against the solvers we use

A wave solver for JAX that needs only FFTs and a few copies of the field in memory. This page
answers two questions: how accurate and fast is it, and where is it worth using?

## Result

- **It is accurate.** The field scattered by a cylinder (n = 2.4, radius half a wavelength) is
  within **0.035%** of the exact Mie solution on a 5 nm grid when the field points along the
  cylinder. When it points across, the error is 0.50%, or 0.11% away from the edge.
- **It agrees with finite elements.** On five ceviche designs the score differs by at most
  0.0007. On three metalenses it differs by at most 0.5%, once the absorbing boundary is thick
  enough. With a thinner one it was off by up to 2.4%.
- **It confirms our designs.** All four ceviche designs and the metalens keep their quality when
  solved with an independent method on finer grids.
- **It pays off on large structures.** A 5 mm wide lens with 22,727 pillars, 88 million grid
  points, took **63 s and 8.5 GB** on one RTX 2080 Ti.
- **It is the wrong tool for small 2D problems and for metals.** A direct solver is faster on the
  former, and the error stays near 5% on the latter when the field crosses the surface.

![Error, metalens convergence, cost and whole-lens efficiency](born_series.png)

Everything here is a **cross-check**, except the columns named *official*. Official scores come
from the unmodified invrs-gym challenges with their own `eval_metric`.

## Method

Maxwell's equations are rewritten so that the unknown field equals a source plus a scattering
term, `E = G (S + V E)`. `G` is the response of a uniform medium, which is a multiplication after
an FFT, and `V` is what remains of the permittivity. The plain Born series repeats this step, and
diverges for strong scattering. The modified series adds an artificial loss to the uniform medium
and removes it again in `V`, and a preconditioner makes every step a contraction. It therefore
converges for any structure without gain.

One iteration costs one FFT and one inverse FFT per field component. Three ways to iterate are
included:

| Method | What it does | Where it did best | Where it failed |
|---|---|---|---|
| Plain series | Repeats the step | Weak contrast, as in the benchmark below | Thousands of iterations at n = 2.4; metal with the field across |
| GMRES (default) | Best combination of the last 10 steps | Robust; metals | Stalls on resonant structures such as the metalens |
| COCR | Short recurrence for symmetric systems | Dielectric cylinders, ceviche, metalens, 5 mm lens | Metals; open, nearly lossless benchmark cases |

No single method won everywhere. Every solve reports its residual, so a stall is visible.

Material edges are handled by averaging the permittivity over each grid cell, with the harmonic
mean across the edge. Boundaries are absorbing layers.

**The implementation is independent and based on the papers alone:**

- Osnabrugge, Leedumrongwatthanakun and Vellekoop, *A convergent Born series for solving the
  inhomogeneous Helmholtz equation in arbitrarily large media*, 2016,
  [arXiv:1601.05997](https://arxiv.org/abs/1601.05997).
- Krüger, Brenner and Kienle, *Solution of the inhomogeneous Maxwell's equations using a Born
  series*, Optics Express 25(21), 25165–25182, 2017.
- Osnabrugge, Benedictus and Vellekoop, *Ultra-thin boundary layer for high-accuracy simulations
  of light propagation*, Optics Express 29(2), 1649–1658, 2021,
  [doi:10.1364/OE.412833](https://doi.org/10.1364/OE.412833).

The source code of `wavesim`, `wavesim_py`, `anysim` and `ucl-bug/lbs` was not opened. WaveSim is
AGPL-3.0. It ran only as an installed package inside cloud jobs, as an outside reference, and no
code of it is in this repository.

## Validation against Mie theory

A cylinder in air at a wavelength of 1 µm. The error is the root-mean-square difference from the
exact field, relative to that field. *Away* leaves out the 0.1 µm next to the surface.

| n = 2.4, radius 0.5 µm | 40 nm grid | 20 nm | 10 nm | 5 nm |
|---|---|---|---|---|
| Field along the cylinder | 2.54% | 0.48% | 0.12% | **0.035%** |
| Field across it | 1.99% | 1.08% | 0.72% | **0.50%** |
| Field across it, away | 1.52% | 0.49% | 0.23% | 0.11% |

Iterations and time to a residual of 1e-8 on the 5 nm grid, on an RTX 2080 Ti in double precision:

| Method | Along: iterations | Along: time | Across: iterations | Across: time |
|---|---|---|---|---|
| COCR | 190 | 1.2 s | 169 | 2 s |
| GMRES | 390 | 4.7 s | 310 | 7.8 s |
| Plain series | 5000 (limit) | 23 s | 3531 | 37 s |

The plain series was also tuned on its own, on the 20 nm grid. Its best was 2296 iterations along
the cylinder and 1824 across.

Other cylinders. Where two iteration counts are given, they are for the field along and across:

| Cylinder | Grid | Error along | Error across | COCR iterations | GMRES iterations |
|---|---|---|---|---|---|
| n = 1.5 | 10 nm | 0.031% | 0.33% | 121, 145 | 120, 120 |
| n = 3.5 | 10 nm | 0.60% | 1.32% | 353, 361 | 5000 (limit), 1950 |
| n = 2.4, radius 1 µm | 20 nm | 0.20% | | 254 | 1020 |
| n = 2.4, radius 2 µm | 20 nm | 1.2% | | 586 | 5000 (limit) |
| n = 2.4, radius 4 µm | 20 nm | 1.5% | | 1610 | 5000 (limit) |
| Metal, 0.2 + 3.4i | 10 nm | 0.090% | 6.9% | fails, fails | 260, 2950 |
| Metal, 0.2 + 3.4i | 5 nm | | **4.7%** | fails | 3230 |

## Cross-check of the ceviche designs

*Official equations* is this solver made to use the same finite differences as the official one.
It shows that the setup is the same. *This solver* is the spectral form on a grid three times finer
than the official one. *Finite elements* is our earlier check with the pixels drawn as squares. Our designs here
are the [rough versions](../ceviche/README.md#rough-versions), not the ones we submit to the leaderboard.

| Design | Official | Official equations | This solver, 3× grid | Finite elements |
|---|---|---|---|---|
| Waveguide bend, ours | 0.9767 | 0.9767 | 0.9726 | 0.9725 |
| Mode converter, ours | 0.9378 | 0.9378 | 0.9353 | 0.9352 |
| Beam splitter, ours | 0.4724 | 0.4725 | 0.4571 | 0.4573 |
| Power splitter, ours | 0.09468 | 0.09466 | 0.09449 | 0.0945 |
| Waveguide bend, published | 0.6548 | 0.6549 | 0.6195 | |
| Mode converter, published | 0.8536 | 0.8534 | 0.8400 | |
| Mode converter, published, 6 px | 0.9095 | 0.9095 | 0.9116 | |
| Beam splitter, published | 0.1031 | 0.1027 | 0.1313 | 0.1320 |
| Power splitter, published | 0.00904 | 0.00902 | 0.00609 | |

Our designs keep their lead over the published ones on the finer grid. The official grid is coarse
enough to shift scores by up to 0.035, for the published bend.

Time for all six wavelengths of one design on the official grid spacing:

| Method, RTX 2080 Ti | Iterations, worst wavelength | Time |
|---|---|---|
| COCR, double precision | 246–496 | 3.1–8.9 s |
| GMRES, double precision | 270–790 | 8–31 s |
| GMRES, single precision | 170–430 | 1.1–4.6 s |
| Plain series, double precision | 1417–4433 | 13–44 s |
| *Official solver, one CPU core* | direct | 24–72 s |

Single precision changed the scores by less than 0.0001. Memory stayed below 2.9 GB, also on the
3× grid. Our finite-element runs took from about 3 to 30 minutes.

For comparison, the GPU direct solver benchmarked on the `invrs-solve-all` branch factorises and
solves six wavelengths of the mode converter in about 0.2 s on an RTX 5060 Ti, plus 1.3 s of
planning once.

## Cross-check of the metalens

The score is the smallest focal enhancement of the three wavelengths.

| Design | Official | This solver, thin absorber | This solver, thick absorber | Finite elements | RCWA, highest resolution |
|---|---|---|---|---|---|
| Ours | 28.64 | 26.96 | **26.96** | 27.04 | 26.81 |
| Published, raelch 70 nm | 20.15 | 20.79 | **20.43** | 20.52 | 20.56 |
| Published, mfschubert | 19.14 | 17.62 | **18.11** | 18.05 | 17.94 |

The *thin* absorber is 2.5 µm deep and was run on a 5 nm grid. The *thick* one is 10 µm deep and was
run on a 10 nm grid. Values are for Ex polarisation. Finite elements and RCWA are from
`results/metalens/README.md`.

- **The absorber was the largest error.** With the thin one, the mfschubert lens came out 2.4% below
  finite elements, and refining the grid did not help. RCWA sided with finite elements, so the
  absorber was tested on purpose. Thickening it from 2.5 to 5 and 10 µm moved the score from 17.62
  to 17.90 and 18.11. With the thick absorber all three scores are within 0.5%.
- **Single wavelengths can still be off by more.** Our lens at 550 nm gives 28.19 with the thick
  absorber and 28.60 with the thin one, against 28.82 from finite elements and 28.66 from RCWA.
- **The grid matters less.** Going from 6.7 to 5 nm changed the scores by less than 0.2%. Averaging
  the permittivity at each edge or using the pixels as drawn gives the same score within 0.3%.
- **Only COCR solved this problem in reasonable time.** It took about 1600 to 2700 iterations with the
  thin absorber: 15 s for all three wavelengths on a 20 nm grid and 4 minutes on a 5 nm grid, in
  3 GB, on an RTX 2080 Ti. GMRES was still at a residual of 1e-6 to 1e-5 after 12,000 iterations.
- **Thick absorbers cost iterations.** On the 10 nm grid COCR needed up to 6189, and two solves
  stalled: raelch at 550 nm, which does not set its score, and one of our lens at 650 nm with a
  weaker absorber. That second setting is not used here.
- The raelch design has pixels between solid and void. Their refractive index is mixed, as the
  official scorer does.

## Comparison with WaveSim, MacroMax, chromatix and Meep

These are the test cases of the public `wavesim_benchmarks` repository, run unmodified for WaveSim,
MacroMax and Meep. This solver and chromatix (commit `ce14829`) solved the same cases. Everything
ran on one RTX A4000, except Meep, which used 4 CPU processes. Times are the fastest repeat. The
error is the relative squared error that the benchmark defines, after fitting one overall factor to
every solver's field. It is not comparable with the Mie table above. Every solver's run at every
grid is in `summary.json`.

| Case, points per wavelength | This solver, plain series | This solver, GMRES | MacroMax | WaveSim | chromatix | Meep |
|---|---|---|---|---|---|---|
| 1D free space, 10 | 6.9e-07, 8.8 ms | 6.9e-07, 12 ms | 7.9e-07, 5.7 ms | 6.7e-06, 48 ms |  | 3.7e-01, 110 ms |
| 1D free space, 40 | 7.0e-07, 7.8 ms | 7.0e-07, 12 ms | 6.2e-07, 5.5 ms | 5.1e-06, 49 ms |  | 7.4e-03, 485 ms |
| 2D free space, 10 | 1.3e-06, 14 ms | 1.3e-06, 31 ms | 1.0e-06, 15 ms | 5.6e-06, 56 ms |  | 8.0e-01, 2.0 s |
| 2D free space, 20 | 8.1e-07, 37 ms | 7.9e-07, 85 ms | 4.3e-07, 23 ms | 5.0e-06, 78 ms |  | 7.8e-02, 21.1 s |
| 3D free space, 10 | 6.3e-06, 9.8 ms | 6.3e-06, 24 ms | 7.5e-06, 12 ms | 2.8e-05, 19 ms |  |  |
| Cylinder, 2D, 10 | 4.3e-03, 54 ms | 4.3e-03, 104 ms | 3.2e-03, 22 ms | 5.7e-03, 69 ms | 4.3e-03, 114 ms | 3.4e-01, 5.3 s |
| Cylinder, 2D, 20 | 1.5e-03, 213 ms | 1.5e-03, 620 ms | 1.7e-03, 121 ms | 4.5e-03, 269 ms | 1.5e-03, 3.4 s |  |
| Sphere, 3D, 5 | 8.2e-03, 7.3 s | 8.3e-03, 14.6 s | 1.1e-02, 7.7 s | 1.5e-02, 13.4 s | 8.4e-03, 44.1 s |  |

- **This solver and MacroMax were the fastest**, and neither won every case.
- The **3D sphere** ran 1.8 times faster than WaveSim and with the lowest error of the five.
- The solvers stop by different rules, so small differences in the free-space errors reflect
  tolerances. In the cylinder and sphere cases the grid sets the error.
- Meep needs much finer grids here because it steps through time with finite differences.
- MacroMax needs the fewest iterations. Ours are cheaper, so the times end up close.
- COCR stalled on these cases, so it is not in the table.

## A lens too large for finite elements

Metalenses are usually designed one pillar at a time, from a library of periodic *unit cells*. That
ignores how neighbouring pillars affect each other. This solver can check a whole lens at once. The
lens is a row of 1D pillars, and the efficiency is the light that reaches the focus.

| Lens width | Grid points | Iterations | Time | Memory | Whole lens | Unit cells |
|---|---|---|---|---|---|---|
| 20 µm | 0.5 M | 1280 | 1.3 s | 0.1 GB | 54.5% | 70.8% |
| 100 µm | 1.9 M | 1300 | 4.0 s | 0.3 GB | 54.3% | 69.9% |
| 500 µm | 8.9 M | 1210 | 23 s | 1.5 GB | 53.2% | 69.7% |
| 2 mm | 35 M | 1250 | 68 s | 5.7 GB | 52.8% | 69.5% |
| 5 mm (COCR) | 88 M | 1099 | 63 s | 8.5 GB | 52.5% | 69.4% |

All of these are f/1 in single precision to a residual of 1e-4, on an RTX 2080 Ti. The number of
iterations does not grow with the width, so time grows in step with the number of points.

**Unit cells overstate this lens by 16 to 18 percentage points.** The gap is coupling between
neighbours. It shrinks as the lens bends light less: 15.6 points at f/1, 5.5 at f/4 and 1.7 at f/16
for a 100 µm lens. It is not a numerical error: a grid twice as fine, an absorber twice as thick and
double precision with a tighter tolerance each moved the gap by less than 2 points.

## Where to use it

| Use it for | Use something else for |
|---|---|
| Large, open dielectric structures: whole metalenses, thick scattering media | Small 2D devices with a fixed grid: a direct solver on the GPU is faster and gives gradients too |
| An independent check of a design, with no mesh to build | Metals with the field across the surface: finite elements |
| 3D volumes, where direct solvers run out of memory | Fields right at a material edge: finite elements |
| Gradients: the solver is differentiable, with one extra solve per gradient | Sharp resonances, where hundreds of iterations become thousands |

The gradient agrees with finite differences to 1e-6. **No challenge was optimised with it.** The
ceviche designs already come from a faster solver that uses the official equations.

## Limits

- **Absorbers need checking for each problem.** They were good enough at the first try for ceviche,
  but not for the metalenses. The metalens panel of the figure uses the thin absorber.
- 3D was tested on free space and one sphere, not on a design.
- The metal check covers one material and one cylinder.
- Times come from different rented GPUs, as stated with each table. Compare within a table only.
- The notebook was generated from the source and its gradient cell was checked locally. It has not
  been run on Colab.

## Cost

This work used about **$1.43** of rented machine time: hours of each job times the price of its
machine, listed in `data/cost.json`. Idle time shared with other projects is not included.

## Files

| Path | Content |
|---|---|
| `summary.json` | Every table above in full |
| `data/` | Raw results; those of the outside solvers are in `data/outside_solvers.json` |
| `designs/` | The designs checked. Published ones are from the MIT-licensed `invrs-io/leaderboard` |
| `src/invrs_solutions/born_series/` | The solver and the checks |
| `notebooks/born_series.ipynb` | A self-contained notebook for Colab |

To repeat the checks on a GPU:

```bash
python -m invrs_solutions.born_series.validate --help
python -m invrs_solutions.born_series.crosscheck_ceviche --help
python -m invrs_solutions.born_series.crosscheck_metalens --help
python -m invrs_solutions.born_series.benchmark --help
python -m invrs_solutions.born_series.large --help
python -m invrs_solutions.born_series.report results/born_series
python -m invrs_solutions.born_series.plot results/born_series
```
