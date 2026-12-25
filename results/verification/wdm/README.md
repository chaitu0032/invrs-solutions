# The full-size demultiplexer

`refine-s0-1225-133413-ae88` (in [../../ceviche](../../ceviche/README.md)) beats the leaderboard's best entry in every solver we
tried. All values are the challenge's metric at its six wavelengths; higher is better. Only the first row is an official score.

| Solver | Ours, claimed (`ae88`) | Ours, not claimed (`e45e`) | Leaderboard's best |
|---|---|---|---|
| Official: ceviche, 10 nm grid | **0.5768** | 0.8505 | 0.1506 |
| ceviche, 5 nm grid, same shapes | 0.5211 | 0.1248 | 0.0874 |
| Finite elements, pixels as drawn | 0.5062 | -0.3794 | 0.0611 |
| Finite elements, edges smoothed | 0.4676 | -0.0943 | 0.0793 |
| Width/spacing, nothing ignored | 10/10 px | 1/1 px | 10/10 px |

**What changed.** The 10 nm grid shifts spectra by 1.1 to 1.25 nm, and `e45e` only works without that shift (see below). `ae88` was
refined from it for the worst score of the spectrum moved by -2, 0 and +2 nm, keeping 10/10 px with no edge roughness ignored.

**Limits of the claim**

- The solvers agree on the order, not on the value: 0.47 to 0.58. Our script's verdict for finite elements is "mixed",
  not "agrees", because a main port's power changes by 0.013 to 0.014 and its limit for "agrees" is 0.005. A
  shift of 1.10 nm (as drawn) or 1.25 nm (smoothed) explains most of it, leaving 0.003 or 0.007.
- The margin in wavelength is narrow. In the official solver the score stays between 0.47 and 0.58 at every shift we tested within
  2 nm, but falls to -0.54 and -0.42 at -2.5 and +2.5 nm. A real device would need much more tolerance than that.
- The other two starts of the same job ended lower: 0.35 when stopped, and -2.3.

Data: [robust/official_eval.txt](robust/official_eval.txt) and [robust/design_checks.txt](robust/design_checks.txt) (unmodified `eval.py`, commit
`ed27c5c`; binary, no fixed pixel broken), [robust/spectrum.csv](robust/spectrum.csv) (10 nm scan and 5 nm grid),
[fem/robust](fem/robust) (all 15 trust checks passed; the last mesh refinement changed no power by more than 0.0003).

# An earlier design that we do not claim

`refine-s0-1225-100622-e45e` (not included here) scores 0.8505 with the leaderboard's own
function, against 0.1506 for its best entry. An independent solver puts it **below** that entry, so it
is not a record. All values are the challenge's metric at its six wavelengths; higher is better.

| Solver | Ours | Leaderboard's best |
|---|---|---|
| Official: ceviche, 10 nm grid | **0.8505** | 0.1506 |
| ceviche, 5 nm grid, same shapes | 0.1248 | 0.0874 |
| Finite elements, pixels as drawn | -0.3794 | 0.0611 |
| Finite elements, edges smoothed | -0.0943 | 0.0793 |
| Finite elements as drawn, spectrum moved by the best-fitting shift | 0.834 | 0.146 |

Only the first row is an official score.

**Why they differ.** The 10 nm grid shifts the spectrum. Over 41 wavelengths from 1260 to 1300 nm, the
largest difference in any port power between the official solver and finite elements (as drawn) is:

| | As computed | After the best shift | Shift |
|---|---|---|---|
| Ours | 0.198 | 0.0033 | 1.10 nm |
| Leaderboard's best | 0.174 | 0.0041 | 1.25 nm |

Going from a 10 nm to a 5 nm grid moves our spectrum by 0.80 nm (0.0014 left), and from 5 nm to finite
elements by 0.25 nm more (0.0012 left). A second-order grid error would give about three quarters and one
quarter of the total, as found.

**Why ours fails.** The optimiser fitted the pass bands tightly to the six wavelengths. Moving all of them by
1 nm in the official solver lowers our score to -0.20 or -0.10, depending on the direction; the leaderboard's
design keeps 0.09 or 0.19. In finite elements our losses are at 1275 and 1295 nm, where the power sent to
the wrong port reaches 0.0138; the limit is 0.01.

`refine-s0-1225-112508-344f` of the same sweep scores 0.8678 in our own run. It was not checked with finite elements.
It was made in the same way, so we expect the same weakness and do not claim it either.

## Checks of the official score

- [official_eval.txt](official_eval.txt): output of the leaderboard's `scripts/eval.py` at commit
  `ed27c5c`, unchanged, 64-bit, with our own package absent. The controls behave as expected: the
  leaderboard's design gives 0.150588, our start -4.641, and an illegal 20 nm design is measured at 2/2 px.
- [design_checks.txt](design_checks.txt): binary, no fixed pixel broken, default settings, 8/8 px. With no
  edge roughness ignored it measures 1/1 px, and the leaderboard's design 10/10 px. The latter breaks 32 fixed pixels.
- [packages_unmodified.json](packages_unmodified.json): installed files against the hashes in each package.
- [fem/](fem): finite elements; all 30 trust checks passed, and the last mesh refinement changed no power by more than
  0.0005. Three mesh levels were used, one fewer than for the smaller devices.
- [spectrum.csv](spectrum.csv): both solvers at 1 nm steps, and ceviche at 5 nm (`spectrum.py`). A first set of 5 nm
  runs had its absorbing layer over the ports, through an error in our script; it was discarded and is not included.
