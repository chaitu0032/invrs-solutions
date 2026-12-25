# invrs-solutions

Designs for the photonic inverse-design challenges of [invrs-gym](https://github.com/invrs-io/gym), with
the code that made them and the checks behind each score. In nine challenges, our design scores above
every entry that the [invrs-io leaderboard](https://github.com/invrs-io/leaderboard) lists or has ever
listed (commit `ed27c5c`, checked in December 2026).

The invrs-io leaderboard and gym are archived, that is, read-only, so these entries could not be submitted
upstream. They are listed alongside the original entries in
[our fork of the leaderboard](https://github.com/chaitu0032/leaderboard). Where a page here speaks of submitted
designs, it means these nine.

This is an independent project, not affiliated with invrs.io.

## Records

Higher is better. Every score comes from the leaderboard's own unmodified `scripts/eval.py`. The "board" links lead
to the original leaderboard. "(archived)" after a score marks an entry that was removed there in October 2025, before
the whole leaderboard was archived.

| Challenge | Our score | Best leaderboard entry | Independent solver: ours | Independent solver: best entry |
|---|---|---|---|---|
| [`ceviche_waveguide_bend`][c] ([board][b1]) | **0.9385** | 0.6548 (archived) | 0.9327 to 0.9335, finite elements | 0.6182 to 0.6199 |
| [`ceviche_beam_splitter`][c] ([board][b2]) | **0.4607** | 0.1031 (archived) | 0.4423 to 0.4447, finite elements | 0.1023 to 0.1320 |
| [`ceviche_mode_converter`][c] ([board][b3]) | **0.9311** | 0.9095 | 0.9229 to 0.9275, finite elements | 0.9116 to 0.9119 |
| [`ceviche_power_splitter`][c] ([board][b4]) | **0.0942** | 0.0090 | 0.0933 to 0.0941, finite elements | not possible, grey pixels |
| [`ceviche_wdm`][c] ([board][b9]) | **0.5768** | 0.1506 (archived) | 0.4676 to 0.5062, finite elements | 0.0611 to 0.0793 |
| [`diffractive_splitter`][s] ([board][b5]) | **0.7415** | 0.5964 | 0.725, Meep | 0.587 |
| [`meta_atom_library`][a] ([board][b6]) | **0.9795** | 0.9514 | 0.9734, Meep (not converged) | 0.9430 |
| [`metalens`][m] ([board][b7]) | **28.41** | 20.02 (listed as 19.95) | 27.04, finite elements | 20.52 |
| [`photon_extractor`][p] ([board][b8]) | **15.04** | 13.95 (listed as 13.93) | 13.34, Meep | 12.53 |

How each score was verified:

1. **Official scorer.** We ran the leaderboard's script on our designs and on the published ones, in the
   same environment. See [`results/leaderboard_rescore`](results/leaderboard_rescore/README.md).
2. **Design rules.** Our designs are binary and meet the challenge's minimum width and spacing, measured
   with the leaderboard's own tool. They also keep its fixed pixels, symmetry and value ranges.
3. **Another solver.** A second simulation method also ranks our design first in the eight challenges where
   it could check both designs. In the power splitter it could check only ours, which stays above the best
   entry's official score.

Details per challenge: [ceviche](results/ceviche/README.md) and [its checks](results/verification/README.md),
[diffractive splitter](results/diffractive_splitter/README.md),
[meta-atom library](results/meta_atom_library/README.md), [metalens](results/metalens/README.md) and
[photon extractor](results/photon_extractor/README.md).

### Limits of these claims

- "Best entry" covers the leaderboard's current and archived entries, not every published design.
- **Edge roughness.** The official size check ignores roughness of one pixel at the edges of large features. With
  nothing ignored, seven of the nine designs still meet their limit. Two do not: `metalens` measures 5/5 px officially
  and 1/1 px strictly, where 156 of its 40,000 pixels break the limit of 5 px, and `diffractive_splitter` 10/10 px and
  2/1 px, where 54 of its 32,400 pixels break the limit of 10 px. Both are valid entries by the leaderboard's rule.
- **Rough versions.** Four of the ceviche designs have a rough version that scores higher, such as 0.9767 for the bend,
  but only passes with that allowance. We [do not claim those](results/ceviche/README.md#rough-versions).
- **`ceviche_wdm`.** The design works only in a narrow band: its score turns negative if the spectrum moves by
  2.5 nm. Earlier designs of ours score up to 0.87 officially, but finite elements do not support them, so we do
  not claim them. See [its report](results/verification/wdm/README.md).
- **Metalens and photon extractor.** The official solver's settings flatter these designs. The independent
  values are closer to what a real device would do.
- **Meta-atom library.** Meep has not converged there, so it supports the ranking, not the exact score.

Work in progress, not included here: the `bayer_sorter` and `metagrating` challenges, and tomography with the
Born series solver.

## Score a design yourself

You need `git` and [uv](https://docs.astral.sh/uv/). This scores the mode converter with the leaderboard's
own script, on the CPU, in one to two minutes:

```bash
git clone https://github.com/chaitu0032/invrs-solutions.git
cd invrs-solutions
git clone https://github.com/invrs-io/leaderboard.git leaderboard
git -C leaderboard checkout ed27c5c

uv venv --python 3.12 env
uv pip install --python env/bin/python -r tools/leaderboard_rescore/requirements.txt ./leaderboard

env/bin/python tools/leaderboard_rescore/prepare.py --designs . --leaderboard leaderboard \
  --out work --tasks mode
env/bin/python tools/leaderboard_rescore/score_task.py work/mode out
```

The last line prints the score, and `out/mode.json` holds the details. Other tasks are `bend`, `beam`,
`power`, `wdm`, `splitter`, `atoms-best`, `metalens` and `photon`; a name that starts with `pub-` is a published
design. For `atoms-best`, put `JAX_ENABLE_X64=1` before the last command, because the leaderboard's script
stops with a type error otherwise. The larger ones take several minutes and up to 7 GB of memory. To run a
task again, delete its folder in `work` first.

## Make the designs again

- The [`notebooks/`](notebooks) repeat the searches and install what they need. Most want a GPU, for example
  on Colab.
- The README of each folder in [`results/`](results) gives the method, the seeds and the commands.

Runs on another machine take a slightly different path, so expect a similar score, not the same design.

## Contents

| Folder | Content |
|---|---|
| `src/invrs_solutions/` | Optimisers and checks, one package per challenge |
| `src/invrs_solutions/born_series/` | A Born series solver for Maxwell's equations in JAX, written from the papers alone |
| `src/invrs_solutions/neural_param/` | A comparison of neural and pixel parametrisations |
| `results/` | Designs, scores and reports |
| `notebooks/` | Notebooks that repeat the searches |
| `tools/leaderboard_rescore/` | Scores saved designs with the leaderboard's script |
| `scripts/` | Builds the ceviche notebooks, and checks the ceviche designs with finite elements |
| `tests/` | Tests; run them with `uv run pytest` |

Some result files name runs and jobs of our development, which are not published.

## Licence

[MIT](LICENSE). Some published designs are included for comparison; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[c]: https://invrs-io.github.io/gym/notebooks/challenges/ceviche_challenges.html
[s]: https://invrs-io.github.io/gym/notebooks/challenges/diffractive_splitter.html
[a]: https://invrs-io.github.io/gym/notebooks/challenges/meta_atom_library.html
[m]: https://invrs-io.github.io/gym/notebooks/challenges/metalens.html
[p]: https://invrs-io.github.io/gym/notebooks/challenges/photon_extractor.html
[b1]: https://github.com/invrs-io/leaderboard/tree/main/challenges/ceviche_waveguide_bend
[b2]: https://github.com/invrs-io/leaderboard/tree/main/challenges/ceviche_beam_splitter
[b3]: https://github.com/invrs-io/leaderboard/tree/main/challenges/ceviche_mode_converter
[b4]: https://github.com/invrs-io/leaderboard/tree/main/challenges/ceviche_power_splitter
[b5]: https://github.com/invrs-io/leaderboard/tree/main/challenges/diffractive_splitter
[b6]: https://github.com/invrs-io/leaderboard/tree/main/challenges/meta_atom_library
[b7]: https://github.com/invrs-io/leaderboard/tree/main/challenges/metalens
[b8]: https://github.com/invrs-io/leaderboard/tree/main/challenges/photon_extractor
[b9]: https://github.com/invrs-io/leaderboard/tree/main/challenges/ceviche_wdm
