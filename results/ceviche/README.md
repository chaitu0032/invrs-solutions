# Integrated photonics: five record designs

Final designs for the five full-size `ceviche` challenges of invrs-gym, on their 10 nm grid. These are the designs we
submit to the leaderboard.

| Challenge | Score | Width/spacing (px) | Best leaderboard entry | Finite elements, ours | Finite elements, best entry | Run |
|---|---|---|---|---|---|---|
| [`ceviche_waveguide_bend`](ceviche_waveguide_bend/design.png) | **0.9385** | 10/10 | 0.6548 (archived) | 0.9327 to 0.9335 | 0.6182 to 0.6199 | `refine-s0-1225-125128-0bed` |
| [`ceviche_beam_splitter`](ceviche_beam_splitter/design.png) | **0.4607** | 10/10 | 0.1031 (archived) | 0.4423 to 0.4447 | 0.1023 to 0.1320 | `refine-s0-1225-120538-9506` |
| [`ceviche_mode_converter`](ceviche_mode_converter/design.png) | **0.9311** | 8/8 | 0.9095 (6/6 px) | 0.9229 to 0.9275 | 0.9116 to 0.9119 | `refine-s0-1225-115025-d935` |
| [`ceviche_power_splitter`](ceviche_power_splitter/design.png) | **0.0942** | 8/8 | 0.0090 | 0.0933 to 0.0941 | not possible, grey pixels | `refine-s0-1225-123127-5cb4` |
| [`ceviche_wdm`](ceviche_wdm/design.png) | **0.5768** | 10/10 | 0.1506 (archived) | 0.4676 to 0.5062 | 0.0611 to 0.0793 | `refine-s0-1225-133413-ae88` |

- **Score.** The challenge's metric for the fully binary design, from the leaderboard's own script. Above zero, every
  port meets its limit at every wavelength.
- **Width/spacing.** The challenges ask for 8 px or more. The official size check ignores roughness of one pixel at the
  edges of large features; our designs give the same sizes with nothing ignored.
- **Best entry.** From [invrs-io/leaderboard](https://github.com/invrs-io/leaderboard); all its entries are listed in
  [leaderboard_ceviche.csv](../leaderboard_ceviche.csv). "Archived" entries were removed there in October 2025.
- **`ceviche_wdm`** works only in a narrow band. Read [its limits](../verification/wdm/README.md) before you use it.

The checks and their limits are in [`../verification`](../verification/README.md), and the published work we compared
with in [references_ceviche.md](../references_ceviche.md).

## Rough versions

Four designs have an earlier version that scores higher. Its edges have one-pixel roughness, so it meets the size limit
only because the official check ignores that: 8/8 px officially, and 1/1 px with nothing ignored. We do not claim these
scores. The files are here because some checks used them: the [Born series solver](../born_series/README.md), the
[photonics-opt-testbed](../leaderboard_rescore/TESTBED.md) and part of the [finite elements](../verification/README.md).

| Challenge | Score, rough | Run |
|---|---|---|
| [`ceviche_waveguide_bend`](ceviche_waveguide_bend/rough/design.png) | 0.9767 | `refine-s0-1224-230435-9d14` |
| [`ceviche_beam_splitter`](ceviche_beam_splitter/rough/design.png) | 0.4724 | `refine-s0-1225-021454-559a` |
| [`ceviche_mode_converter`](ceviche_mode_converter/rough/design.png) | 0.9378 | `refine-s0-1225-020027-7af0` |
| [`ceviche_power_splitter`](ceviche_power_splitter/rough/design.png) | 0.0947 | `refine-s0-1225-020641-1d9d` |

## Files

| File | Content |
|---|---|
| `<challenge>/params_binary.npz` | The design: one array of 0 and 1 |
| `<challenge>/power.csv` | Power in each port at each wavelength |
| `<challenge>/rounds.csv` | Score after each round of the refinement |
| `<challenge>/design.png` | Picture of the design and its response |
| `<challenge>/rough/` | The rough version |
| [`summary.json`](summary.json) | Scores, official sizes and hashes of all designs |

## How they were made

All designs come from our own runs, and no published design was a starting point. The steps are:

1. `python -m invrs_solutions.run`: a density optimisation on the 40 nm grid.
2. `python -m invrs_solutions.generator`: a generator that only makes legal designs, on the 10 nm grid.
3. `python -m invrs_solutions.refine`: a pixel-by-pixel search, which gave the rough versions.
4. `python -m invrs_solutions.refine --clean-size`: the same search with no roughness allowed, which gave the final designs.

The commands of the first three steps are in [`../verification`](../verification/README.md#how-the-rough-designs-were-made).
The last step took two runs on a GPU for each of the first four designs:

```
export INVRS_SOLVER=cudss
python -m invrs_solutions.refine <challenge> --clean-size <8 or 10> --seed 0 --init-from <start>/params_binary.npz \
  --first-order --max-simulations 600 --max-hours 0.4
python -m invrs_solutions.refine <challenge> --clean-size <8 or 10> --seed 0 --init-from <first result>/params_binary.npz \
  --max-simulations 40 --max-hours 0.55
```

`<8 or 10>` is the width in the first table. The start is the rough version, except for the bend: that began from an
earlier design, which is not included.

The wdm was refined for the worst score of three spectra, moved by -2, 0 and +2 nm. That took 2 hours on a GPU:

```
INVRS_SOLVER=cudss python -m invrs_solutions.refine ceviche_wdm --first-order --clean-size 10 --shift-nm 2 --seed 0 \
  --max-simulations 1500 --max-hours 4.7 --init-from <start>/params_binary.npz
```

We have not repeated these runs, and most of the intermediate designs that they start from are not included. Some runs
stopped on a time limit, so another machine can give a slightly different design. The notebooks
[ceviche_full](../../notebooks/ceviche_full.ipynb) and [ceviche_wdm](../../notebooks/ceviche_wdm.ipynb) run a whole search
from the start.
