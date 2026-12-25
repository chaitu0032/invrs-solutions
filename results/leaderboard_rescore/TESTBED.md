# Our designs, scored by the photonics-opt-testbed's own scripts

Two of our nine challenges come from problems of
[NanoComp/photonics-opt-testbed](https://github.com/NanoComp/photonics-opt-testbed) (commit `a065188`).
We ran the testbed's unedited scripts on our designs and on its own. The simulator is Meep (FDTD), which is
independent of the gym's. Reference designs were compared with their published values first.

| Problem | Reference reproduced? | Our design against the testbed's |
|---|---|---|
| Mode converter, rough version | yes, all five exactly | lowest loss of all 94 |
| Metalens | three of four | highest score, by 5% to 12% depending on the grid |

## Mode converter

This is the [rough version](../ceviche/README.md#rough-versions) of our design, not the submitted one, which
scores 0.93108 in the gym and was not run here.

| Design | Minimum feature | Transmission, `run.py` / Meep (dB) | Reflection, `run.py` / Meep (dB) | Published (dB) | invrs score |
|---|---|---|---|---|---|
| **Ours, rough version** | 80 nm | **-0.03 / -0.037** | -38.55 / -39.12 | | 0.93776 |
| `generator_circle_6…w65_s909` | 60 nm | -0.04 / -0.050 | **-41.95 / -44.23** | -0.04, -41.95 | 0.90951 |
| `generator_circle_8…w50_s956` | 80 nm | -0.06 / -0.070 | -28.26 / -28.22 | -0.06, -28.26 | |
| `meep_min_linewidth_50nm` | 50 nm | -0.07 / -0.081 | -33.33 / -34.44 | -0.07, -33.33 | |
| `schubert_circle` | 100 nm | -0.19 / -0.201 | -34.11 / -34.56 | -0.19, -34.11 | |
| `schubert_notched` | 90 nm | -0.26 / -0.262 | -30.67 / -30.88 | -0.26, -30.67 | |

Worst case over six wavelengths. The published values come from `run.py`, which uses ceviche;
`mode_converter_meep.py` is the independent check. The testbed lists 93 designs. None transmits more than -0.04 dB.
Three reflect less than ours, all with features of about 60 nm.

- **Differences from the gym:** none in geometry, materials, pixel size or wavelengths.
- **Adaptation:** our npz array saved as csv.

## Metalens

`metalens_check.py` gives the focal enhancement, as the mean of the three colours. Its default grid is 50 per µm.

| Design | Minimum feature | Grid 50 | Grid 100 | Grid 150 | Published, Meep | Gym, mean of colours |
|---|---|---|---|---|---|---|
| **Ours** | 100 nm | **19.89** | **23.12** | **23.64** | | 29.01 |
| `Rasmus70nm` | 70 nm | 18.86 | 21.01 | 21.06 | 23.2, see below | 21.36 |
| `Mo86nm` | 80 nm | 16.94 | 16.59 | 16.48 | | |
| `Rasmus123nm` | 90 nm | 14.74 | 15.17 | 15.13 | 14.7 | |
| `Mo180nm` | 140 nm | 13.44 | | | | |
| `Mo117nm` | 100 nm | 13.33 | | | | |
| `Mo242nm` | 180 nm | 12.24 | | | | |
| `Rasmus209nm` | 180 nm | 11.00 | | | 11.0 | |
| `Rasmus256nm` | 250 nm | 7.80 | | | 7.8 | |

The minimum features come from `minimum_lengthscales_run.py`. The published values 14.7, 11.0 and 7.8 were read by eye
from the testbed's `Result.png`. Those of its best lens are the means of its three tables: 23.2 with Meep and 20.8 with
finite elements. We reproduce the second but not the first. The tables label that lens 73.8 nm, so it may be another file.

**Our lens scores 19% less here than in the gym; the best published lens about the same (21.06 and 21.36).** Most of that is due to how
the script measures. It reads the third point of a 0.1 µm wide monitor, up to 50 nm beside the focus, and it blurs
the edges of pixels, which hurts our 20 nm pixels more than 10 nm ones. A diagnostic, **not** a testbed score:

| Mean of colours | Ours | `Rasmus70nm` |
|---|---|---|
| Unedited script, grid 100 | 23.12 | 21.01 |
| Each pixel divided into 5 nm ones, grid 100 | 24.82 | 21.01 |
| Read at the centre, grid 100 | 24.11 | 21.94 |
| Both, grid 100 | 25.90 | 21.94 |
| Both, grid 150 | 26.51 | 22.19 |

Our value still rises with the grid. The finite elements of [`results/metalens`](../metalens/README.md) give 27.7. So the
gym's 29.0 flatters our lens by about 5%, and the testbed's script understates it. We lead in every case.

- **Differences from the gym:** the gym scores the worst colour (28.41 for ours), not the mean; it solves with RCWA in a 16 µm
  periodic cell. Index, colours, lens size and focal distance agree.
- **Adaptations:** our 800 x 50 array was cut to the 10 µm lens and flipped, because the testbed puts the substrate first.
  The testbed's files were cut from their padding to the 10 x 1 µm that the script simulates; at most 0.4% of the material
  is lost. All were saved with blanks instead of commas, which the script needs. The script imports a module `ruler` that the
  testbed does not contain; `ruler.py` provides its one function with imageruler 0.3.0. It does not affect the score.

## Repeat

The scripts need Meep from conda-forge, and imageruler 0.3.0. `ruler.py` must be on the Python path.

```bash
T=tools/leaderboard_rescore/testbed
git clone https://github.com/NanoComp/photonics-opt-testbed.git testbed
git -C testbed checkout a06518872de6ec82bb4511190e544211539f55f1
python $T/convert.py --repo . --testbed testbed
export PYTHONPATH=$PWD/$T

cd testbed/waveguide_mode_converter
python run.py designs/ours_mode_converter.csv
python -c "import mode_converter_meep as m; m.mode_converter('ours_mode_converter.csv')"

cd ../RGB_metalens
python metalens_check.py lens/MoursInvrs.txt --resolution 100
```

All values are in [`testbed.json`](testbed.json). The code is in `tools/leaderboard_rescore/testbed/`.
