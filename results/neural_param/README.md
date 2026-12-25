# Neural against pixel parametrisation

Does a neural network that draws the design find better optima, or designs that are easier
to make, than optimising the pixels directly (Hoyer et al. 2019, [arXiv
1909.04240](https://arxiv.org/abs/1909.04240))? This folder compares three
parametrisations on invrs-gym challenges with the same pipeline, budget and seeds.

## Conclusions

**No neural design beats our records, and none beats the best legal leaderboard entry.
Pixels remain a good default. The CNN decoder is ahead on one of six challenges, the
diffractive splitter, and tends to draw simpler shapes. The coordinate MLP is not a
reliable choice in this form.**

| Challenge | Best pixel | Best MLP | Best CNN | Our best design | Leaderboard, best legal |
|---|---|---|---|---|---|
| Lightweight waveguide bend | 0.7507 | 0.8768 | 0.8746 | 0.9257 | none legal |
| Lightweight beam splitter | 0.2712 | 0.1028 | 0.2305 | 0.4607 | none legal |
| Lightweight mode converter | 0.6161 | 0.5349 | 0.4737 | 0.8724 | none legal |
| Waveguide bend, full size | 0.6135 | 0.0281 | 0.6268 | 0.9767 (rough version; 0.9385 submitted) | 0.6548 |
| Metagrating (no record claimed) | 0.9904 | 0.8926 | 0.9783 | 1.0024 | 0.9960 |
| Diffractive splitter | 0.4472 | 0.4866 | 0.5983 | 0.7333 | 0.6082 |

Our best designs come from other, dedicated searches, so they do not show what the
parametrisation alone is worth. The comparison with the pixel baseline here does.

- **Better optima: only on the diffractive splitter, and only with the CNN.** Its median
  is 0.570 against 0.249 for pixels (p = 0.005), and 7 of its 8 seeds beat the best pixel
  seed. With a Holm correction for all 12 comparisons this becomes p = 0.051, so it is
  strong evidence but not proof. Elsewhere the CNN's scores do not differ clearly from the
  pixels', except on the lightweight mode converter, where they are lower (p = 0.026,
  uncorrected).
- **The MLP is never clearly better.** On the metagrating 9 of 16 runs collapse to a
  uniform block, which diffracts nothing and has no useful gradient (p < 0.001, also after
  correction). Five do so during the grey stage, and four when only legal designs are
  allowed. We did not establish the cause, so this is a result about this network in this
  pipeline, not about coordinate networks in general. It is lower on the mode converter and the full-size bend as well (p = 0.047
  and 0.038, uncorrected).
- **More manufacturable: yes for the CNN, by itself.** Without the stage that enforces the
  size limit, 31 of its 80 thresholded designs are legal, against 5 of 80 for pixels. The
  MLP has 9, but 6 of those are uniform blocks. The advantage is large on both bends (14/16
  and 6/8) and small elsewhere. Legal does not mean good: on the full-size bend these
  thresholded CNN designs score worse than the pixels'.
- **That advantage is mostly used up once legality is enforced**, because all methods then
  give legal designs. What remains is fewer islands on the ceviche challenges, and possibly
  the splitter result: there the size limit costs the pixels much of their mean score
  (0.410 to 0.254) and the CNN almost nothing (0.515 to 0.513).
- **Convergence: no general speed-up.** The CNN needs fewer steps on the splitter (60
  against 100). On the lightweight beam splitter pixels are much more reliable: 12 of 16
  runs reach the typical pixel loss, against 4 with the CNN and 1 with the MLP. Elsewhere
  the speeds are similar, but more of the CNN's runs get stuck on the mode converter and
  the full-size bend.

## Results

Every score is the unmodified challenge's own `eval_metric` at its default settings, in
64-bit arithmetic. Higher is better. Each value summarises the final designs of all seeds,
and every one of these designs passes the challenge's minimum width and spacing check
(`imageruler`).

<!-- table:start -->
| Challenge | Method | Mean | Median | Best | SD | p vs pixel | Steps to pixel loss (runs) | Islands | Thresholded: mean score | Thresholded: legal | Thresholded: width/space (px) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ceviche_lightweight_waveguide_bend` (min. 3 px) | pixel | 0.5283 | 0.5789 | 0.7507 | 0.1973 | - | 24 (16) | 2.8 | 0.354 | 1/16 | 2.5/1.9 |
|  | mlp | 0.6474 | 0.5997 | 0.8768 | 0.1201 | 0.102 | 24 (16) | 3.8 | 0.386 | 1/16 | 1.7/2.9 |
|  | cnn | 0.6145 | 0.6725 | 0.8746 | 0.1770 | 0.210 | 18 (16) | 1.9 | 0.286 | 14/16 | 4.2/8.3 |
| `ceviche_lightweight_beam_splitter` (min. 3 px) | pixel | -1.2806 | -0.4273 | 0.2712 | 2.2299 | - | 89 (12) | 6.5 | 0.073 | 1/16 | 1.8/1.9 |
|  | mlp | -1.5647 | -0.7078 | 0.1028 | 1.6139 | 0.196 | - (1) | 2.6 | -2.733 | 2/16 | 2.6/2.3 |
|  | cnn | -1.0010 | -0.7102 | 0.2305 | 1.1087 | 0.669 | - (4) | 4.0 | -1.215 | 2/16 | 2.2/2.4 |
| `ceviche_lightweight_mode_converter` (min. 3 px) | pixel | 0.3277 | 0.3686 | 0.6161 | 0.2269 | - | 40 (16) | 2.8 | 0.352 | 0/16 | 1.4/1.2 |
|  | mlp | -0.0759 | 0.2502 | 0.5349 | 0.8238 | 0.047 | 44 (14) | 1.8 | -0.876 | 0/16 | 1.8/1.2 |
|  | cnn | -0.2905 | 0.1926 | 0.4737 | 1.1593 | 0.026 | 42 (12) | 1.9 | -0.579 | 4/16 | 2.1/4.7 |
| `ceviche_waveguide_bend` (min. 8 px) | pixel | -0.2409 | 0.3718 | 0.6135 | 1.3841 | - | 21 (8) | 4.8 | 0.559 | 1/8 | 6.2/4.0 |
|  | mlp | -1.2063 | -1.0152 | 0.0281 | 1.3203 | 0.038 | 28 (8) | 3.0 | 0.318 | 0/8 | 2.6/2.4 |
|  | cnn | 0.3012 | 0.4645 | 0.6268 | 0.5180 | 0.574 | 33 (6) | 1.9 | -1.090 | 6/8 | 9.5/11.5 |
| `metagrating` (min. 5 px) | pixel | 0.8246 | 0.8831 | 0.9904 | 0.1689 | - | 94 (9) | 1.7 | 0.820 | 2/16 | 3.6/4.7 |
|  | mlp | 0.2092 | 0.0000 | 0.8926 | 0.2958 | <0.001 | - (1) | 1.2 | 0.193 | 5/16 | 46.6/42.4 |
|  | cnn | 0.7625 | 0.8462 | 0.9783 | 0.2226 | 0.445 | 82 (10) | 1.9 | 0.807 | 3/16 | 3.2/5.2 |
| `diffractive_splitter` (min. 10 px) | pixel | 0.2537 | 0.2488 | 0.4472 | 0.1395 | - | 100 (6) | 1.6 | 0.410 | 0/8 | 4.0/3.2 |
|  | mlp | 0.3565 | 0.3668 | 0.4866 | 0.1548 | 0.130 | - (4) | 2.9 | 0.356 | 1/8 | 27.8/28.0 |
|  | cnn | 0.5128 | 0.5698 | 0.5983 | 0.1604 | 0.005 | 60 (7) | 1.5 | 0.515 | 2/8 | 7.8/11.0 |

Cross-checks, not official scores:

| Challenge | Setting | Method | Mean | Median | Best | SD | p vs pixel | Best official design | Largest power error: default | this setting |
|---|---|---|---|---|---|---|---|---|---|---|
| `metagrating` | cross check 600 terms | pixel | 0.8230 | 0.8816 | 0.9872 | 0.1672 | - | 0.9872 | 0.0091 | 0.0011 |
| `metagrating` | cross check 600 terms | mlp | 0.2095 | 0.0000 | 0.8939 | 0.2962 | <0.001 | 0.8939 | 0.0026 | 0.0029 |
| `metagrating` | cross check 600 terms | cnn | 0.7634 | 0.8479 | 0.9752 | 0.2215 | 0.539 | 0.9752 | 0.0052 | 0.0013 |
| `diffractive_splitter` | leaderboard 1000 terms | pixel | 0.2557 | 0.2522 | 0.4512 | 0.1411 | - | 0.4512 | 0.0009 | 0.0007 |
| `diffractive_splitter` | leaderboard 1000 terms | mlp | 0.3557 | 0.3670 | 0.4825 | 0.1541 | 0.130 | 0.4825 | 0.0010 | 0.0007 |
| `diffractive_splitter` | leaderboard 1000 terms | cnn | 0.5071 | 0.5670 | 0.5844 | 0.1580 | 0.005 | 0.5844 | 0.0008 | 0.0007 |
<!-- table:end -->

- **p vs pixel**: exact two-sided Wilcoxon rank-sum test, not corrected for the number of
  comparisons.
- **Steps to pixel loss (runs)**: median number of steps until the grey stage first comes
  within 10 % of the lowest loss that the pixel baseline typically reaches, and how many
  runs get there at all. `-` means that no more than half do.
- **Islands**: mean number of solid regions that touch no waveguide, or of all solid
  regions for gratings.
- **Thresholded**: the last grey design cut at one half, before the stage that enforces the
  size limit. This shows what each parametrisation prefers by itself: its mean score, how
  many designs are legal, and the mean minimum width and spacing. A uniform block counts as
  legal; that is why the MLP's mean sizes for the gratings are so large.

![Scores](scores.png)
![Convergence](convergence.png)
![Best design of each method](designs.png)

## Method

| | Pixel | Coordinate MLP | CNN decoder |
|---|---|---|---|
| Trainable | one value per pixel | weights of the network | latent vector, weights and offsets |
| Architecture | - | up to 128 Fourier features, 3 hidden layers of 128, GELU | 128 latents, dense layer, 5 convolutions (128, 64, 32, 16, 1), as in Hoyer et al. |

The network's scales follow the minimum feature size: it sets the highest frequency of the
MLP and the coarsest cell of the CNN. For periodic designs both networks are exactly
periodic.

Everything after the latent image is shared: tanh, symmetry, fixed pixels, then the
Gaussian filter and tanh projection of invrs-opt. All methods start from fields with equal
mean and contrast. Each run has 200 steps of Adam on the log of the loss:

1. **120 grey steps**, with the projection strength rising from 4 to 64.
2. **80 legal steps.** Only binary designs that meet the size limit are simulated. They are
   built from brush touches (Schubert et al. 2022, [arXiv
   2201.12965](https://arxiv.org/abs/2201.12965)), and the gradient passes straight through.
   The result is the best of these designs by eval metric.

The learning rate is the only setting tuned for each method: at least six rates each, with
tuning seeds that the comparison does not use, chosen by the mean log-loss of the legal
designs. `summary.json` holds the tuning losses and all individual scores, and
`best_designs.npz` the best design of each method.

The diffractive splitter differs in three ways, for all methods alike. It is trained on a
smooth substitute of its eval metric, because its own loss is flat near the target. The
first 60 steps use 500 Fourier terms instead of 800. The grating's thickness is trained as
well.

## Limitations

- **Tuning is thin on the two large problems**: two seeds for each rate, against four on
  the others. On the full-size bend the MLP's tuning losses vary widely and the chosen rate
  may be a poor one, so its result there is weak evidence. For the CNN five of six rates
  reach the same lowest loss, so its rate, the highest tried, is nearly arbitrary.
- **The study was changed after first results.** The first pass had fewer rates and eight
  seeds. Some best rates lay at the end of the range, so every method got six rates, and the
  cheap problems 16 seeds. The CNN on the metagrating and the MLP on the splitter then got
  further rates for the same reason (nine and eight in total); none of those was better. The convergence target was
  also redefined, because the failing MLP runs made the first one meaningless.
- **Only the learning rate was tuned.** Other network sizes, frequencies or initial
  contrasts might help the MLP in particular.
- **200 steps is a short budget**, and equal steps are not equal time. The CNN's runs
  take as long as the pixels' on the splitter, about a quarter longer on the full-size bend,
  and three to four times as long on the lightweight problems.
- The full-size beam splitter was left out because of its cost.
- The metagrating's default 300 Fourier terms can overstate scores. At 600 terms, and for
  the splitter at the leaderboard's 1000, the ranking of the methods is the same.
- On the splitter, the steps to the pixel loss include the first 60 steps with fewer Fourier
  terms. The loss moves by at most 0.05 at the switch, and the CNN is still ahead (64
  against 100) if only the later steps count.

## Compute

Everything ran on rented Vast.ai machines: the gratings on GPUs, and the ceviche problems on
CPUs, because SciPy's sparse solver cannot use a GPU. The cost was about $1.60: $0.99 for
the GPUs, and an estimated $0.61 for our share of the cores of machines that other jobs used
too. Charging those machines to this study in full while its jobs ran would give $3.70.

## Reproduce

```sh
# Python 3.12; we used these versions.
pip install "jax[cuda12]==0.12.2" invrs_gym==1.6.2 invrs_opt==0.12.1 imageruler==0.3.0 \
  opencv-python-headless
export PYTHONPATH=src
M=invrs_solutions.neural_param
python -m $M.sweep tune metagrating --steps 200 --tuning-seeds 4 --out runs
python -m $M.sweep compare metagrating --steps 200 --seeds 16 --out runs
python -m $M.official runs metagrating --out scores
python -m $M.report --runs runs --scores scores --out results/neural_param
```
