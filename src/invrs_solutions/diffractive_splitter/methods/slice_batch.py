"""Batched, differentiable multi-slice (split-step) scalar model of the splitter.

The grating layer is divided into phase screens separated by free propagation in a
uniform medium; a single screen is the thin-element approximation. A few global
parameters may be fitted to full-wave results, so that the cheap model mimics near-field
effects. Reflections and polarization are otherwise ignored.

Densities are filtered and projected latent variables, as in `invrs_opt`.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp
import optax
from invrs_gym.challenges.diffract import splitter_challenge

from invrs_solutions.diffractive_splitter import core, thin_element

GRID_SHAPE = (180, 180)
NUM_PIXELS = GRID_SHAPE[0] * GRID_SHAPE[1]
PERIOD_UM = splitter_challenge.DIFFRACTIVE_SPLITTER_SPEC.period_x
VACUUM_WAVENUMBER = 2 * onp.pi / thin_element.WAVELENGTH_UM
THICKNESS_BOUNDS_UM = (0.5, 1.5)
# Optimised thicknesses are in this unit, so that they and the latents share a step size.
THICKNESS_UNIT_UM = 0.05
# Projection sharpness of exported densities. These are smooth enough for gradient-based
# refinement; thresholding gives the same binary design for any sharpness.
EXPORT_BETA = 8.0

ORDERS_X, ORDERS_Y = (onp.arange(n) - n // 2 for n in splitter_challenge.SPLITTING)
FREQUENCY_X = onp.fft.fftfreq(GRID_SHAPE[0])[:, None]
FREQUENCY_Y = onp.fft.fftfreq(GRID_SHAPE[1])[None, :]


class Settings(NamedTuple):
    """Discrete model settings, static under jit.

    Attributes:
        num_slices: Number of phase screens.
        quadratic: If `True`, screens use the contrast in permittivity, not in index.
    """

    num_slices: int = 4
    quadratic: bool = False


class ModelParams(NamedTuple):
    """Global model parameters, which can be fitted to full-wave results.

    Attributes:
        reference_index: Refractive index of the medium between the screens.
        phase_scale: Factor applied to the phase of the screens.
        bias_x_px: Outward shift of the solid edges whose normal is along x.
        bias_y_px: Outward shift of the solid edges whose normal is along y. It differs
            from `bias_x_px`, since the scored light is linearly polarized.
        blur_px2: Variance of a Gaussian blur of the density.
        log_factors: `(4, 4)` log factors of the efficiency, by `(|order_x|, |order_y|)`.
    """

    reference_index: jnp.ndarray
    phase_scale: jnp.ndarray
    bias_x_px: jnp.ndarray
    bias_y_px: jnp.ndarray
    blur_px2: jnp.ndarray
    log_factors: jnp.ndarray


# Expected magnitude of the corrections, used as unit and as prior when fitting.
CORRECTION_SCALES = ModelParams(0.1, 0.05, 1.0, 1.0, 4.0, 0.15)
CORRECTION_RIDGE = 1e-3


class Batch(NamedTuple):
    """A batch of designs, with a leading batch axis for each array.

    Attributes:
        latents: Latent variables with values in `[-1, 1]`; positive is solid.
        thickness_um: Thickness of the grating layer.
        fwhm_px: Full width at half maximum of the filter applied to the latents.
        uniformity_weight: Between `0`, i.e. efficiency only, and `1`, the eval metric.
    """

    latents: jnp.ndarray
    thickness_um: jnp.ndarray
    fwhm_px: jnp.ndarray
    uniformity_weight: jnp.ndarray


class Schedule(NamedTuple):
    """Projection sharpness, loss exponent and learning rate for each step."""

    betas: jnp.ndarray
    exponents: jnp.ndarray
    rates: jnp.ndarray


def default_params(reference_index: float = 1.23) -> ModelParams:
    """Return the parameters of the model without any correction."""
    zero, one = jnp.zeros(()), jnp.ones(())
    return ModelParams(one * reference_index, one, zero, zero, zero, jnp.zeros((4, 4)))


def make_schedule(
    steps: int, first_beta: float, first_exponent: float, rate: float
) -> Schedule:
    """Return a schedule with geometric ramps, which are held in the last fifth."""
    ramp = jnp.clip(jnp.linspace(0.0, 1.25, steps), 0.0, 1.0)
    decay = jnp.clip(jnp.linspace(4.0, 0.2, steps), 0.0, 1.0)
    return Schedule(
        betas=first_beta * (32.0 / first_beta) ** ramp,
        exponents=first_exponent * (32.0 / first_exponent) ** ramp,
        rates=rate * decay,
    )


def gaussian_filter(array: jnp.ndarray, variance_px2: jnp.ndarray) -> jnp.ndarray:
    """Return `array` convolved with a Gaussian, with periodic boundaries."""
    frequency_y = FREQUENCY_Y[:, : GRID_SHAPE[1] // 2 + 1]
    squared = jnp.asarray(FREQUENCY_X**2 + frequency_y**2)
    transfer = jnp.exp(-2 * jnp.pi**2 * variance_px2 * squared)
    return jnp.fft.irfft2(transfer * jnp.fft.rfft2(array), s=GRID_SHAPE)


def filter_latents(latents: jnp.ndarray, fwhm_px: jnp.ndarray) -> jnp.ndarray:
    """Return `latents` filtered with the given full width at half maximum."""
    return gaussian_filter(latents, fwhm_px**2 / (8 * jnp.log(2.0)))


def project(filtered: jnp.ndarray, beta: jnp.ndarray | float) -> jnp.ndarray:
    """Return the density in `[0, 1]` for the filtered latents."""
    return 0.5 + jnp.tanh(beta * filtered) / (2 * jnp.tanh(beta))


def _effective_density(density: jnp.ndarray, params: ModelParams) -> jnp.ndarray:
    """Return the density with the blur and the edge shifts of the correction."""
    density = gaussian_filter(density, jnp.maximum(params.blur_px2, 0.0))
    slope_x = (jnp.roll(density, -1, axis=0) - jnp.roll(density, 1, axis=0)) / 2
    slope_y = (jnp.roll(density, -1, axis=1) - jnp.roll(density, 1, axis=1)) / 2
    slope = jnp.sqrt(slope_x**2 + slope_y**2 + 1e-6)
    shift = params.bias_x_px * slope_x**2 + params.bias_y_px * slope_y**2
    return density + shift / slope


def _propagator(reference_index: jnp.ndarray, distance: jnp.ndarray) -> jnp.ndarray:
    """Return the transfer function of free propagation, without the common phase."""
    wavenumber = VACUUM_WAVENUMBER * reference_index
    scale = (2 * onp.pi * GRID_SHAPE[0] / PERIOD_UM) ** 2
    transverse = jnp.asarray(scale * (FREQUENCY_X**2 + FREQUENCY_Y**2))
    squared = wavenumber**2 - transverse
    # The floor keeps the gradient by the reference index finite near the cutoff.
    root = jnp.sqrt(jnp.maximum(jnp.abs(squared), 1e-2))
    is_propagating = squared > 0
    phase = jnp.where(is_propagating, -transverse / (root + wavenumber), -wavenumber)
    decay = jnp.where(is_propagating, 0.0, root)
    return jnp.exp(distance * (1j * phase - decay))


def order_efficiencies(
    settings: Settings,
    params: ModelParams,
    density: jnp.ndarray,
    thickness_um: jnp.ndarray,
) -> jnp.ndarray:
    """Return the `(7, 7)` efficiencies of the target orders for a single design."""
    # The gym interpolates the refractive index, rather than the permittivity.
    contrast = thin_element.REFRACTIVE_INDEX - 1
    index = 1 + contrast * _effective_density(density, params)
    reference = params.reference_index
    if settings.quadratic:
        relative = (index**2 - reference**2) / (2 * reference)
    else:
        relative = index - reference
    distance = thickness_um / settings.num_slices
    phase = VACUUM_WAVENUMBER * params.phase_scale * distance * relative
    screen = jnp.exp(1j * phase)
    propagator = _propagator(reference, distance)
    spectrum = jnp.fft.fft2(screen)
    for _ in range(settings.num_slices - 1):
        spectrum = jnp.fft.fft2(screen * jnp.fft.ifft2(propagator * spectrum))
    orders = onp.ix_(ORDERS_X % GRID_SHAPE[0], ORDERS_Y % GRID_SHAPE[1])
    amplitudes = spectrum[orders] / NUM_PIXELS
    factors = jnp.exp(params.log_factors)[onp.ix_(abs(ORDERS_X), abs(ORDERS_Y))]
    power = jnp.real(amplitudes) ** 2 + jnp.imag(amplitudes) ** 2
    return thin_element.FRESNEL_TRANSMISSION * factors * power


@functools.partial(jax.jit, static_argnums=0)
def predict(
    settings: Settings,
    params: ModelParams,
    densities: jnp.ndarray,
    thickness_um: jnp.ndarray,
) -> jnp.ndarray:
    """Return the `(batch, 7, 7)` efficiencies of the target orders."""
    fn = functools.partial(order_efficiencies, settings, params)
    return jax.vmap(fn)(densities, thickness_um)


@jax.jit
def export_densities(batch: Batch) -> jnp.ndarray:
    """Return the smooth densities; designs are binarized with a threshold of 0.5."""
    return project(jax.vmap(filter_latents)(batch.latents, batch.fwhm_px), EXPORT_BETA)


def weighted_loss(
    efficiency: jnp.ndarray, weight: jnp.ndarray, exponent: jnp.ndarray
) -> jnp.ndarray:
    """Return the log loss, with the uniformity term multiplied by `weight`."""
    log_total = jnp.log(jnp.sum(efficiency))
    loss = core.log_uniformity_loss(efficiency, exponent)
    return weight * loss - (1 - weight) * log_total


@functools.partial(jax.jit, static_argnums=0)
def loss_and_grad(
    settings: Settings,
    params: ModelParams,
    batch: Batch,
    beta: jnp.ndarray,
    exponent: jnp.ndarray,
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
    """Return the loss of each design, and gradients by the latents and thickness."""

    def loss_fn(
        variables: tuple[jnp.ndarray, jnp.ndarray], fwhm: jnp.ndarray, w: jnp.ndarray
    ) -> jnp.ndarray:
        latents, thickness_um = variables
        density = project(filter_latents(latents, fwhm), beta)
        efficiency = order_efficiencies(settings, params, density, thickness_um)
        return weighted_loss(efficiency, w, exponent)

    variables = (batch.latents, batch.thickness_um)
    grad_fn = jax.vmap(jax.value_and_grad(loss_fn))
    return grad_fn(variables, batch.fwhm_px, batch.uniformity_weight)


@functools.partial(jax.jit, static_argnums=0)
def optimise(
    settings: Settings, params: ModelParams, batch: Batch, schedule: Schedule
) -> tuple[Batch, jnp.ndarray]:
    """Return the batch optimised with Adam, and the `(steps, batch)` losses."""
    adam = optax.scale_by_adam()

    def step(
        carry: tuple[Batch, optax.OptState], inputs: Schedule
    ) -> tuple[tuple[Batch, optax.OptState], jnp.ndarray]:
        batch, state = carry
        loss, (by_latents, by_thickness) = loss_and_grad(
            settings, params, batch, inputs.betas, inputs.exponents
        )
        grads = (by_latents, by_thickness * THICKNESS_UNIT_UM)
        (latents, thickness), state = adam.update(grads, state)
        latents = batch.latents - inputs.rates * latents
        thickness = batch.thickness_um - inputs.rates * THICKNESS_UNIT_UM * thickness
        batch = batch._replace(
            latents=jnp.clip(latents, -1.0, 1.0),
            thickness_um=jnp.clip(thickness, *THICKNESS_BOUNDS_UM),
        )
        return (batch, state), loss

    state = adam.init((batch.latents, batch.thickness_um))
    (batch, _), losses = jax.lax.scan(step, (batch, state), schedule)
    return batch, losses


@functools.partial(jax.jit, static_argnums=(0, 1))
def fit_params(
    settings: Settings,
    steps: int,
    start: ModelParams,
    densities: jnp.ndarray,
    thickness_um: jnp.ndarray,
    targets: jnp.ndarray,
    weights: jnp.ndarray,
) -> tuple[ModelParams, jnp.ndarray]:
    """Fit the model to the full-wave efficiencies `targets`.

    Arrays have a leading axis for the designs; a weight of zero excludes a design.
    Returns the fitted parameters, kept near the `start`, and the loss at each step.
    """
    weights = weights / jnp.sum(weights)
    mean = jnp.sum(weights * jnp.mean(targets, axis=(1, 2)))
    adam = optax.adam(0.03)

    def to_params(offsets: ModelParams) -> ModelParams:
        return jax.tree_util.tree_map(
            lambda x, scale, offset: x + scale * offset,
            start,
            CORRECTION_SCALES,
            offsets,
        )

    def loss_fn(offsets: ModelParams) -> jnp.ndarray:
        result = predict(settings, to_params(offsets), densities, thickness_um)
        misfit = jnp.mean(((result - targets) / mean) ** 2, axis=(1, 2))
        ridge = sum(jnp.sum(x**2) for x in offsets)
        return jnp.sum(weights * misfit) + CORRECTION_RIDGE * ridge

    def step(
        carry: tuple[ModelParams, optax.OptState], _: None
    ) -> tuple[tuple[ModelParams, optax.OptState], jnp.ndarray]:
        offsets, state = carry
        loss, grads = jax.value_and_grad(loss_fn)(offsets)
        updates, state = adam.update(grads, state)
        return (optax.apply_updates(offsets, updates), state), loss

    offsets = jax.tree_util.tree_map(jnp.zeros_like, start)
    (offsets, _), losses = jax.lax.scan(
        step, (offsets, adam.init(offsets)), None, length=steps
    )
    return to_params(offsets), losses


def _smooth_noise(key: jax.Array, fwhm_px: jnp.ndarray) -> jnp.ndarray:
    """Return periodic Gaussian noise with unit variance and the given smoothness."""
    noise = filter_latents(jax.random.normal(key, GRID_SHAPE), fwhm_px)
    return (noise - jnp.mean(noise)) / jnp.std(noise)


def random_batch(
    key: jax.Array, size: int, thickness_range_um: tuple[float, float]
) -> Batch:
    """Return random designs with various contrasts, feature sizes and thicknesses."""
    keys = jax.random.split(key, 6)
    fwhm = jax.random.uniform(keys[0], (size,), minval=10.0, maxval=40.0)
    noise = jax.vmap(_smooth_noise)(jax.random.split(keys[1], size), fwhm)
    amplitude = 0.03 * (0.5 / 0.03) ** jax.random.uniform(keys[2], (size, 1, 1))
    # Stratified, so that each batch covers the whole range of thicknesses.
    position = (jnp.arange(size) + jax.random.uniform(keys[3], (size,))) / size
    low, high = thickness_range_um
    # Half of the designs target the eval metric, and the others favor efficiency.
    weight = jax.random.uniform(keys[4], (size,), minval=0.25, maxval=1.0)
    return Batch(
        latents=jnp.clip(amplitude * noise, -1.0, 1.0),
        thickness_um=low + (high - low) * position,
        fwhm_px=jax.random.uniform(keys[5], (size,), minval=10.0, maxval=12.0),
        uniformity_weight=jnp.where(jnp.arange(size) % 2 == 0, 1.0, weight),
    )


def _random_symmetry(key: jax.Array, latents: jnp.ndarray) -> jnp.ndarray:
    """Return `latents` with a random periodic shift, reflection and transposition."""
    key_shift, key_bits = jax.random.split(key)
    shift = jax.random.randint(key_shift, (2,), 0, GRID_SHAPE[0])
    flip_x, flip_y, transpose = jax.random.bernoulli(key_bits, 0.5, (3,))
    latents = jnp.where(flip_x, latents[::-1, :], latents)
    latents = jnp.where(flip_y, latents[:, ::-1], latents)
    latents = jnp.where(transpose, latents.T, latents)
    return jnp.roll(latents, shift, axis=(0, 1))


@jax.jit
def recombine(key: jax.Array, parents: Batch, partners: Batch) -> Batch:
    """Return mutated parents, with regions of half of them taken from the partners."""

    def child(key: jax.Array, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        keys = jax.random.split(key, 5)
        is_crossover = jax.random.bernoulli(keys[0])
        mask = jax.nn.sigmoid(4 * _smooth_noise(keys[1], jnp.asarray(60.0)))
        mask = jnp.where(is_crossover, mask, 0.0)
        amplitude = 0.03 * 10 ** jax.random.uniform(keys[2])
        noise = amplitude * _smooth_noise(keys[3], jnp.asarray(12.0))
        mixed = (1 - mask) * a + mask * _random_symmetry(keys[4], b)
        return jnp.clip(mixed + noise, -1.0, 1.0)

    key_latents, key_thickness = jax.random.split(key)
    size = parents.thickness_um.shape[0]
    keys = jax.random.split(key_latents, size)
    jitter = 0.02 * jax.random.normal(key_thickness, (size,))
    return parents._replace(
        latents=jax.vmap(child)(keys, parents.latents, partners.latents),
        thickness_um=jnp.clip(parents.thickness_um + jitter, *THICKNESS_BOUNDS_UM),
    )


@jax.jit
def signed_spectra(densities: jnp.ndarray) -> jnp.ndarray:
    """Return the Fourier transforms of the binary patterns, as used by `agreement`."""
    return jnp.fft.fft2(jnp.where(densities > 0.5, 1.0, -1.0))


@jax.jit
def agreement(density: jnp.ndarray, spectra: jnp.ndarray) -> jnp.ndarray:
    """Return the fraction of equal pixels between a pattern and each of a batch.

    This is the maximum over periodic shifts and reflections, which do not change the
    eval metric. Transposition does, since it is equivalent to a change of polarization.
    """
    variants = [density, density[::-1], density[:, ::-1], density[::-1, ::-1]]

    def best(spectrum: jnp.ndarray) -> jnp.ndarray:
        correlation = jnp.fft.ifft2(jnp.conj(spectrum) * spectra)
        return jnp.amax(jnp.real(correlation), axis=(1, 2)) / NUM_PIXELS

    best_correlation = jax.lax.map(best, signed_spectra(jnp.stack(variants)))
    return (1 + jnp.amax(best_correlation, axis=0)) / 2
