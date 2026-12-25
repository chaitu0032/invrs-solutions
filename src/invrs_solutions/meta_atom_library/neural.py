"""Neural-reparameterization optimization of the library, intended for a GPU.

The weights of a small generator are optimized instead of the latent density. Two modes:

- `reparam`: every seed has its own generator and a fixed noise vector.
- `glonet`: each batch of seeds shares one generator, trained on fresh noise at every
  step with a soft minimum of the losses, after Jiang & Fan (2019). A seed then denotes
  the noise vector from which its final design is generated.

Outputs match `sweep.py`, whose `seed_XXX.json` and `sweep.json` also allow resuming.
`best.json` copies the best design, preferring those that meet the length scale.
"""

import argparse
import dataclasses
import json
import math
import pathlib
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import optax
from invrs_gym.challenges.library import challenge as library

from invrs_solutions.meta_atom_library import (
    continuation,
    evaluate,
    generator,
    lock,
    problem,
    sweep,
)

MODES = ("reparam", "glonet")
FINAL_LEARNING_RATE_FRACTION = 0.1
MAX_GRADIENT_NORM = 1.0
Record = dict[str, Any]
# Losses and metrics of each step, with one value per seed.
Curves = tuple[tuple[list[float], list[float]], ...]


@dataclasses.dataclass(frozen=True)
class NeuralConfig(sweep.SweepConfig):
    """Settings of a run; those not listed here are the same as for a sweep."""

    batch_size: int = 16
    steps: int = 300
    learning_rate: float = 0.01
    wavelength_chunk: int = 2
    mode: str = "reparam"
    # Loss difference that matters in the soft minimum over a `glonet` batch. Suited to
    # the `relative` loss, which is of order 1; the `gym` loss is far larger.
    temperature: float = 0.1

    def __post_init__(self) -> None:
        """Validate settings."""
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode {self.mode!r}, expected one of {MODES}.")
        positive = ("num_seeds", "batch_size", "steps", "learning_rate", "temperature")
        invalid = [name for name in positive if getattr(self, name) <= 0]
        if invalid:
            raise ValueError(f"Settings must be positive: {invalid}.")


@dataclasses.dataclass(frozen=True)
class Functions:
    """The challenge, and compiled functions batched over generators and noise."""

    challenge: Any
    init_state: Callable[..., Any]
    step: Callable[..., tuple[Any, Any, jax.Array, jax.Array]]
    score: Callable[..., tuple[jax.Array, problem.Params]]


def soft_minimum(losses: jax.Array, temperature: float) -> jax.Array:
    """Return a smooth minimum, whose gradient is a softmax-weighted average."""
    log_mean = jax.nn.logsumexp(-losses / temperature) - math.log(losses.size)
    return -temperature * log_mean


def build_optimizer(config: NeuralConfig) -> optax.GradientTransformation:
    """Return Adam with a decaying learning rate that skips non-finite gradients."""
    schedule = optax.cosine_decay_schedule(
        config.learning_rate, config.steps, alpha=FINAL_LEARNING_RATE_FRACTION
    )
    clipped_adam = optax.chain(
        optax.clip_by_global_norm(MAX_GRADIENT_NORM), optax.adam(schedule)
    )
    return optax.apply_if_finite(clipped_adam, max_consecutive_errors=config.steps)


def flatten_batch(tree: Any) -> Any:
    """Merge the leading generator and noise axes of every array."""
    return jax.tree_util.tree_map(lambda x: x.reshape((-1, *x.shape[2:])), tree)


def build_functions(config: NeuralConfig) -> Functions:
    """Return functions of stacked weights and (generator, sample, noise) noise."""
    challenge = problem.build_challenge(
        config.num_terms,
        config.wavelengths,
        minimum_width=config.minimum_width,
        minimum_spacing=config.minimum_spacing,
    )
    loss_fn = problem.build_loss(config.loss, challenge)
    template = generator.template_params(challenge)
    optimizer = build_optimizer(config)

    def design(weights: Any, noise: jax.Array, beta: jax.Array) -> problem.Params:
        return continuation.project(generator.generate(weights, noise, template), beta)

    def simulate(params: problem.Params) -> tuple[jax.Array, jax.Array]:
        response = problem.simulate(challenge, params, config.wavelength_chunk)
        return loss_fn(response), challenge.eval_metric(response)

    def objective(weights: Any, noise: jax.Array, beta: jax.Array) -> tuple[Any, ...]:
        designs = jax.vmap(design, in_axes=(None, 0, None))(weights, noise, beta)
        losses, metrics = jax.vmap(simulate)(designs)
        return soft_minimum(losses, config.temperature), (losses, metrics)

    def step(weights: Any, state: Any, noise: jax.Array, beta: jax.Array) -> Any:
        grad, aux = jax.grad(objective, has_aux=True)(weights, noise, beta)
        updates, state = optimizer.update(grad, state, weights)
        return optax.apply_updates(weights, updates), state, *aux

    def score(weights: Any, noise: jax.Array, beta: jax.Array) -> tuple[Any, Any]:
        params = evaluate.binarize(design(weights, noise, beta))
        return simulate(params)[1], params

    score_samples = jax.vmap(score, in_axes=(None, 0, None))
    score_all = jax.vmap(score_samples, in_axes=(0, 0, None))
    return Functions(
        challenge=challenge,
        init_state=jax.vmap(optimizer.init),
        step=jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None))),
        score=jax.jit(lambda *args: flatten_batch(score_all(*args))),
    )


def initialize(
    config: NeuralConfig, challenge: Any, seeds: Sequence[int]
) -> tuple[Any, jax.Array]:
    """Return stacked generator weights, and the noise vector of every seed."""
    leaders = seeds if config.mode == "reparam" else seeds[:1]
    weights = sweep.stack(
        [generator.weights_for_seed(challenge, s, config.beta_start) for s in leaders]
    )
    noise = jnp.stack([generator.noise_for_seed(seed) for seed in seeds])
    return weights, noise.reshape(len(leaders), -1, generator.NOISE_DIM)


def noise_at(
    config: NeuralConfig, seed_noise: jax.Array, first_seed: int, step: int
) -> jax.Array:
    """Return fresh noise in `glonet` mode, but seed noise at the last step."""
    if config.mode == "reparam" or step == config.steps - 1:
        return seed_noise
    key = jax.random.fold_in(jax.random.PRNGKey(first_seed), step)
    return jax.random.normal(key, seed_noise.shape)


def optimize(
    config: NeuralConfig, functions: Functions, seeds: Sequence[int]
) -> tuple[Any, jax.Array, Curves, float]:
    """Return trained weights, seed noise, curves, and the median step duration."""
    weights, seed_noise = initialize(config, functions.challenge, seeds)
    state = functions.init_state(weights)
    curves: Curves = ()
    times = (time.monotonic(),)
    for i in range(config.steps):
        beta = jnp.asarray(sweep.beta_at(config, i))
        noise = noise_at(config, seed_noise, seeds[0], i)
        weights, state, losses, metrics = functions.step(weights, state, noise, beta)
        curves = (*curves, (losses.ravel().tolist(), metrics.ravel().tolist()))
        times = (*times, time.monotonic())
        if i % 20 == 0 or i == config.steps - 1:
            message = (
                f"{config.mode} seeds {seeds[0]}-{seeds[-1]} step {i} "
                f"beta {float(beta):.1f} metric {[round(m, 3) for m in curves[-1][1]]} "
                f"skipped {state.total_notfinite.sum()} {times[-1] - times[0]:.0f}s"
            )
            print(message, flush=True)
    durations = [b - a for a, b in zip(times, times[1:], strict=False)]
    return weights, seed_noise, curves, statistics.median(durations)


def run_batch(
    config: NeuralConfig, functions: Functions, seeds: Sequence[int]
) -> tuple[list[Record], list[problem.Params]]:
    """Optimize `seeds` together, returning a record and a binary design for each.

    In `glonet` mode, `loss_history` follows a position in the batch, not a design.
    """
    start = time.monotonic()
    weights, noise, curves, step_seconds = optimize(config, functions, seeds)
    scores, stacked = functions.score(weights, noise, jnp.asarray(config.beta_end))
    designs = [sweep.unstack(stacked, j) for j in range(len(seeds))]
    scales = [evaluate.length_scale(design) for design in designs]
    shared = {
        "mode": config.mode,
        "batch_seeds": list(seeds),
        "batch_seconds": round(time.monotonic() - start, 1),
        "median_step_seconds": round(step_seconds, 3),
        "peak_memory_gb": problem.peak_memory_gb(),
    }
    records = [
        {
            "seed": seed,
            "binarized_metric": float(scores[j]),
            "final_metric": curves[-1][1][j],
            "minimum_width_px": width,
            "minimum_spacing_px": spacing,
            "meets_length_scale": width >= library.MINIMUM_WIDTH
            and spacing >= library.MINIMUM_SPACING,
            "loss_history": [losses[j] for losses, _ in curves],
            **shared,
        }
        for j, (seed, (width, spacing)) in enumerate(zip(seeds, scales, strict=True))
    ]
    return records, designs


def rank(record: Record) -> float:
    """Return the binarized metric, or a value below all others if not finite."""
    metric = record["binarized_metric"]
    return metric if math.isfinite(metric) else -1.0


def save_records(
    config: NeuralConfig, records: Sequence[Record], output_dir: pathlib.Path
) -> None:
    """Save a copy of the best design, then the records that mark seeds as finished."""
    best = max(records, key=lambda r: (r["meets_length_scale"], rank(r)))
    design = (output_dir / f"seed_{best['seed']:03d}.json").read_text()
    (output_dir / "best.json").write_text(design)
    contents = {"config": dataclasses.asdict(config), "runs": list(records)}
    (output_dir / "sweep.json").write_text(json.dumps(contents, indent=1) + "\n")


def run(config: NeuralConfig, output_dir: pathlib.Path) -> list[Record]:
    """Run unfinished seeds, saving each batch, and return ranked records."""
    records = sweep.load_finished(config, output_dir)
    finished = {record["seed"] for record in records}
    seeds = range(config.first_seed, config.first_seed + config.num_seeds)
    pending = [seed for seed in seeds if seed not in finished]
    if not pending:
        return records
    functions = build_functions(config)
    for start in range(0, len(pending), config.batch_size):
        batch_seeds = pending[start : start + config.batch_size]
        batch, designs = run_batch(config, functions, batch_seeds)
        for seed, design in zip(batch_seeds, designs, strict=True):
            problem.save_params(design, output_dir / f"seed_{seed:03d}.json")
        records = sorted([*records, *batch], key=rank, reverse=True)
        save_records(config, records, output_dir)
    return records


def parse_config() -> tuple[NeuralConfig, pathlib.Path]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    options: dict[str, dict[str, Any]] = {
        "mode": {"choices": MODES},
        "loss": {"choices": problem.LOSS_NAMES},
        "wavelengths": {"type": float, "nargs": "+"},
    }
    defaults = dataclasses.asdict(NeuralConfig())
    for name, default in defaults.items():
        settings = {"type": type(default), "default": default, **options.get(name, {})}
        parser.add_argument("--" + name.replace("_", "-"), **settings)
    args = parser.parse_args()
    values = {name: getattr(args, name) for name in defaults}
    try:
        config = NeuralConfig(**{**values, "wavelengths": tuple(args.wavelengths)})
    except ValueError as error:
        parser.error(str(error))
    return config, args.output_dir


def main() -> None:
    """Run an optimization from the command line."""
    config, output_dir = parse_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    with lock.simulation_lock():
        records = run(config, output_dir)
    for record in records:
        names = ("seed", "binarized_metric", "minimum_width_px", "minimum_spacing_px")
        print(*(record[name] for name in names))


if __name__ == "__main__":
    main()
