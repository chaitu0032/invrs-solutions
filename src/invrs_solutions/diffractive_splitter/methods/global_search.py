"""Global search for initial designs, with a scalar model corrected by full-wave results.

Random designs are optimised in batches with the multi-slice model of `slice_batch`. In
each round, a few designs are evaluated with the full-wave model, to which the settings
and a few global parameters of the slice model are then fitted. The next round uses the
corrected model for new random designs, and for recombinations of the best designs.
Finally, the most promising designs are ranked by the full-wave model.
"""

import argparse
import dataclasses
import functools
import json
import pathlib
import time
import zlib
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as onp

from invrs_solutions.diffractive_splitter import core
from invrs_solutions.diffractive_splitter.methods import slice_batch as sb

REFERENCE_INDICES = (1.0, 1.1, 1.23, 1.35, 1.46)
MIN_LENGTH_PX = 10
# Reduction of the score for each pixel by which the length scale is too small.
LENGTH_PENALTY = 0.01
HIGH_EFFICIENCY = 0.70
# Designs are not evaluated if they agree this closely with an evaluated one.
DUPLICATE_AGREEMENT = 0.985


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of the search, which are also the command line arguments."""

    seed: int = 0
    num_designs: int = 2048
    top_k: int = 24
    num_terms: int = core.DEFAULT_NUM_TERMS
    max_seconds: float = 3600.0
    batch_size: int = 128
    steps: int = 400
    learning_rate: float = 0.03
    rounds: int = 2
    evals_per_round: int = 8
    fit_steps: int = 300
    max_slices: int = 8
    pool_size: int = 512
    max_agreement: float = 0.9
    offspring_fraction: float = 0.4
    min_thickness_um: float = 0.6
    max_thickness_um: float = 0.8


@dataclasses.dataclass(frozen=True)
class Model:
    """A calibrated slice model."""

    settings: sb.Settings
    params: sb.ModelParams

    def describe(self) -> dict[str, Any]:
        """Return the model in a json-compatible form."""
        values = {k: onp.asarray(v).tolist() for k, v in self.params._asdict().items()}
        return {**self.settings._asdict(), **values}


class Pool(NamedTuple):
    """Optimised designs in host memory, with the slice model results of each."""

    batch: sb.Batch
    names: onp.ndarray
    metric: onp.ndarray
    total: onp.ndarray

    def take(self, idx: onp.ndarray) -> "Pool":
        """Return the designs with the given indices."""
        return jax.tree_util.tree_map(lambda x: x[idx], self)

    def efficiency_score(self) -> onp.ndarray:
        """Return a score that favors a high total efficiency over uniformity."""
        return self.total**0.75 * self.metric**0.25

    def best(self, count: int) -> "Pool":
        """Return the best designs by either the eval metric or the efficiency score."""
        scores = (self.metric, self.efficiency_score())
        ranks = [onp.argsort(onp.argsort(-score)) for score in scores]
        return self.take(onp.argsort(onp.minimum(*ranks), kind="stable")[:count])


@dataclasses.dataclass(frozen=True)
class Record:
    """A design with its full-wave results; the density is smooth."""

    density: onp.ndarray
    thickness_um: float
    info: dict[str, Any]


def log(start: float, message: str) -> None:
    """Print a message with the elapsed time."""
    print(f"[{time.time() - start:6.0f}s] {message}", flush=True)


def summarise(efficiency: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    """Return the eval metric and total efficiency for `(num, 7, 7)` efficiencies."""
    high, low = efficiency.max(axis=(1, 2)), efficiency.min(axis=(1, 2))
    total = efficiency.sum(axis=(1, 2))
    return total * 2 * low / (high + low), total


@functools.cache
def template_params() -> core.Params:
    """Return challenge parameters, of which only the metadata is relevant."""
    return core.make_challenge(num_terms=100).component.init(jax.random.PRNGKey(0))


def make_params(density: onp.ndarray, thickness_um: float) -> core.Params:
    """Return challenge parameters for the given density and thickness."""
    params = template_params()
    values = {core.DENSITY: density, core.THICKNESS_GRATING: thickness_um}
    updates = {
        name: dataclasses.replace(
            params[name], array=jnp.asarray(value, params[name].array.dtype)
        )
        for name, value in values.items()
    }
    return {**params, **updates}


def make_pool(model: Model, batch: sb.Batch, names: onp.ndarray, size: int) -> Pool:
    """Return the finite designs, scored in chunks of `size` when binarized."""
    num = len(names)
    chunks = []
    for first in range(0, num, size):
        # Repeat designs to fill the last chunk, so that only one shape is compiled.
        idx = onp.arange(first, first + size) % num
        chunk = sb.Batch(*(jnp.asarray(x[idx]) for x in batch))
        binary = (sb.export_densities(chunk) > 0.5).astype(chunk.latents.dtype)
        result = sb.predict(model.settings, model.params, binary, chunk.thickness_um)
        chunks.append(onp.asarray(result))
    metric, total = summarise(onp.concatenate(chunks)[:num])
    pool = Pool(sb.Batch(*(onp.asarray(x) for x in batch)), names, metric, total)
    finite = onp.isfinite(metric) & onp.isfinite(pool.batch.latents).all(axis=(1, 2))
    if not finite.all():
        print(f"Dropped {num - finite.sum()} designs that are not finite", flush=True)
    return pool.take(onp.flatnonzero(finite))


def diverse(
    pool: Pool,
    score: onp.ndarray,
    count: int,
    max_agreement: float,
    evaluated: list[onp.ndarray],
) -> list[int]:
    """Return indices of the best designs that differ from each other.

    Designs that nearly equal one of the `evaluated` densities are skipped.
    """
    densities = sb.export_densities(pool.batch)
    spectra = sb.signed_spectra(densities)
    blocked = onp.zeros(len(score), dtype=bool)
    for density in evaluated:
        blocked |= onp.asarray(sb.agreement(density, spectra)) > DUPLICATE_AGREEMENT
    picks: list[int] = []
    while len(picks) < count and not blocked.all():
        pick = int(onp.argmax(onp.where(blocked, -onp.inf, score)))
        picks.append(pick)
        blocked |= onp.asarray(sb.agreement(densities[pick], spectra)) > max_agreement
        blocked[pick] = True
    return picks


def select(
    pool: Pool, count: int, config: Config, evaluated: list[onp.ndarray]
) -> list[int]:
    """Return indices of designs for full-wave evaluation, the most promising first.

    One third are chosen for efficiency. Small features reduce the score of a design.
    """
    picks: list[int] = []
    densities = onp.asarray(sb.export_densities(pool.batch))
    num_efficient = count // 3
    for score, num in (
        (pool.metric, count - num_efficient),
        (pool.efficiency_score(), num_efficient),
    ):
        skip = [*evaluated, *(densities[i] for i in picks)]
        candidates = diverse(pool, score, 3 * num, config.max_agreement, skip)
        scales = [
            min(core.length_scale(make_params(densities[i], 0.7))) for i in candidates
        ]
        penalties = [LENGTH_PENALTY * max(0, MIN_LENGTH_PX - x) for x in scales]
        order = onp.argsort([p - score[i] for i, p in zip(candidates, penalties)])
        picks += [candidates[i] for i in order[:num]]
    return picks


def rank_correlation(a: onp.ndarray, b: onp.ndarray) -> float:
    """Return the Spearman correlation, or zero if it is not defined."""
    if len(a) < 3 or onp.ptp(a) == 0 or onp.ptp(b) == 0:
        return 0.0
    ranks = [onp.argsort(onp.argsort(x)) for x in (a, b)]
    return float(onp.corrcoef(*ranks)[0, 1])


def quality(result: onp.ndarray, target: onp.ndarray) -> dict[str, float]:
    """Compare efficiencies with full-wave ones; a lower `score` is better.

    The score is mostly the rms error, since rank correlations of few designs are noisy.
    """
    rms = float(onp.sqrt(onp.mean((result - target) ** 2)) / onp.mean(target))
    by_metric, by_total = (
        rank_correlation(x, y) for x, y in zip(summarise(result), summarise(target))
    )
    return {
        "relative_rms": rms,
        "metric_rank_correlation": by_metric,
        "total_rank_correlation": by_total,
        "score": rms - 0.1 * by_metric,
    }


class Calibration:
    """Compares and fits slice models to the full-wave results in `records`."""

    def __init__(self, records: list[Record], config: Config) -> None:
        """Collect the binary designs and their full-wave efficiencies."""
        self.num, self.fit_steps = len(records), config.fit_steps
        self.max_slices = config.max_slices
        # Repeating designs to a constant number avoids compilation in every round.
        self.capacity = max(self.num, config.evals_per_round * config.rounds)
        idx = onp.arange(self.capacity) % self.num
        binary = onp.stack([r.density > 0.5 for r in records])[idx]
        self.densities = jnp.asarray(binary, float)
        thickness = onp.stack([r.thickness_um for r in records])[idx]
        self.thickness = jnp.asarray(thickness, float)
        self.target = onp.stack([r.info["order_efficiencies"] for r in records])
        self.padded_target = jnp.asarray(self.target[idx], float)

    def predict(self, model: Model) -> onp.ndarray:
        """Return the efficiencies predicted by the `model`."""
        args = (model.params, self.densities, self.thickness)
        return onp.asarray(sb.predict(model.settings, *args))[: self.num]

    def fit(self, model: Model, included: onp.ndarray) -> Model:
        """Return the `model` fitted to the designs where `included` is `True`."""
        padded = onp.pad(included, (0, self.capacity - self.num))
        params, _ = sb.fit_params(
            model.settings,
            self.fit_steps,
            model.params,
            self.densities,
            self.thickness,
            self.padded_target,
            jnp.asarray(padded, float),
        )
        return Model(model.settings, params)

    def rank_grid(self) -> list[tuple[Model, dict[str, float]]]:
        """Return all models without corrections and their quality, best first."""
        models = [
            Model(sb.Settings(num_slices, quadratic), sb.default_params(index))
            for num_slices in (1, 2, 3, 4, 6, 8)
            if num_slices <= self.max_slices
            for quadratic in (False, True)
            for index in REFERENCE_INDICES
        ]
        grid = [(model, quality(self.predict(model), self.target)) for model in models]
        return sorted(grid, key=lambda item: item[1]["score"])

    def cross_validate(self, start: Model) -> dict[str, float]:
        """Return the quality for designs that were excluded from the fit."""
        folds = onp.arange(self.num) % min(self.num, 8)
        held_out = onp.zeros_like(self.target)
        for fold in onp.unique(folds):
            result = self.predict(self.fit(start, folds != fold))
            held_out[folds == fold] = result[folds == fold]
        return quality(held_out, self.target)

    def orientation_rms(self, result: onp.ndarray) -> dict[str, float]:
        """Return the errors for reoriented orders; `identity` should be the best."""
        variants = {
            "identity": result,
            "transposed": result.transpose(0, 2, 1),
            "flipped": result[:, ::-1, ::-1],
        }
        return {k: quality(v, self.target)["relative_rms"] for k, v in variants.items()}


def calibrate(records: list[Record], config: Config) -> tuple[Model, dict[str, Any]]:
    """Return the model that agrees best with full-wave results, and a report.

    The corrections of the three best settings are cross-validated, and are used only if
    they improve the agreement for designs that were excluded from the fit.
    """
    calibration = Calibration(records, config)
    grid = calibration.rank_grid()
    best, best_score, corrected = grid[0][0], grid[0][1]["score"], False
    # The reference index is fitted, so that only the best one is tried per setting.
    starts = {model.settings: model for model, _ in reversed(grid)}
    order = list(dict.fromkeys(model.settings for model, _ in grid))
    validation = []
    for settings in order[:3] if len(records) >= 4 else []:
        entry = calibration.cross_validate(starts[settings])
        validation.append({**starts[settings].describe(), **entry})
        if entry["score"] < best_score:
            best, best_score, corrected = starts[settings], entry["score"], True
    if corrected:
        best = calibration.fit(best, onp.ones(len(records), dtype=bool))
    result = calibration.predict(best)
    report = {
        "num_designs": len(records),
        "model": best.describe(),
        "corrected": corrected,
        "fitted": quality(result, calibration.target),
        "cross_validation": validation,
        "orientation_rms": calibration.orientation_rms(result),
        "grid": [{**model.describe(), **entry} for model, entry in grid],
    }
    return best, report


class FullWave:
    """Evaluates designs with the full-wave model, saving all results after each."""

    def __init__(self, config: Config, out: pathlib.Path, start: float) -> None:
        """Initialises the instance, without any results."""
        self.config, self.out, self.start = config, out, start
        self.records: list[Record] = []
        self.seconds = 30.0  # Duration of the last evaluation.

    def has_time(self, num_evaluations: int) -> bool:
        """Return `True` if there is time for the given number of evaluations."""
        needed = time.time() - self.start + num_evaluations * self.seconds
        return needed < self.config.max_seconds

    def evaluate(self, pool: Pool, model: Model) -> None:
        """Evaluate all designs of the `pool`, unless the time runs out."""
        densities = onp.asarray(sb.export_densities(pool.batch))
        for i, density in enumerate(densities):
            if self.records and not self.has_time(1):
                log(self.start, f"No time to evaluate {len(densities) - i} designs")
                return
            begin = time.time()
            thickness_um = float(pool.batch.thickness_um[i])
            params = make_params(density, thickness_um)
            result = core.evaluate(params, self.config.num_terms)
            self.seconds = time.time() - begin
            info = {
                "name": str(pool.names[i]),
                "seed": self.config.seed,
                "slice_eval_metric": float(pool.metric[i]),
                "slice_total_efficiency": float(pool.total[i]),
                "fwhm_px": float(pool.batch.fwhm_px[i]),
                "uniformity_weight": float(pool.batch.uniformity_weight[i]),
                **result,
                "slice_model": model.describe(),
            }
            keys = ("name", "slice_eval_metric", "eval_metric", "total_efficiency")
            keys += ("uniformity_error", "minimum_width_px", "minimum_spacing_px")
            log(self.start, f"Full-wave: { {k: info[k] for k in keys} }")
            if onp.isfinite(result["eval_metric"]):
                record = Record(density, thickness_um, info)
                self.records = [*self.records, record]
                self.export()

    def export(self) -> None:
        """Save all evaluated designs, ordered by their full-wave eval metric."""
        ranked = sorted(self.records, key=lambda r: -r.info["eval_metric"])
        designs = []
        for rank, record in enumerate(ranked, start=1):
            name = f"candidates/rank{rank:02d}.json"
            params = make_params(record.density, record.thickness_um)
            core.save_params(self.out / name, params)
            designs.append({"rank": rank, "file": name, **record.info})
        efficient = [d for d in designs if d["total_efficiency"] > HIGH_EFFICIENCY]
        ranking = {
            "config": dataclasses.asdict(self.config),
            "by_metric": [d["file"] for d in designs],
            "high_efficiency": [d["file"] for d in efficient],
            "designs": designs,
        }
        (self.out / "ranking.json").write_text(json.dumps(ranking, indent=2))


def plan_rounds(config: Config) -> list[list[str]]:
    """Return the kind of each batch, for the pilot round and all other rounds."""
    num_batches = max(config.rounds, -(-config.num_designs // config.batch_size) - 1)
    rounds = [["random"]]
    for i in range(config.rounds):
        num = num_batches * (i + 1) // config.rounds - num_batches * i // config.rounds
        num_offspring = round((num - 1) * config.offspring_fraction)
        num_random = num - 1 - num_offspring
        rounds.append(
            ["polish"] + ["random"] * num_random + ["offspring"] * num_offspring
        )
    return rounds


def propose(kind: str, key: jax.Array, pool: Pool | None, config: Config) -> sb.Batch:
    """Return initial designs, which are based on the `pool` unless they are random."""
    size = config.batch_size
    if pool is None or kind == "random":
        thickness_range = (config.min_thickness_um, config.max_thickness_um)
        return sb.random_batch(key, size, thickness_range)
    elite = pool.best(2 * size)
    if kind == "polish":
        return elite.take(onp.arange(size) % len(elite.names)).batch
    picks = diverse(elite, -onp.arange(len(elite.names)), 32, config.max_agreement, [])
    key_picks, key_children = jax.random.split(key)
    idx = jax.random.choice(key_picks, jnp.asarray(picks), (2, size))
    parents, partners = (elite.take(onp.asarray(i)).batch for i in idx)
    return sb.recombine(key_children, parents, partners)


def search_batch(
    kind: str, name: str, batch: sb.Batch, model: Model, config: Config
) -> Pool:
    """Return the optimised `batch`; only random designs start with a low sharpness."""
    is_random = kind == "random"
    schedule = sb.make_schedule(
        steps=config.steps if is_random else max(1, config.steps // 2),
        first_beta=2.0 if is_random else 8.0,
        first_exponent=4.0 if is_random else 8.0,
        rate=config.learning_rate,
    )
    batch, _ = sb.optimise(model.settings, model.params, batch, schedule)
    names = onp.asarray([f"{name}-{kind}-{i:03d}" for i in range(config.batch_size)])
    return make_pool(model, batch, names, config.batch_size)


def extend_pool(
    pool: Pool | None, kinds: list[str], model: Model, full_wave: FullWave, prefix: str
) -> Pool:
    """Return the pool with a new batch for each of `kinds`, unless time runs out."""
    config, start = full_wave.config, full_wave.start
    if pool is not None:
        # The model may have changed since the designs were scored.
        pool = make_pool(model, pool.batch, pool.names, config.batch_size)
    for i, kind in enumerate(kinds):
        if pool is not None and not full_wave.has_time(config.top_k):
            log(start, f"Skipping {len(kinds) - i} batches to save time")
            break
        name = f"{prefix}b{i:02d}"
        # A checksum gives each batch its own random numbers, unlike Python's `hash`.
        key = jax.random.PRNGKey(zlib.crc32(name.encode()) % 2**31)
        batch = propose(kind, key, pool, config)
        new = search_batch(kind, name, batch, model, config)
        log(
            start,
            f"{name} ({kind}): slice metric median {onp.median(new.metric):.3f}, "
            f"max {onp.max(new.metric):.3f}, max total {onp.max(new.total):.3f}",
        )
        if pool is not None:
            new = jax.tree_util.tree_map(lambda *x: onp.concatenate(x), pool, new)
        pool = new.best(config.pool_size)
    return pool


def evaluate_round(
    pool: Pool, model: Model, full_wave: FullWave, count: int, is_pilot: bool
) -> float:
    """Evaluate `count` designs; return the rank correlation of both eval metrics."""
    evaluated = [r.density for r in full_wave.records]
    picks = select(pool, count, full_wave.config, evaluated)
    if is_pilot:
        # Calibration also needs mediocre designs.
        num = len(pool.names)
        ranks = onp.linspace(num // 4, num - 1, count // 2).astype(int)
        others = onp.argsort(-pool.metric)[ranks].tolist()
        picks = list(dict.fromkeys([*picks[: count - count // 2], *others]))
    full_wave.evaluate(pool.take(onp.asarray(picks, dtype=int)), model)
    infos = [r.info for r in full_wave.records[len(evaluated) :]]
    predicted = onp.asarray([d["slice_eval_metric"] for d in infos])
    return rank_correlation(predicted, onp.asarray([d["eval_metric"] for d in infos]))


def run(config: Config, out: pathlib.Path) -> list[Record]:
    """Run the search, and return all designs that were evaluated."""
    out.mkdir(parents=True, exist_ok=True)
    full_wave = FullWave(config, out, time.time())
    model = Model(sb.Settings(min(4, config.max_slices)), sb.default_params())
    pool: Pool | None = None
    reports: list[dict[str, Any]] = []
    for i, kinds in enumerate(plan_rounds(config)):
        pool = extend_pool(pool, kinds, model, full_wave, f"s{config.seed}r{i}")
        is_last = i == config.rounds
        count = config.top_k if is_last else config.evals_per_round
        correlation = evaluate_round(pool, model, full_wave, count, is_pilot=i == 0)
        log(full_wave.start, f"Rank correlation of new designs: {correlation:.2f}")
        report = {"round": i, "rank_correlation_of_new_designs": correlation}
        if not full_wave.records:
            raise RuntimeError("No design has a finite full-wave result.")
        if not is_last:
            model, calibration = calibrate(full_wave.records, config)
            report = {**report, **calibration}
            log(full_wave.start, f"Calibrated: {calibration['model']}")
            log(full_wave.start, f"Quality: {calibration['fitted']}")
        reports.append(report)
        (out / "calibration.json").write_text(json.dumps(reports, indent=2))
    return full_wave.records


def main(argv: list[str] | None = None) -> None:
    """Runs the search with settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    for field in dataclasses.fields(Config):
        name = "--" + field.name.replace("_", "-")
        parser.add_argument(name, type=field.type, default=field.default)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = vars(parser.parse_args(argv))
    out = args.pop("out")
    records = run(Config(**args), out)
    best = max(r.info["eval_metric"] for r in records)
    print(f"Evaluated {len(records)} designs, best eval metric {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
