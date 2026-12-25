"""Final polish: raise the metric of a binary design while keeping it fabricable.

A level-set L-BFGS search with a penalty that rises in stages explores around the
design. Its binarised iterates are measured, repaired if needed, and scored, and the
best compliant one is refined by discrete edits that are accepted only if it stays
compliant and the true metric rises. No step can lose a better design found earlier.
"""

import argparse
import dataclasses
import functools
import json
import math
import pathlib
import time
from collections.abc import Callable
from typing import Any

import invrs_opt
import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym.challenges.library import challenge as library
from invrs_gym.challenges.library import component
from invrs_opt.parameterization import gaussian_levelset

from invrs_solutions.meta_atom_library import (
    discrete,
    evaluate,
    launch,
    lock,
    parallel_adjoint,
    problem,
)
from invrs_solutions.meta_atom_library.discrete import Array, Design, Progress

THICKNESS = library.LIBRARY_SPEC.thickness_metasurface
# Ranks a design whose simulation failed below every valid one.
FAILED_METRIC = -1.0


@dataclasses.dataclass(frozen=True)
class PolishConfig(discrete.RefineSettings):
    """Settings of a polishing run, including those of the discrete refinement.

    An odd `smoothing_factor` keeps downsampled boundary pixels away from exactly 0.5,
    which binarisation would always round to void.
    """

    penalties: tuple[float, ...] = (0.03, 0.1, 0.3, 1.0, 3.0)
    steps: int = 20
    check_every: int = 4
    length_scale: int = 13
    smoothing_factor: int = 3
    num_terms: int = 200
    score_terms: int = evaluate.EVAL_NUM_TERMS
    metric_batch: int = 256
    levelset_seconds: float = 1200.0
    refine_seconds: float = 1800.0
    workers: int = 0


def in_batches(function: Callable[[Any], Any], array: Array, size: int) -> Array:
    """Apply a jitted function in batches padded to one size, so it compiles once."""
    parts = []
    for start in range(0, len(array), size):
        part = array[start : start + size]
        padding = np.repeat(part[-1:], size - len(part), axis=0)
        output = function(jnp.asarray(np.concatenate([part, padding])))
        parts.append(np.asarray(output)[: len(part)])
    return np.concatenate(parts)


class Simulator:
    """Simulations at all evaluation wavelengths, in parallel over atom and wavelength.

    Gradients use `num_terms` Fourier terms and scores use `score_terms`. Implements
    `discrete.Physics`.
    """

    def __init__(self, config: PolishConfig) -> None:
        """Build the challenges and the jitted functions."""
        self.config = config
        wavelengths = evaluate.EVAL_WAVELENGTHS
        size = config.length_scale
        train = problem.build_challenge(config.num_terms, wavelengths, size, size)
        self.scorer = problem.build_challenge(config.score_terms, wavelengths)
        self.density = train.component.seed_density
        loss_fn = problem.build_loss("relative", train)

        workers = config.workers or launch.default_workers()
        pool = parallel_adjoint.WorkerPool(workers)
        trainer = parallel_adjoint.ParallelAdjoint(train, loss_fn, pool)
        self.gradient = trainer.value_and_grad
        self._solver = parallel_adjoint.ParallelAdjoint(self.scorer, loss_fn, pool)
        self._metrics = jax.jit(jax.vmap(self._metric))

    def params(self, atoms: Any, thickness: Any) -> problem.Params:
        """Return params that declare the level-set length scale."""
        array = jnp.asarray(atoms, jnp.float32)
        height = jnp.asarray(thickness, jnp.float32)
        return {
            "density": dataclasses.replace(self.density, array=array),
            "thickness": dataclasses.replace(THICKNESS, array=height),
        }

    def _metric(self, transmission: jax.Array) -> jax.Array:
        """Return the gym's eval metric of one library."""
        unused = jnp.zeros_like(transmission[..., 0])
        response = component.LibraryResponse(
            wavelength=self.scorer.component.sim_params.wavelength,
            transmission_rhcp=transmission[..., 0],
            transmission_lhcp=transmission[..., 1],
            reflection_rhcp=unused,
            reflection_lhcp=unused,
        )
        return self.scorer.eval_metric(response)

    def responses(self, atoms: Array, thickness: float) -> Array:
        """Return the transmission of each atom."""
        fields = self._solver.transmissions(atoms, thickness)
        # Order as (atom, wavelength, output, input) polarization.
        return np.stack([fields[..., :2], fields[..., 2:]], axis=-1)

    def metrics(self, responses: Array) -> Array:
        """Return the metric of each library assembled from atom responses."""
        metrics = in_batches(self._metrics, responses, self.config.metric_batch)
        return np.nan_to_num(metrics, nan=FAILED_METRIC)

    def flip_gains(self, design: Design) -> tuple[Array, float]:
        """Return the first-order loss decrease per pixel flip, and per um added."""
        _, grad = self.gradient(self.params(design.atoms, design.thickness))
        density = np.asarray(grad["density"].array)
        gains = np.where(design.atoms, density, -density)
        return gains, -float(grad["thickness"].array)

    def check(self, progress: Progress, design: Design, source: str) -> Progress:
        """Return progress with a design scored and, if worthwhile, repaired."""
        frame = self.density.fixed_void
        return discrete.check(self, progress, design, frame, self.config, source)


def design_from_params(params: problem.Params) -> Design:
    """Return the binary design of params that respect the mirror symmetry."""
    atoms = np.asarray(evaluate.binarize(params)["density"].array) > 0.5
    return Design(atoms, float(params["thickness"].array))


def run_stage(
    simulator: Simulator, state: Any, stage: int, progress: Progress, deadline: float
) -> tuple[Any, Progress]:
    """Minimise loss plus a fixed penalty from `state`, with an empty L-BFGS history.

    Returns the visited state that minimises the objective of the next stage.
    """
    config = simulator.config
    penalty = config.penalties[stage]
    settings = {"smoothing_factor": config.smoothing_factor}
    update = jax.jit(invrs_opt.levelset_lbfgsb(penalty=penalty, **settings).update)
    constraints = gaussian_levelset.gaussian_levelset(**settings).constraints
    violation_fn = jax.jit(lambda x: jnp.sum(jnp.maximum(constraints(x), 0.0) ** 2))
    next_penalty = config.penalties[min(stage + 1, len(config.penalties) - 1)]
    visited: tuple[tuple[float, Any], ...] = ()
    for i in range(config.steps):
        (loss, metric), grad = simulator.gradient(state.params)
        violation = float(violation_fn(state.latent_params["density"]))
        entry = {"penalty": penalty, "step": i, "loss": float(loss)}
        progress = progress.log(
            {**entry, "violation": violation, "gray_metric": float(metric)}
        )
        if not math.isfinite(entry["loss"] + violation):
            break
        visited = (*visited, (entry["loss"] + next_penalty * violation, state))
        finished = time.monotonic() > deadline or bool(state.opt_state["converged"])
        if i % config.check_every == 0 or i == config.steps - 1 or finished:
            design = design_from_params(state.params)
            progress = simulator.check(progress, design, f"levelset-{penalty:g}-{i}")
        if finished:
            break
        previous = state
        state = update(grad=grad, value=loss, params=state.params, state=state)
        # A failed line search leaves the point unchanged; the next stage restarts it.
        if np.array_equal(state.opt_state["x"], previous.opt_state["x"]):
            break
    if not visited:
        raise FloatingPointError(f"Loss is not finite at the start of stage {stage}.")
    return min(visited, key=lambda item: item[0])[1], progress


def run_levelset(
    simulator: Simulator,
    init: Design,
    progress: Progress,
    persist: Callable[[Progress], None],
) -> Progress:
    """Run every penalty stage that fits in the time limit."""
    config = simulator.config
    deadline = time.monotonic() + config.levelset_seconds
    optimizer = invrs_opt.levelset_lbfgsb(
        penalty=config.penalties[0], smoothing_factor=config.smoothing_factor
    )
    state = optimizer.init(simulator.params(init.atoms, init.thickness))
    # The initial solver state depends on the current point only through "x", so a
    # restart at the same latents needs no lossy conversion back from the density.
    blank = state.opt_state
    for stage in range(len(config.penalties)):
        if time.monotonic() > deadline:
            break
        fresh = {**blank, "x": state.opt_state["x"]}
        state = dataclasses.replace(state, opt_state=fresh)
        state, progress = run_stage(simulator, state, stage, progress, deadline)
        persist(progress)
    return progress


def save(
    output_dir: pathlib.Path, simulator: Simulator, init: str, progress: Progress
) -> None:
    """Save the best designs, declaring the challenge's length scale, and the record."""
    seed = simulator.scorer.component.seed_density
    chosen = progress.best_compliant or progress.best_any
    for scored, name in ((chosen, "params.json"), (progress.best_any, "best_any.json")):
        params = simulator.params(scored.design.atoms, scored.design.thickness)
        density = dataclasses.replace(seed, array=params["density"].array)
        problem.save_params({**params, "density": density}, output_dir / name)
    record = {
        "compliant": chosen.compliant,
        "warning": None if chosen.compliant else "params.json is NOT COMPLIANT",
        "params": chosen.summary(),
        "best_any": progress.best_any.summary(),
        "init": init,
        "config": dataclasses.asdict(simulator.config),
        "peak_memory_gb": problem.peak_memory_gb(),
        "history": progress.history,
    }
    (output_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")


def parse_args() -> tuple[argparse.Namespace, PolishConfig]:
    """Parse and validate command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    for field in dataclasses.fields(PolishConfig):
        flag, default = "--" + field.name.replace("_", "-"), field.default
        if field.name == "penalties":
            parser.add_argument(flag, type=float, nargs="+", default=list(default))
        else:
            parser.add_argument(flag, type=type(default), default=default)
    args = parser.parse_args()
    names = [field.name for field in dataclasses.fields(PolishConfig)]
    values = {name: getattr(args, name) for name in names}
    penalties = tuple(args.penalties)
    if penalties != tuple(sorted(penalties)) or penalties[0] <= 0:
        parser.error("--penalties must be positive and must not decrease.")
    if args.length_scale < discrete.MINIMUM_LENGTH:
        parser.error(f"--length-scale must be at least {discrete.MINIMUM_LENGTH}.")
    optional = ("penalties", "workers")
    if min(value for name, value in values.items() if name not in optional) <= 0:
        parser.error("All settings must be positive.")
    return args, PolishConfig(**{**values, "penalties": penalties})


def main() -> None:
    """Polish one design from the command line."""
    args, config = parse_args()
    loaded = design_from_params(problem.load_params(args.init))
    atoms = np.stack([discrete.canonical_atom(atom) for atom in loaded.atoms])
    init = Design(atoms, loaded.thickness)
    with lock.simulation_lock():
        simulator = Simulator(config)
        persist = functools.partial(save, args.output_dir, simulator, str(args.init))
        progress = simulator.check(Progress(), init, "init")
        persist(progress)
        progress = run_levelset(simulator, init, progress, persist)
        bounds = (float(THICKNESS.lower_bound), float(THICKNESS.upper_bound))
        deadline = time.monotonic() + config.refine_seconds
        frame = simulator.density.fixed_void
        progress = discrete.refine(
            simulator, progress, frame, bounds, config, deadline, persist
        )
    persist(progress)
    if progress.best_compliant is None:
        print("WARNING: no compliant design found, params.json is NOT COMPLIANT")


if __name__ == "__main__":
    main()
