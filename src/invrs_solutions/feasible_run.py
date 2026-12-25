"""Run the always-feasible optimiser on a ceviche challenge and record the outcome.

    python -m invrs_solutions.generator <challenge> --brush-size 8 --steps 300
    python -m invrs_solutions.generator <challenge> --brush-size 8 --plan 150@20 150@10

A plan lists steps and the grid on which to take them. Coarse grids are cheap; the design is
resampled between grids, and the brush is scaled, so that every design stays feasible. The
recorded design is always made and evaluated on the default grid of the challenge.

With `--density-start 120@40`, a run first makes its own starting design by 120 steps of
unconstrained density optimisation on a 40 nm grid.
"""

import argparse
import contextlib
import dataclasses
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_variable, "2")

import cv2
import jax
import numpy as np

from invrs_solutions import (
    challenges,
    designs,
    fdfd_solver,
    generator,
    latent,
    locking,
    optimizers,
    records,
    worst_case,
)
from invrs_solutions import run as harness

DEFAULT_RESULTS_DIR = Path("results")
CHECKPOINT_SECONDS = 60.0
DENSITY_BETAS = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0)

# Beta schedule published for the WDM (Arrieta 2026; see results/references_ceviche.md): 25
# steps at each of the first four values, 50 at the next two, then 100 at infinite beta. The
# reward has no gradient at infinite beta, so those steps go to the last finite value.
SCHEDULES = {
    "wdm": {
        "betas": (4.0, 8.0, 16.0, 30.0, 60.0, 90.0),
        "stage_weights": (25.0, 25.0, 25.0, 25.0, 50.0, 150.0),
    }
}


@dataclasses.dataclass(frozen=True)
class Segment:
    """A number of steps on one grid; `None` is the default grid of the challenge."""

    steps: int
    grid_nm: int | None = None

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"A segment must have at least 1 step, got {self.steps}.")


@dataclasses.dataclass(frozen=True)
class Config:
    """Everything that determines a run. Brush sizes are in pixels of the default grid."""

    challenge: str
    settings: latent.Settings
    plan: tuple[Segment, ...]
    init_from: str = ""
    objective: str = worst_case.LOSS
    density_start: Segment | None = None

    def __post_init__(self) -> None:
        if self.objective not in worst_case.OBJECTIVES:
            raise ValueError(f"Unknown objective {self.objective!r}.")
        if not challenges.is_ceviche(self.challenge):
            raise ValueError(f"Only ceviche challenges are supported, got {self.challenge!r}.")
        if not self.plan:
            raise ValueError("The plan is empty.")
        if self.density_start is not None and self.init_from:
            raise ValueError("A run starts from a file or a density optimisation, not both.")
        start = self.density_start
        if start and start.grid_nm and not challenges.has_grid_option(self.challenge):
            raise ValueError("Grids can be chosen only for full ceviche challenges.")
        if challenges.has_grid_option(self.challenge):
            default = challenges.FULL_GRID_NM
            plan = tuple(
                dataclasses.replace(s, grid_nm=None if s.grid_nm == default else s.grid_nm)
                for s in self.plan
            )
            object.__setattr__(self, "plan", plan)
        elif any(segment.grid_nm is not None for segment in self.plan):
            raise ValueError("Grids can be chosen only for full ceviche challenges.")

    @property
    def total_steps(self) -> int:
        return sum(segment.steps for segment in self.plan)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self))

    @staticmethod
    def from_json(text: str) -> "Config":
        fields = json.loads(text)
        settings = latent.Settings(**fields.pop("settings"))
        plan = tuple(Segment(**segment) for segment in fields.pop("plan"))
        start = fields.pop("density_start", None)
        start = None if start is None else Segment(**start)
        return Config(settings=settings, plan=plan, density_start=start, **fields)


@dataclasses.dataclass(frozen=True)
class Progress:
    """A run in progress: the optimiser state, and the best metric at each segment's end."""

    config: Config
    state: latent.State
    grid_nm: int | None
    scores: tuple[float, ...] = ()
    run_id: str = ""  # Set once the run is recorded.


def parse_plan(items: list[str]) -> tuple[Segment, ...]:
    """Parse items such as `100@20`, i.e. 100 steps on a 20 nm grid, or `100`."""
    segments = []
    for item in items:
        steps, _, grid = item.partition("@")
        try:
            segments.append(Segment(int(steps), int(grid) if grid else None))
        except ValueError as error:
            raise ValueError(f"Invalid plan item {item!r}; use e.g. 100@20.") from error
    return tuple(segments)


# ---------------------------------------------------------------------------------------
# Checkpoints.
# ---------------------------------------------------------------------------------------

_POINT_ARRAYS = ("latent", "direction", "mean", "variance")


def save_checkpoint(path: Path, progress: Progress) -> None:
    """Save `progress`, replacing the file at once so that it is never half written."""
    state = progress.state
    points = {"point": state.point, "best": state.best}
    arrays = {
        f"{name}_{field}": getattr(point, field)
        for name, point in points.items()
        if point is not None
        for field in _POINT_ARRAYS
    }
    summary = {
        "config": progress.config.to_json(),
        "grid_nm": progress.grid_nm,
        "scores": progress.scores,
        "run_id": progress.run_id,
        "step": state.step,
        "best_metric": state.best_metric if state.best is not None else None,
        "rate_factor": state.rate_factor,
        "waited": state.waited,
        "scalars": {
            name: [point.beta, point.count] for name, point in points.items() if point is not None
        },
        "history": [dataclasses.astuple(step) for step in state.history],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as f:
        np.savez(f, summary=np.asarray(json.dumps(summary)), **arrays)
    os.replace(partial, path)


def read_summary(path: Path) -> dict[str, Any]:
    """Return the scalar contents of a checkpoint, without reading its arrays."""
    with np.load(path) as data:
        return json.loads(str(data["summary"]))


def load_checkpoint(path: Path) -> Progress:
    summary = read_summary(path)
    with np.load(path) as data:
        points = {
            name: latent.Point(
                **{field: data[f"{name}_{field}"] for field in _POINT_ARRAYS},
                beta=beta,
                count=count,
            )
            for name, (beta, count) in summary["scalars"].items()
        }
    best_metric = summary["best_metric"]
    state = latent.State(
        step=summary["step"],
        point=points["point"],
        best=points.get("best"),
        best_metric=-np.inf if best_metric is None else best_metric,
        rate_factor=summary["rate_factor"],
        waited=summary["waited"],
        history=tuple(latent.Step(*values) for values in summary["history"]),
    )
    return Progress(
        config=Config.from_json(summary["config"]),
        state=state,
        grid_nm=summary["grid_nm"],
        scores=tuple(summary["scores"]),
        run_id=summary["run_id"],
    )


# ---------------------------------------------------------------------------------------
# Running.
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Problem:
    """A challenge on one grid."""

    challenge: Any
    density: Any
    value_and_grad: latent.ValueAndGrad


def make_problem(challenge_name: str, grid_nm: int | None, objective: str) -> Problem:
    challenge = challenges.make(challenge_name, grid_nm)
    density = challenge.component.init(jax.random.PRNGKey(0))  # Only its shape is used.
    if not designs.is_density(density):
        raise ValueError(f"{challenge_name} does not have a single density as its parameters.")
    value_and_grad = worst_case.make_value_and_grad(challenge, objective)
    return Problem(challenge, density, value_and_grad)


class Runner:
    """Carries out the segments of a run, saving and continuing from a checkpoint."""

    def __init__(
        self,
        config: Config,
        *,
        results_dir: Path = DEFAULT_RESULTS_DIR,
        checkpoint: Path | None = None,
        stop_at: float = float("inf"),
        make_problem: Callable[[str, int | None, str], Problem] = make_problem,
        log: Callable[[str], None] = lambda line: print(line, flush=True),
    ) -> None:
        """Prepare a run. `stop_at` is the `time.time()` after which no step is started."""
        self._config = config
        self._results_dir = results_dir
        self._checkpoint = checkpoint
        self._stop_at = stop_at
        self._make_problem = make_problem
        self._log = log
        self._problems: dict[int | None, Problem] = {}

    def run(self, max_segments: int | None = None) -> Progress:
        """Do up to `max_segments` segments in total, recording the run after the last.

        Segments completed before the checkpoint count towards `max_segments`.
        """
        progress = self._resume()
        last = len(self._config.plan)
        while len(progress.scores) < min(last, max_segments or last):
            index = len(progress.scores)
            progress = self._run_segment(progress, index)
            if len(progress.scores) == index:  # Out of time.
                return progress
        return self.finish(progress) if len(progress.scores) == last else progress

    def finish(self, progress: Progress | None = None) -> Progress:
        """Evaluate and record the best design so far, unless this was done already.

        A design from a coarser grid is remade for the default one, which moves some of its
        edges. Its exact pixels are saved too, for refinement on the coarse grid.
        """
        start = time.perf_counter()
        progress = self._resume() if progress is None else progress
        if progress.run_id:
            return progress
        state = progress.state
        best = self._optimizer(progress.grid_nm).design(state)
        params = best if progress.grid_nm is None else self._optimizer(None).resample(best)
        problem = self._problem(None)
        settings = self._config.settings
        history = list(state.history)
        evaluation = harness.evaluate(problem.challenge, params)
        record = records.write(
            results_dir=self._results_dir,
            challenge_name=self._config.challenge,
            challenge=problem.challenge,
            optimizer=f"generator_{settings.brush}{settings.brush_size}",
            seed=settings.seed,
            grid_nm=self._config.plan[0].grid_nm,
            init_from=Path(self._config.init_from) if self._config.init_from else None,
            history=history,
            params=params,
            evaluation=evaluation,
            runtime_s=sum(s.seconds for s in history) + time.perf_counter() - start,
        )
        self._log(str(record))
        run_dir = self._results_dir / self._config.challenge / record.run_id
        if progress.grid_nm is not None:
            designs.save(run_dir / f"params_{progress.grid_nm}nm.npz", best)
        progress = dataclasses.replace(progress, run_id=record.run_id)
        save_checkpoint(run_dir / "state.npz", progress)
        self._save(progress)
        return progress

    def _resume(self) -> Progress:
        if self._checkpoint is not None and self._checkpoint.exists():
            progress = load_checkpoint(self._checkpoint)
            if progress.config != self._config:
                raise ValueError(f"{self._checkpoint} belongs to a run with other settings.")
            self._log(f"continuing from step {progress.state.step}")
            return progress
        grid_nm = self._config.plan[0].grid_nm
        optimizer = self._optimizer(grid_nm)
        if self._config.init_from:
            density = self._problem(grid_nm).density
            initial = designs.load(Path(self._config.init_from), like=density)
            state = optimizer.start_from_design(initial)
        elif self._config.density_start is not None:
            initial, steps = self._optimize_density()
            state = dataclasses.replace(optimizer.start_from_design(initial), history=steps)
        else:
            state = optimizer.random_start()
        progress = Progress(self._config, state, grid_nm)
        self._save(progress)
        return progress

    def _optimize_density(self) -> tuple[Any, tuple[latent.Step, ...]]:
        """Return an unconstrained design and its history, whose steps count up to -1."""
        config = self._config
        challenge = challenges.make(config.challenge, config.density_start.grid_nm)
        density = challenge.component.init(jax.random.PRNGKey(config.settings.seed))
        count = config.density_start.steps
        stages = optimizers.make_stages(optimizers.DENSITY_LBFGSB, count, DENSITY_BETAS)
        density, steps = harness.optimize(challenge, density, stages)
        history = tuple(
            latent.Step(
                step=step.step - count,
                stage=f"density {step.stage}",
                loss=step.loss,
                eval_metric=step.eval_metric,
                seconds=step.seconds,
                generator_seconds=0.0,
                flipped=0,
            )
            for step in steps
        )
        return density, history

    def _run_segment(self, progress: Progress, index: int) -> Progress:
        segment = self._config.plan[index]
        optimizer = self._optimizer(segment.grid_nm)
        state = progress.state
        if segment.grid_nm != progress.grid_nm:
            coarse = self._optimizer(progress.grid_nm).design(state)
            state = optimizer.continue_from(state, coarse)
        end = sum(s.steps for s in self._config.plan[: index + 1])
        saved_at = time.monotonic()

        def on_step(state: latent.State) -> bool:
            nonlocal saved_at
            self._log(_describe(state))
            if time.monotonic() - saved_at > CHECKPOINT_SECONDS:
                self._save(dataclasses.replace(progress, state=state, grid_nm=segment.grid_nm))
                saved_at = time.monotonic()
            return time.time() > self._stop_at

        if time.time() < self._stop_at:
            # A design recorded at an earlier time limit is no longer the final one.
            progress = dataclasses.replace(progress, run_id="")
            state = optimizer.advance(state, end, on_step)
        scores = progress.scores + ((state.best_metric,) if state.step >= end else ())
        progress = dataclasses.replace(
            progress, state=state, grid_nm=segment.grid_nm, scores=scores
        )
        self._save(progress)
        return progress

    def _save(self, progress: Progress) -> None:
        if self._checkpoint is not None:
            save_checkpoint(self._checkpoint, progress)

    def _problem(self, grid_nm: int | None) -> Problem:
        if grid_nm not in self._problems:
            config = self._config
            problem = self._make_problem(config.challenge, grid_nm, config.objective)
            self._problems = {**self._problems, grid_nm: problem}
        return self._problems[grid_nm]

    def _optimizer(self, grid_nm: int | None) -> latent.Optimizer:
        problem = self._problem(grid_nm)
        settings = self._config.settings
        if grid_nm is not None:
            scale = grid_nm / challenges.FULL_GRID_NM
            smallest = 3 if settings.brush == generator.NOTCHED else 2
            size = max(smallest, round(settings.brush_size / scale))
            settings = dataclasses.replace(settings, brush_size=size)
        label = "" if grid_nm is None else f"{grid_nm}nm "
        return latent.Optimizer(
            problem.value_and_grad, problem.density, settings, self._config.total_steps, label
        )


def _describe(state: latent.State) -> str:
    step = state.history[-1]
    return (
        f"{step.step:4d} {step.stage} loss={step.loss:.5g} eval={step.eval_metric:+.4f} "
        f"best={state.best_metric:+.4f} flipped={step.flipped} rate*{state.rate_factor:g} "
        f"generator={step.generator_seconds:.2f}s total={step.seconds:.1f}s"
    )


def prepare_process() -> None:
    """Set up numerical libraries for simulations in this process."""
    jax.config.update("jax_enable_x64", True)  # The FDFD solver is 64-bit already.
    cv2.setNumThreads(int(os.environ["OMP_NUM_THREADS"]))
    fdfd_solver.install()


# ---------------------------------------------------------------------------------------
# Command line.
# ---------------------------------------------------------------------------------------


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared with `population`."""
    names = [name for name in challenges.NAMES if challenges.is_ceviche(name)]
    default = latent.Settings()
    parser.add_argument("challenge", choices=names)
    parser.add_argument("--seed", type=int, default=default.seed)
    parser.add_argument("--brush", choices=generator.BRUSHES, default=default.brush)
    parser.add_argument(
        "--brush-size", type=int, required=True, help="pixels of the challenge's default grid"
    )
    parser.add_argument("--beta", type=float, nargs="+", help="one value for each stage")
    parser.add_argument("--learning-rate", type=float, nargs="+", default=default.learning_rates)
    parser.add_argument("--stage-weights", type=float, nargs="+", help="relative stage lengths")
    parser.add_argument("--schedule", choices=SCHEDULES, help="published beta schedule")
    parser.add_argument("--patience", type=int, default=default.patience)
    parser.add_argument("--decay", type=float, default=default.decay)
    parser.add_argument("--min-rate-factor", type=float, default=default.min_rate_factor)
    parser.add_argument("--kick", type=float, default=default.kick)
    parser.add_argument(
        "--max-flip", type=float, default=default.max_flip, help="fraction of pixels, e.g. 0.01"
    )
    parser.add_argument("--objective", choices=worst_case.OBJECTIVES, default=worst_case.LOSS)
    parser.add_argument("--latent-scale", type=float, default=default.latent_scale)
    parser.add_argument(
        "--init-from", type=Path, help="params.npz of our own run; never a published design"
    )
    parser.add_argument("--density-start", help="e.g. 120@40; see above")
    parser.add_argument("--init-amplitude", type=float, default=default.init_amplitude)
    parser.add_argument("--init-noise", type=float, default=default.init_noise)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--no-lock",
        action="store_true",
        help="allow parallel runs; only for machines that are not shared",
    )


def settings_from(args: argparse.Namespace) -> latent.Settings:
    if args.schedule and (args.beta or args.stage_weights):
        raise ValueError("--schedule replaces --beta and --stage-weights; do not give both.")
    stages = {
        "betas": args.beta or latent.DEFAULT_BETAS,
        "stage_weights": args.stage_weights or (),
    }
    return latent.Settings(
        seed=args.seed,
        brush=args.brush,
        brush_size=args.brush_size,
        learning_rates=args.learning_rate,
        patience=args.patience,
        decay=args.decay,
        min_rate_factor=args.min_rate_factor,
        kick=args.kick,
        max_flip=args.max_flip,
        latent_scale=args.latent_scale,
        init_amplitude=args.init_amplitude,
        init_noise=args.init_noise,
        **(SCHEDULES[args.schedule] if args.schedule else stages),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_arguments(parser)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--grid-nm", type=int, help="grid for --steps (full challenges only)")
    parser.add_argument("--plan", nargs="+", help="e.g. 150@20 150@10; replaces --steps")
    parser.add_argument("--checkpoint", type=Path, help="file to continue from and save to")
    parser.add_argument("--max-hours", type=float, help="stop and record after this time")
    args = parser.parse_args()
    grid = "" if args.grid_nm is None else f"@{args.grid_nm}"
    try:
        config = Config(
            challenge=args.challenge,
            settings=settings_from(args),
            plan=parse_plan(args.plan or [f"{args.steps}{grid}"]),
            init_from="" if args.init_from is None else str(args.init_from),
            objective=args.objective,
            density_start=parse_plan([args.density_start])[0] if args.density_start else None,
        )
    except ValueError as error:
        parser.error(str(error))
    with contextlib.nullcontext() if args.no_lock else locking.simulation_lock():
        prepare_process()
        stop_at = time.time() + 3600 * args.max_hours if args.max_hours else float("inf")
        runner = Runner(
            config, results_dir=args.results_dir, checkpoint=args.checkpoint, stop_at=stop_at
        )
        runner.finish(runner.run())


if __name__ == "__main__":
    main()
