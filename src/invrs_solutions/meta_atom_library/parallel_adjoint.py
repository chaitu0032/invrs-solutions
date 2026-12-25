"""Exact adjoint gradients from independent solves, spread over worker processes.

The loss depends on the design only through the transmission of each atom at each
wavelength. Every (atom, wavelength) pair is therefore solved once and its adjoint kept.
The gradient of the loss with respect to all transmissions is then pulled back through
each solve. Eigenproblems are never repeated to save memory, and pairs run in parallel.
Processes are used because threads of one JAX CPU client were measured not to scale.

The loss, metric and solver are those of the unmodified challenge.
"""

import dataclasses
import itertools
import multiprocessing
import traceback
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from invrs_gym.challenges.library import challenge as library
from invrs_gym.challenges.library import component as library_component

from invrs_solutions.meta_atom_library import problem

Array = np.ndarray
# Identifies a solver: approximate number of Fourier terms, and wavelengths.
SolverKey = tuple[int, tuple[float, ...]]


class AtomSolver:
    """Transmission of single atoms, with adjoints that are kept until pulled back."""

    def __init__(self, key: SolverKey) -> None:
        """Prepare the compiled functions; nothing is simulated yet."""
        self.component = problem.build_challenge(*key).component
        self.kept: list[Any] = []
        self._transmit = jax.jit(self._transmission)
        self._forward = jax.jit(
            lambda atom, height, wavelength: jax.vjp(
                lambda a, h: self._transmission(a, h, wavelength), atom, height
            )
        )
        self._pull_back = jax.jit(lambda vjp_fn, cotangent: vjp_fn(cotangent))

    def _transmission(
        self, atom: jax.Array, height: jax.Array, wavelength: jax.Array
    ) -> jax.Array:
        """Return (channel, re/im) of one atom; channels are rhcp 0, 1 and lhcp 0, 1."""
        bounds = self.component.spec.thickness_metasurface
        params = {
            "density": dataclasses.replace(
                self.component.seed_density, array=atom[None]
            ),
            "thickness": dataclasses.replace(bounds, array=height),
        }
        response, _ = self.component.response(params, wavelength=wavelength[None])
        fields = jnp.concatenate(
            [response.transmission_rhcp[0, 0], response.transmission_lhcp[0, 0]]
        )
        return jnp.stack([fields.real, fields.imag], axis=-1)

    def _arguments(self, task: tuple[Array, Array, float]) -> tuple[jax.Array, ...]:
        """Return the task as arrays of the default precision."""
        return tuple(jnp.asarray(x, jnp.result_type(float)) for x in task)

    def transmit(self, tasks: Sequence[Any]) -> list[Array]:
        """Return the transmission of each (atom, height, wavelength)."""
        return [np.asarray(self._transmit(*self._arguments(t))) for t in tasks]

    def forward(self, tasks: Sequence[Any]) -> list[Array]:
        """Return the transmissions, keeping the adjoint of each solve."""
        solved = [self._forward(*self._arguments(task)) for task in tasks]
        self.kept = [vjp_fn for _, vjp_fn in solved]
        return [np.asarray(value) for value, _ in solved]

    def pull_back(self, cotangents: Sequence[Array]) -> list[tuple[Array, Array]]:
        """Return (atom, height) gradients of the last solves, and release them."""
        pairs = zip(self.kept, cotangents, strict=True)
        pulled = [self._pull_back(f, jnp.asarray(c)) for f, c in pairs]
        self.kept = []
        return [(np.asarray(atom), np.asarray(height)) for atom, height in pulled]


def serve(connection: Any, use_x64: bool) -> None:
    """Answer (key, method, items) requests until `None` arrives."""
    jax.config.update("jax_enable_x64", use_x64)
    solvers: dict[SolverKey, AtomSolver] = {}
    while (request := connection.recv()) is not None:
        key, method, items = request
        try:
            if key not in solvers:
                solvers = {**solvers, key: AtomSolver(key)}
            answer = (True, getattr(solvers[key], method)(items))
        except Exception:  # Reported to, and raised by, the parent process.
            answer = (False, traceback.format_exc())
        connection.send(answer)


class WorkerPool:
    """Processes that each solve a fixed share of every request."""

    def __init__(self, workers: int) -> None:
        """Start the processes, which exit together with this one."""
        context = multiprocessing.get_context("spawn")
        pipes = [context.Pipe() for _ in range(workers)]
        self.connections = [ours for ours, _ in pipes]
        for _, theirs in pipes:
            arguments = (theirs, bool(jax.config.read("jax_enable_x64")))
            context.Process(target=serve, args=arguments, daemon=True).start()

    def request(self, key: SolverKey, method: str, items: Sequence[Any]) -> list[Any]:
        """Return one answer per item; item i always goes to the same worker."""
        count = len(self.connections)
        for i, connection in enumerate(self.connections):
            connection.send((key, method, list(items[i::count])))
        answers = [connection.recv() for connection in self.connections]
        errors = [answer for succeeded, answer in answers if not succeeded]
        if errors:
            raise RuntimeError(f"A worker failed:\n{errors[0]}")
        return [answers[i % count][1][i // count] for i in range(len(items))]


class ParallelAdjoint:
    """Loss, metric, gradient and transmissions of libraries for one challenge."""

    def __init__(
        self,
        challenge: library.LibraryChallenge,
        loss_fn: problem.LossFn,
        pool: WorkerPool,
    ) -> None:
        """Describe the solver to the workers and compile the loss."""
        sim_params = challenge.component.sim_params
        self.challenge = challenge
        self.loss_fn = loss_fn
        self.pool = pool
        self.wavelengths = tuple(np.asarray(sim_params.wavelength).tolist())
        self.key = (sim_params.approximate_num_terms, self.wavelengths)
        self._head = jax.jit(jax.value_and_grad(self._loss, has_aux=True))

    def _loss(self, transmissions: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the loss and eval metric of (atom, wavelength, channel, re/im)."""
        fields = transmissions[..., 0] + 1j * transmissions[..., 1]
        unused = jnp.zeros_like(fields[..., :2])
        response = library_component.LibraryResponse(
            wavelength=self.challenge.component.sim_params.wavelength,
            transmission_rhcp=fields[..., :2],
            transmission_lhcp=fields[..., 2:],
            reflection_rhcp=unused,
            reflection_lhcp=unused,
        )
        return self.loss_fn(response), self.challenge.eval_metric(response)

    def _solve(self, method: str, atoms: Any, height: Any) -> Array:
        """Return (atom, wavelength, channel, re/im) transmissions."""
        atoms, height = np.asarray(atoms), np.asarray(height)
        pairs = itertools.product(atoms, self.wavelengths)
        tasks = [(atom, height, wavelength) for atom, wavelength in pairs]
        parts = self.pool.request(self.key, method, tasks)
        return np.stack(parts).reshape(len(atoms), len(self.wavelengths), 4, 2)

    def transmissions(self, atoms: Any, height: Any) -> Array:
        """Return complex (atom, wavelength, channel) transmissions of any atoms."""
        fields = self._solve("transmit", atoms, height)
        return fields[..., 0] + 1j * fields[..., 1]

    def value_and_grad(
        self, params: problem.Params
    ) -> tuple[tuple[jax.Array, jax.Array], problem.Params]:
        """Return ((loss, eval metric), gradient), as `jax.value_and_grad` would."""
        density, thickness = params["density"], params["thickness"]
        fields = self._solve("forward", density.array, thickness.array)
        (loss, metric), cotangents = self._head(jnp.asarray(fields))
        seeds = list(np.asarray(cotangents).reshape(-1, 4, 2))
        pulled = self.pool.request(self.key, "pull_back", seeds)
        atoms = np.stack([atom for atom, _ in pulled])
        atoms = atoms.reshape(*fields.shape[:2], *atoms.shape[1:]).sum(axis=1)
        heights = np.stack([height for _, height in pulled]).sum()
        gradient = {
            "density": dataclasses.replace(density, array=jnp.asarray(atoms)),
            "thickness": dataclasses.replace(thickness, array=jnp.asarray(heights)),
        }
        return (loss, metric), gradient
