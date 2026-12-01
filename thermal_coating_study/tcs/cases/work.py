"""Solve tasks and the process pool that runs them (spec 5.12 run time; notes R17).

A task is one point, coating and life with its assembled ``Problem``; the pool only
solves (assembly, picks and file writing stay in the main process). Tasks travel in
batches (all coatings and lives of a steady point together) to keep the pickling
overhead small.

Non-obvious behaviour:
    - Spawn-safe (R17): ``run_batch`` is a module-level function and every argument is a
      frozen dataclass of tuples and numpy arrays. The pool always uses the ``spawn``
      start method, so Linux runs exercise the Windows path.
    - ``--workers 1`` (or a single batch) runs in the main process without a pool.
    - Long batches are sent first (transients, then repeating orbits, then steady
      states) so the pool does not wait on one long task at the end.
    - A solver failure (``RuntimeError`` / ``ValueError`` of the kept solver) does not
      stop the run: the outcome carries the message and the caller reports it (E2).

    - The pool also draws the charts, one job per environment and life (``run_draw``).

Classes: SolveKind, SolveTask, Outcome, DrawJob, Executor. Functions: run_task,
run_batch, run_draw.

Satisfies: spec 5.12 (process pool), 5.13 ``--workers``, notes R17.
"""

import enum
import multiprocessing
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from ..inputs.study_schema import Numerics
from ..report.plot import RunInputs, draw_environment_life
from ..types import FloatArray
from .assemble import Problem
from .cyclic import cyclic_point
from .series import Series
from .steady import SteadyBranch, steady_branches
from .transient import transient_point


class SolveKind(enum.Enum):
    """What a task solves."""

    STEADY = "STEADY"
    CYCLIC = "CYCLIC"
    TRANSIENT = "TRANSIENT"


@dataclass(frozen=True, slots=True, eq=False)
class SolveTask:
    """One solve.

    Inputs: tag (int): the caller's key; kind (SolveKind); problem (Problem); numerics
        (Numerics); start_k (FloatArray, (N,) | None): transient start, None for the
        steady state; t_end_s (float): transient duration, s.
    """

    tag: int
    kind: SolveKind
    problem: Problem
    numerics: Numerics
    start_k: FloatArray | None  # np.ndarray[float64, (N,)]
    t_end_s: float


@dataclass(frozen=True, slots=True, eq=False)
class Outcome:
    """Result of one task.

    Inputs: tag (int); branches (tuple[SteadyBranch, ...]); series (Series | None):
        None for a steady task; error (str | None): solver failure; seconds (float).
    """

    tag: int
    branches: tuple[SteadyBranch, ...]
    series: Series | None
    error: str | None
    seconds: float


def run_task(task: SolveTask) -> Outcome:
    """Solve one task. Inputs: task (SolveTask). Outputs: Outcome."""
    start = time.perf_counter()
    series: Series | None = None
    try:
        if task.kind is SolveKind.STEADY:
            branches = steady_branches(task.problem)
        elif task.kind is SolveKind.CYCLIC:
            branches, series = cyclic_point(task.problem, task.numerics)
        else:
            branches, series = transient_point(
                task.problem, task.start_k, task.t_end_s, task.numerics.transient_dt_s
            )
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return Outcome(task.tag, (), None, str(exc), time.perf_counter() - start)
    return Outcome(task.tag, branches, series, None, time.perf_counter() - start)


def run_batch(batch: Sequence[SolveTask]) -> list[Outcome]:
    """Solve a batch in order. Inputs: batch (Sequence[SolveTask]). Outputs: list[Outcome]."""
    return [run_task(task) for task in batch]


@dataclass(frozen=True, slots=True, eq=False)
class DrawJob:
    """Charts of one environment and life.

    Inputs: inputs (RunInputs); environment, life (str); life_path (Path).
    """

    inputs: RunInputs
    environment: str
    life: str
    life_path: Path


def run_draw(job: DrawJob) -> int:
    """Draw the charts of one job. Inputs: job (DrawJob). Outputs: int, charts written."""
    return len(draw_environment_life(job.inputs, job.environment, job.life, job.life_path, False))


def _cost(batch: Sequence[SolveTask]) -> int:
    """Sort key: transients first, steady states last. Outputs: int."""
    if not batch:
        return 3
    kind = batch[0].kind
    if kind is SolveKind.TRANSIENT:
        return 0
    if kind is SolveKind.CYCLIC:
        return 1
    return 2


class Executor:
    """Runs batches serially or in a spawn process pool (context manager).

    Inputs (constructor): workers (int): 1 runs in this process.
    """

    def __init__(self, workers: int) -> None:
        """Remember the worker count. Inputs: workers (int). Outputs: None."""
        self.workers = max(1, workers)
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Executor:
        """Start the pool when more than one worker is asked. Outputs: Executor."""
        if self.workers > 1:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Shut the pool down. Outputs: None."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def run(self, batches: Sequence[Sequence[SolveTask]]) -> dict[int, Outcome]:
        """Solve every batch.

        Inputs: batches (Sequence[Sequence[SolveTask]]). Outputs: dict[int, Outcome] by tag.
        """
        ordered = sorted((list(b) for b in batches if b), key=_cost)
        out: dict[int, Outcome] = {}
        if self._pool is None or len(ordered) < 2:
            for batch in ordered:
                for outcome in run_batch(batch):
                    out[outcome.tag] = outcome
            return out
        for outcomes in self._pool.map(run_batch, ordered):
            for outcome in outcomes:
                out[outcome.tag] = outcome
        return out

    def draw(self, jobs: Sequence[DrawJob]) -> int:
        """Draw the charts of every job (one job per worker at a time).

        Inputs: jobs (Sequence[DrawJob]). Outputs: int, charts written.
        """
        if self._pool is None or len(jobs) < 2:
            return sum(run_draw(job) for job in jobs)
        return sum(self._pool.map(run_draw, jobs))
