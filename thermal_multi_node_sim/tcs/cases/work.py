"""Solve tasks and the process pool that runs them (spec 3.3 "Order and failures", 5.3
``--workers``).

A task is one case with the solutions of the cases it refers to and, for a
``state_file`` start, the temperatures read from that file. The worker solves it with its
own ``Assembler`` of the case's environment (``solve_case``). Each worker receives the
``EnvSetup`` of every environment once (pool initializer ``init_worker``) and keeps one
``Assembler`` per environment in the module-level ``_ASSEMBLERS``, so the geometry is
never sent again and the incident loads are cached where they are used.

Non-obvious behaviour:
    - Spawn-safe: ``run_task`` is a module-level function and every argument is a frozen
      dataclass of plain records and numpy arrays. The pool always uses the ``spawn``
      start method, so Linux runs exercise the Windows path. The configuration travels
      inside ``EnvSetup`` (never a module global), so ``--config-dir`` reaches the
      workers.
    - ``--workers 1`` (or a single task) solves in the main process without a pool; the
      main process then holds ``_ASSEMBLERS`` itself. The main process always builds its
      ``_ASSEMBLERS`` (``Executor.__enter__``), with the view store the caller gives
      (``envload.ViewStore``, shared with the resolve of the command); ``assemblers``
      hands them on (the heat-flow pages reuse them).
    - A pool worker builds its own view store: the store is never pickled (``initargs``
      holds only the setups).
    - Before a pool starts, the main process runs ``solve.warm_up``, so the time-step
      kernel is compiled once and the workers load it from the Numba cache instead of
      compiling it at the same time.
    - A task carries only the solutions its case refers to (``references``), not every
      solution of the run.
    - ``Executor.run`` gives the solutions in task order whatever the order in which the
      workers finish, so the results do not depend on the worker count.
    - Before the pool starts, the thread counts of the numerical libraries are set to 1
      in the environment the workers inherit (unless the user set them): the small
      matrices of a case gain nothing from threads, and N workers times N threads
      oversubscribe the CPUs.

Classes: SolveTask, Executor. Functions: init_worker, run_task.

Satisfies: spec 3.3 (order and failures), 5.3 (``--workers``).
"""

import multiprocessing
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from types import TracebackType

from ..inputs.case_schema import CaseDef
from ..solve import warm_up
from .assemble import Assembler, EnvSetup
from .envload import ViewStore
from .solve_case import CaseSolution, solve_case


@dataclass(frozen=True, slots=True, eq=False)
class SolveTask:
    """One case to solve.

    Inputs (fields):
        case (CaseDef): a resolved case.
        env_index (int): position of the case's environment in the setups given to
            ``init_worker``.
        deps (Mapping[str, CaseSolution]): the solutions of the cases it refers to.
        state_temps_c (Mapping[str, float] | None): node id -> deg C of its state file;
            None unless the case starts from a state file.
    """

    case: CaseDef
    env_index: int
    deps: Mapping[str, CaseSolution]
    state_temps_c: Mapping[str, float] | None


_ASSEMBLERS: dict[int, Assembler] = {}
THREAD_VARIABLES: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def init_worker(setups: tuple[EnvSetup, ...], views: ViewStore | None = None) -> None:
    """Pool initializer: one ``Assembler`` per environment.

    Inputs: setups (tuple[EnvSetup, ...]): every environment, by task ``env_index``;
        views (ViewStore | None): the view store of the assemblers; None for a new one of
        this process.
    Outputs: None.
    Notes: ``views`` stays optional because production relies on the default: the pool
        calls this initializer with ``initargs=(setups,)`` only (the store is never
        pickled), so every pool worker builds its own store. ``Executor.__enter__``
        passes the store of the command for the main process.
    """
    store = views if views is not None else ViewStore()
    _ASSEMBLERS.clear()
    for i, setup in enumerate(setups):
        _ASSEMBLERS[i] = Assembler(setup, store)


def run_task(task: SolveTask) -> CaseSolution:
    """Solve one task with the ``Assembler`` of its environment.

    Inputs: task (SolveTask). Outputs: CaseSolution (``Failed`` for a blocked case or a
        failed solve; ``solve_case`` decides).
    """
    asm = _ASSEMBLERS[task.env_index]
    return solve_case(asm, task.case, asm.setup.configs, task.deps, task.state_temps_c)


class Executor:
    """Runs tasks in this process or in a spawn process pool (context manager).

    Inputs (constructor): workers (int): 1 solves in this process; setups
        (tuple[EnvSetup, ...]): the environments the tasks refer to by index; views
        (ViewStore): the view store of the assemblers of this process.
    """

    def __init__(self, workers: int, setups: tuple[EnvSetup, ...], views: ViewStore) -> None:
        """Remember the settings.

        Inputs: workers (int); setups (tuple[EnvSetup, ...]); views (ViewStore).
        Outputs: None.
        """
        self.workers = max(1, workers)
        self.setups = setups
        self.views = views
        self.assemblers: dict[int, Assembler] = {}
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Executor:
        """Prepare the local assemblers; start the pool when more than one worker is asked.

        Outputs: Executor.
        Notes: ``assemblers`` holds the assemblers of this process by setup index from
            here on. Before the pool starts, ``solve.warm_up`` compiles the time-step
            kernel here (it does nothing without Numba).
        """
        init_worker(self.setups, self.views)
        self.assemblers = dict(_ASSEMBLERS)
        if self.workers > 1:
            if self.setups:
                warm_up(self.setups[0].configs.integrator)
            for name in THREAD_VARIABLES:
                os.environ.setdefault(name, "1")
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=ctx,
                initializer=init_worker,
                initargs=(self.setups,),
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Shut the pool down. Inputs: the exception, if any. Outputs: None."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def run(self, tasks: Sequence[SolveTask]) -> list[CaseSolution]:
        """Solve every task.

        Inputs: tasks (Sequence[SolveTask]): independent of each other.
        Outputs: list[CaseSolution] in task order.
        """
        if self._pool is None or len(tasks) < 2:
            return [run_task(task) for task in tasks]
        return list(self._pool.map(run_task, tasks))
