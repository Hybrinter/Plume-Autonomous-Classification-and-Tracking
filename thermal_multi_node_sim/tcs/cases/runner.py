"""Solve the cases of a case file, level by level (spec 3.3 "Order and failures").

``solve_cases`` takes the environments ready to assemble, the resolved cases and,
optionally, the ids of the cases wanted (``heatflow`` solves one case and the cases it
refers to). It orders the cases by reference (``order.solve_levels``) and solves one
level at a time in an ``Executor``. ``solve_run`` does the same and also gives the
number of solve processes and the assemblers of this process (``SolveRun``).

Main process or pool (``solve_processes``): a command solves in its own process when it
solves fewer than ``POOL_MIN_CASES`` cases or ``--workers`` is 1; else it starts the spawn
pool of ``--workers`` processes. A pool costs about 1.4 s to start, more than a small
case file takes to solve on one core. The threshold is the measured crossover on a
12-core desktop (solve time, 6 pool processes): 9 cases 2.3 s here against 3.1 s in the
pool, 19 cases 4.2 s against 4.1 s, 38 cases 7.6 s against 5.0 s. The results do not
depend on which is used.

Non-obvious behaviour:
    - With ``wanted`` the cases solved are the wanted ones and every case they refer to,
      directly or through other cases (``needed_cases``); file order is kept.
    - Level 0 holds the bound and ``orbit`` cases; each later level the transients whose
      references are solved. A case whose reference failed or did not converge is not
      solved: ``solve_case`` gives ``Failed`` with ``blocked_by`` (rule E2 names both).
    - The configuration of a solve is that of the case's ``EnvSetup`` (``setup.configs``).
    - The result is in file order, whatever the worker count.
    - A case of an environment without a setup raises KeyError: the caller traces every
      environment the cases use, so this is a tool error.
    - ``views`` (an ``envload.ViewStore``) goes to the assemblers of this process only;
      pool workers build their own store.
    - ``SolveRun.assemblers`` are the assemblers of this process, built with ``views``.
      After a main-process solve their caches hold the views and loads of every case;
      after a pool solve they hold those of the levels with one task only.

Classes: SolveRun. Functions: env_setups, needed_cases, solve_processes, solve_run,
solve_cases.

Satisfies: spec 3.3 (order and failures), 5.3, 5.4 (the case and the cases it refers to).
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from ..check_cmd import CheckInputs, GeometryRun
from ..inputs.case_schema import CaseDef, references
from .assemble import Assembler, EnvSetup
from .envload import ViewStore
from .order import solve_levels
from .solve_case import CaseSolution
from .work import Executor, SolveTask

POOL_MIN_CASES: int = 20


@dataclass(frozen=True, slots=True, eq=False)
class SolveRun:
    """The result of ``solve_run``.

    Inputs (fields): solutions (dict[str, CaseSolution]): case id -> solution, in file
        order of the solved cases; processes (int): solve processes, 1 for this process,
        else the pool size; assemblers (dict[str, Assembler]): environment name -> the
        assembler of this process.
    """

    solutions: dict[str, CaseSolution]
    processes: int
    assemblers: dict[str, Assembler]


def solve_processes(n_cases: int, workers: int) -> int:
    """Number of solve processes for a number of cases and ``--workers``.

    Inputs: n_cases (int): cases to solve; workers (int): ``--workers``.
    Outputs: int: 1 (this process) when ``workers`` is at most 1 or ``n_cases`` is below
        ``POOL_MIN_CASES``; else ``workers`` (the spawn pool).
    Notes: reads ``POOL_MIN_CASES`` at call time, so a test can lower it.
    """
    if workers <= 1 or n_cases < POOL_MIN_CASES:
        return 1
    return workers


def env_setups(ci: CheckInputs, run: GeometryRun) -> dict[str, EnvSetup]:
    """One ``EnvSetup`` per traced environment.

    Inputs: ci (CheckInputs): loaded and ready; run (GeometryRun): traced.
    Outputs: dict environment name -> EnvSetup, in load order; empty when the graph, the
        study or the configs did not load.
    """
    graph, study, configs = ci.inputs.graph, ci.inputs.study, ci.configs
    if graph is None or study is None or configs is None:
        return {}
    return {
        env.name: EnvSetup(graph, env, study, configs, run.geometry[env.name])
        for env in ci.inputs.environments
        if env.name in run.geometry
    }


def needed_cases(cases: Sequence[CaseDef], wanted: Collection[str] | None) -> list[CaseDef]:
    """The wanted cases and every case they refer to.

    Inputs: cases (Sequence[CaseDef]): resolved cases in file order; wanted
        (Collection[str] | None): case ids; None for every case.
    Outputs: list[CaseDef] in file order. Notes: an unknown wanted id is ignored.
    """
    if wanted is None:
        return list(cases)
    by_id = {c.id: c for c in cases}
    keep: set[str] = set()
    todo = [cid for cid in wanted if cid in by_id]
    while todo:
        cid = todo.pop()
        if cid in keep:
            continue
        keep.add(cid)
        todo += [ref for ref in references(by_id[cid]) if ref in by_id]
    return [c for c in cases if c.id in keep]


def solve_cases(
    setups: Mapping[str, EnvSetup],
    cases: Sequence[CaseDef],
    wanted: Collection[str] | None,
    state_temps: Mapping[str, Mapping[str, float]],
    workers: int,
    views: ViewStore | None = None,
) -> dict[str, CaseSolution]:
    """Solve cases level by level (see module notes).

    Inputs: as ``solve_run`` (``workers`` processes: 1 solves in this process; no
        threshold is applied here).
    Outputs: dict case id -> CaseSolution, in file order of the solved cases.
    """
    return solve_run(setups, cases, wanted, state_temps, workers, views).solutions


def solve_run(
    setups: Mapping[str, EnvSetup],
    cases: Sequence[CaseDef],
    wanted: Collection[str] | None,
    state_temps: Mapping[str, Mapping[str, float]],
    workers: int,
    views: ViewStore | None = None,
) -> SolveRun:
    """Solve cases level by level and keep the assemblers of this process.

    Inputs:
        setups (Mapping[str, EnvSetup]): environment name -> setup; every environment
            the solved cases use.
        cases (Sequence[CaseDef]): resolved cases in file order (validated: references
            exist, no cycle).
        wanted (Collection[str] | None): ids to solve with what they refer to; None for
            every case.
        state_temps (Mapping[str, Mapping[str, float]]): case id -> node -> deg C of the
            state file of each ``state_file`` start (``state.check_state_starts``).
        workers (int): processes; 1 solves in this process (the caller applies
            ``solve_processes``).
        views (ViewStore | None): the view store of the assemblers of this process; None
            for a private one.
    Outputs: SolveRun.
    Notes: raises ValueError for a reference cycle and KeyError for an environment
        without a setup.
    """
    chosen = needed_cases(cases, wanted)
    by_id = {c.id: c for c in chosen}
    names = tuple(setups)
    index = {name: i for i, name in enumerate(names)}
    solved: dict[str, CaseSolution] = {}
    with Executor(workers, tuple(setups[name] for name in names), views) as executor:
        for level in solve_levels(chosen):
            tasks: list[SolveTask] = []
            for cid in level:
                case = by_id[cid]
                deps = {ref: solved[ref] for ref in references(case) if ref in solved}
                env = index[case.environment or ""]
                tasks.append(SolveTask(case, env, deps, state_temps.get(cid)))
            for case_id, solution in zip(level, executor.run(tasks), strict=True):
                solved[case_id] = solution
    solutions = {c.id: solved[c.id] for c in chosen}
    local = {name: executor.assemblers[index[name]] for name in names}
    return SolveRun(solutions, executor.workers, local)
