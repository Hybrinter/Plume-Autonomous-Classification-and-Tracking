"""Solve the cases of a case file, level by level (spec 3.3 "Order and failures").

``solve_cases`` takes the environments ready to assemble, the resolved cases and,
optionally, the ids of the cases wanted (``heatflow`` solves one case and the cases it
refers to). It orders the cases by reference (``order.solve_levels``) and solves one
level at a time in an ``Executor``.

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

Functions: env_setups, needed_cases, solve_cases.

Satisfies: spec 3.3 (order and failures), 5.3, 5.4 (the case and the cases it refers to).
"""

from collections.abc import Collection, Mapping, Sequence

from ..check_cmd import CheckInputs, GeometryRun
from ..inputs.case_schema import CaseDef, references
from .assemble import EnvSetup
from .order import solve_levels
from .solve_case import CaseSolution
from .work import Executor, SolveTask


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
) -> dict[str, CaseSolution]:
    """Solve cases level by level (see module notes).

    Inputs:
        setups (Mapping[str, EnvSetup]): environment name -> setup; every environment
            the solved cases use.
        cases (Sequence[CaseDef]): resolved cases in file order (validated: references
            exist, no cycle).
        wanted (Collection[str] | None): ids to solve with what they refer to; None for
            every case.
        state_temps (Mapping[str, Mapping[str, float]]): case id -> node -> deg C of the
            state file of each ``state_file`` start (``state.check_state_starts``).
        workers (int): processes; 1 solves in this process.
    Outputs: dict case id -> CaseSolution, in file order of the solved cases.
    Notes: raises ValueError for a reference cycle and KeyError for an environment
        without a setup.
    """
    chosen = needed_cases(cases, wanted)
    by_id = {c.id: c for c in chosen}
    names = tuple(setups)
    index = {name: i for i, name in enumerate(names)}
    solved: dict[str, CaseSolution] = {}
    with Executor(workers, tuple(setups[name] for name in names)) as executor:
        for level in solve_levels(chosen):
            tasks: list[SolveTask] = []
            for cid in level:
                case = by_id[cid]
                deps = {ref: solved[ref] for ref in references(case) if ref in solved}
                env = index[case.environment or ""]
                tasks.append(SolveTask(case, env, deps, state_temps.get(cid)))
            for case_id, solution in zip(level, executor.run(tasks), strict=True):
                solved[case_id] = solution
    return {c.id: solved[c.id] for c in chosen}
