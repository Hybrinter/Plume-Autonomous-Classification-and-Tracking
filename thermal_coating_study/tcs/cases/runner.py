"""Work list of a run: every selected case of every environment and coating life, solved
level by level in the ``at`` dependency order, serially or in a process pool (spec 5.7,
5.12; notes R2, R3, R4).

One level holds the cases whose ``at`` targets are in earlier levels, across all
environments and lives, so the pool always has the most work at once. For each case:

1. Points per life: the grid, or the ``at`` points (picks and ``where`` resolved on the
   target's rows of the same environment and life, R3), or the single transient point.
2. Tasks: per point (union over the lives) per life and coating, one ``SolveTask`` (the
   worker assembles and solves it, ``work``). Steady points go in one batch per point
   (so a worker computes the point's incident loads once); orbits and transients one
   task per batch. Consecutive steady points of one pose and orientation share a batch
   (up to ``STEADY_BATCH`` tasks), so a worker builds the load view of a free-environment
   orientation once instead of every worker building every orientation.
3. After the pool: ``PointSolution`` per point and coating, the case rows, the time-chart
   points (``time_charts``: picks on the case's own rows), the E findings.

Starts of transients: ``end_of_at`` is the end state of the ``at`` point of the same
coating (``results.final_temps``); ``uniform_c``; a state file (checked by rule I1 before
anything is solved); omitted: the steady state. ``--steady`` skips transients and solves
repeating-orbit cases as steady states. A case that cannot run (its ``at`` target has no
rows, a ``where`` names no point, a start is missing) gets no rows and a finding.

Classes: RunOptions, CaseState, EnvRun. Functions: life_word, make_env_run, resolve_ref,
env_levels, solve_all.

Satisfies: spec 5.7, 5.12, 5.13 (--only, --steady, --workers), notes R2, R3, R4.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..env import orbit_period_s
from ..inputs.env_schema import Case, CaseKind, PointRef, PointSel, StartKind
from ..inputs.study_schema import Coating
from ..report.tables import CaseRow
from ..resolve.exchange import Life
from ..types import Finding, FloatArray, Severity
from .assemble import DEFAULT_START_K, Assembler, EnvSetup
from .checks import e_findings, where_finding
from .points import (
    CasePoint,
    at_points,
    dependency_levels,
    grid_points,
    needed_cases,
    static_points,
    transient_point,
)
from .results import PointSolution, RowContext, case_rows, final_temps, pick_point
from .state import StateFile, check_state_start, start_vector, uniform_start
from .work import Executor, Outcome, SolveKind, SolveTask

PICK_RULE = "PICK"
STEADY_BATCH: int = 64


@dataclass(frozen=True, slots=True)
class RunOptions:
    """What to solve.

    Inputs: lives (tuple[Life, ...]); only (tuple[str, ...] | None): ``--only``;
        steady_only (bool): ``--steady``; root (Path): tool folder (state files).
    """

    lives: tuple[Life, ...]
    only: tuple[str, ...] | None
    steady_only: bool
    root: Path


@dataclass(slots=True)
class CaseState:
    """One case in one environment and life.

    Fields: case (Case); points (list[CasePoint]); sources (list[CasePoint]): the
        resolved ``at`` points; sols (dict[(point, coating), PointSolution]); rows
        (list[CaseRow]); chart_points (list[str]): points with a history; ran (bool):
        False when the case could not run.
    """

    case: Case
    points: list[CasePoint] = field(default_factory=list)
    sources: list[CasePoint] = field(default_factory=list)
    sols: dict[tuple[str, str], PointSolution] = field(default_factory=dict)
    rows: list[CaseRow] = field(default_factory=list)
    chart_points: list[str] = field(default_factory=list)
    ran: bool = False


@dataclass(slots=True)
class EnvRun:
    """One environment of a run.

    Fields: setup (EnvSetup); asm (Assembler); selected (list[str]): case ids;
        cases (dict[(life word, case id), CaseState]); findings (list[Finding]);
        states (dict[str, StateFile]): start files by case id; solves (dict[str, int]):
        count per solve kind.
    """

    setup: EnvSetup
    asm: Assembler
    selected: list[str]
    cases: dict[tuple[str, str], CaseState] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    states: dict[str, StateFile] = field(default_factory=dict)
    solves: dict[str, int] = field(default_factory=dict)


def life_word(life: Life) -> str:
    """``bol`` or ``eol``. Inputs: life. Outputs: str."""
    return life.value.lower()


def make_env_run(setup: EnvSetup, options: RunOptions) -> EnvRun:
    """An environment ready to solve, with rule I1 checked.

    Inputs: setup; options. Outputs: EnvRun (``findings`` holds the I1 findings).
    """
    env = setup.env
    selected = needed_cases(env, options.only)
    if options.steady_only:
        selected = [
            c.id for c in env.cases if c.id in selected and c.kind is not CaseKind.TRANSIENT
        ]
    er = EnvRun(setup, Assembler(setup), selected)
    names = tuple(er.asm.names[i] for i in er.asm.outputs)
    for case in env.cases:
        if case.id in selected and case.start.kind is StartKind.STATE_FILE:
            found, state = check_state_start(
                env, case, setup.graph.name, setup.study, names, options.root
            )
            er.findings += found
            if state is not None:
                er.states[case.id] = state
    return er


def resolve_ref(
    er: EnvRun, life: str, ref: PointRef | tuple[str, PointSel], obj: str
) -> CasePoint | None:
    """The point an ``at`` / chart / heatflow selector names, on solved rows.

    Inputs: er; life (word); ref (PointRef, or (case id, selector)); obj (finding object).
    Outputs: CasePoint or None (a finding says why).
    """
    target_id, sel = (ref.case, ref.sel) if isinstance(ref, PointRef) else ref
    target = er.cases.get((life, target_id))
    if target is None or not target.ran or not target.rows:
        msg = f"case '{target_id}' has no results in {life}; it cannot give a point."
        er.findings.append(Finding("S4", Severity.ERROR, obj, msg))
        return None
    if sel.pick is not None:
        point, fallback = pick_point(target.points, target.rows, sel.pick)
        if fallback and point is not None:
            side = "hot" if sel.pick.value == "MIN_HOT_MARGIN" else "cold"
            msg = (
                f"{life}: no node of case '{target_id}' has an applicable {side} limit; the "
                f"pick uses the {'highest maximum' if side == 'hot' else 'lowest minimum'}."
            )
            er.findings.append(Finding(PICK_RULE, Severity.INFO, obj, msg))
        return point
    if sel.where is None:
        return None
    finding, point = where_finding(obj, target_id, sel.where, target.points)
    known = static_points(er.setup.env, er.setup.study, target_id) is not None
    if finding is not None and not known:
        er.findings.append(finding)
    return point


def _points(er: EnvRun, case: Case, life: str, sources: list[CasePoint]) -> list[CasePoint] | None:
    """Points of a case in one life.

    Inputs: er; case; life (word); sources (list, filled with the ``at`` points).
    Outputs: list[CasePoint] | None (cannot run).
    """
    env, study = er.setup.env, er.setup.study
    obj = f"{env.source}:cases[{case.id}].at"
    if case.kind is not CaseKind.TRANSIENT and not case.at:
        return grid_points(env, study, case)
    for ref in case.at:
        point = resolve_ref(er, life, ref, obj)
        if point is None:
            return None
        sources.append(point)
    if case.kind is CaseKind.TRANSIENT:
        return [transient_point(env, case, study, sources[0] if sources else None)]
    return at_points(case, study, sources)


def _start(
    er: EnvRun, case: Case, life: str, coating: Coating, state: CaseState
) -> tuple[bool, FloatArray | None]:
    """Start of a transient for one coating. Outputs: (available, start or None = steady)."""
    names = er.asm.names
    start = case.start
    if start.kind is StartKind.UNIFORM and start.uniform_k is not None:
        return True, uniform_start(names, start.uniform_k)
    if start.kind is StartKind.STATE_FILE:
        sfile = er.states.get(case.id)
        if sfile is None:
            return False, None
        return True, start_vector(sfile, coating.id, names, start, DEFAULT_START_K)
    if start.kind is StartKind.END_OF_AT and case.at:
        target = er.cases.get((life, case.at[0].case))
        src = state.sources[0] if state.sources else None
        if target is None or src is None:
            return False, None
        sol = target.sols.get((src.name, coating.id))
        if sol is None or sol.error is not None or not sol.branches:
            return False, None
        return True, final_temps(sol)
    return True, None


def _kind(case: Case, steady_only: bool) -> SolveKind:
    """Solve kind of a case. Inputs: case; steady_only. Outputs: SolveKind."""
    if case.kind is CaseKind.STEADY_SWEEP or steady_only:
        return SolveKind.STEADY
    if case.kind is CaseKind.CYCLIC_SWEEP:
        return SolveKind.CYCLIC
    return SolveKind.TRANSIENT


@dataclass(slots=True)
class _Pending:
    """Tasks of one level and where their outcomes go."""

    batches: list[list[SolveTask]] = field(default_factory=list)
    keys: dict[int, tuple[EnvRun, str, str, CasePoint, Coating]] = field(default_factory=dict)


def _prepare(er: EnvRun, index: int, case: Case, options: RunOptions, pending: _Pending) -> None:
    """Points and tasks of one case in every life.

    Inputs: er; index (int): position of the environment in the executor's setups; case;
        options; pending (filled). Outputs: None.
    """
    study = er.setup.study
    kind = _kind(case, options.steady_only)
    union: dict[str, tuple[CasePoint, list[tuple[Life, CasePoint]]]] = {}
    for life in options.lives:
        word = life_word(life)
        state = CaseState(case)
        er.cases[(word, case.id)] = state
        points = _points(er, case, word, state.sources)
        if points is None:
            continue
        state.points, state.ran = points, True
        for point in points:
            union.setdefault(point.name, (point, []))[1].append((life, point))
    t_end = 0.0
    frame: tuple[str, int | None] | None = None
    for first, per_life in union.values():
        batch: list[SolveTask] = []
        for life, point in per_life:
            word = life_word(life)
            for coating in study.coatings:
                ok, start = (True, None)
                if kind is SolveKind.TRANSIENT:
                    ok, start = _start(er, case, word, coating, er.cases[(word, case.id)])
                    t_end = _duration(case, orbit_period_s(study.orbit.altitude_m))
                if not ok:
                    msg = f"{word}, {coating.id}: the start state is not available; solve 'at'."
                    obj = f"{er.setup.env.source}:cases[{case.id}].start"
                    er.findings.append(Finding("I1", Severity.ERROR, obj, msg))
                    continue
                tag = len(pending.keys)
                pending.keys[tag] = (er, word, case.id, point, coating)
                task = SolveTask(
                    tag, kind, index, point.cond, coating, life, study.numerics, start, t_end
                )
                batch.append(task)
                er.solves[kind.value] = er.solves.get(kind.value, 0) + 1
        if kind is SolveKind.STEADY:
            key = (first.cond.pose, first.cond.orientation)
            last = pending.batches[-1] if pending.batches else []
            same = frame == key and len(last) + len(batch) <= STEADY_BATCH
            if same and last and last[0].kind is SolveKind.STEADY:
                last += batch
            else:
                pending.batches.append(batch)
            frame = key
        else:
            pending.batches += [[task] for task in batch]


def _duration(case: Case, period_s: float) -> float:
    """Duration of a transient, s. Inputs: case; period_s. Outputs: float."""
    if case.duration_s is not None:
        return case.duration_s
    if case.duration_orbits is not None:
        return case.duration_orbits * period_s
    raise ValueError(f"case '{case.id}' states no duration; add duration_h or duration_orbits.")


def _attach(pending: _Pending, outcomes: dict[int, Outcome]) -> None:
    """Store every outcome as a PointSolution. Outputs: None."""
    for tag, (er, word, case_id, point, coating) in pending.keys.items():
        out = outcomes[tag]
        plan = out.plan if out.plan is not None else er.asm.plan(point.cond)
        er.cases[(word, case_id)].sols[(point.name, coating.id)] = PointSolution(
            point, coating.id, out.branches, out.series, out.error, plan, out.e3,
            er.setup.study.orbit.altitude_m,
        )  # fmt: skip


def _finish(er: EnvRun, case: Case, word: str, steady_only: bool) -> None:
    """Rows, time-chart points and E findings of one case and life. Outputs: None."""
    state = er.cases[(word, case.id)]
    if not state.ran:
        return
    setup = er.setup
    coatings = [c.id for c in setup.study.coatings]
    ctx = RowContext(
        setup.env.name, word, case, er.asm.names, er.asm.outputs,
        {n.id: n.limits for n in setup.graph.nodes}, steady_only,
    )  # fmt: skip
    state.rows = case_rows(ctx, coatings, state.points, state.sols)
    sols = [state.sols[k] for k in state.sols]
    er.findings += e_findings(
        setup.env, word, case, sols, er.asm.names, er.asm.outputs, setup.graph, setup.study
    )
    if case.kind is CaseKind.TRANSIENT:
        state.chart_points = [p.name for p in state.points] if not steady_only else []
        return
    if steady_only:
        return
    for i, sel in enumerate(case.time_charts):
        obj = f"{setup.env.source}:cases[{case.id}].time_charts[{i}]"
        point = resolve_ref(er, word, (case.id, sel), obj)
        if point is not None and point.name not in state.chart_points:
            state.chart_points.append(point.name)


def env_levels(er: EnvRun) -> list[list[Case]]:
    """Dependency levels of an environment's selected cases. Outputs: list[list[Case]]."""
    return dependency_levels(er.setup.env, er.selected)


def solve_all(envs: Sequence[EnvRun], options: RunOptions, executor: Executor) -> None:
    """Solve every selected case of every environment and life (see module notes).

    Inputs: envs (Sequence[EnvRun]); options; executor: built with the setups of ``envs``
        in this order. Outputs: None (fills the EnvRuns).
    """
    levels = [env_levels(er) for er in envs]
    depth = max((len(lv) for lv in levels), default=0)
    for k in range(depth):
        pending = _Pending()
        work: list[tuple[EnvRun, Case]] = []
        for index, (er, lv) in enumerate(zip(envs, levels, strict=True)):
            for case in lv[k] if k < len(lv) else []:
                _prepare(er, index, case, options, pending)
                work.append((er, case))
        _attach(pending, executor.run(pending.batches))
        for er, case in work:
            for life in options.lives:
                _finish(er, case, life_word(life), options.steady_only)
