"""Points of a case: conditions, grids, inheritance through ``at``, ``where`` matching,
dependency levels and the ``--quick`` reduction (spec 5.7; notes R1, R4, R23).

A point is one combination of orientation, beta and duty together with the conditions
it is solved under (pose, attitude or orientation, flux set, schedule, effective duty).

Non-obvious behaviour:
    - Inheritance (R4). A case that names a ``schedule`` takes its own ``duty`` (first
      value of a single-valued list, every value of a grid) or else the ``duty`` of that
      schedule in ``study.json`` (None for a ``constant`` schedule). Only a case that
      names no schedule inherits schedule AND duty from its ``at`` point. Pose, attitude,
      orientation, flux set and beta are inherited unless the case states them.
    - A ``cyclic_sweep`` with ``at`` gets one point per ``at`` point, crossed with any
      orientation, beta or duty list the case states itself; duplicates (two picks of
      the same point) are kept once, first first.
    - Point names (R23, ``tables.point_name``): a grid case names the orientation in a
      free environment, always the beta, and the duty when the case lists ``duty``. A
      cyclic case with ``at`` names the orientation in a free environment, the beta,
      and the duty when it lists one or the source point carries a duty column. A
      transient is ``run``.
    - Table columns: ``duty`` is the value of the duty axis (None when no point of the
      case varies duty); a transient fills orientation, beta and duty with the
      conditions it runs at.
    - ``where`` matches every stated field against the point's conditions (beta within
      1e-9 deg, duty within 1e-9, orientation exactly); duty compares the effective duty,
      so ``{"duty": 0.5}`` matches a point of a case that inherits duty 0.5.
    - ``--quick`` (R1) keeps the first, middle and last value of every ``beta_deg`` and
      ``duty`` list, plus every value a ``where`` of this environment names for that case
      (so a named point never disappears).

Classes: Conditions, CasePoint. Functions: grid_points, at_points, transient_point,
matches, dependency_levels, needed_cases, static_points, reduce_values, quick_env.

Satisfies: spec 5.7 (points and grids, at, where), notes R1, R4, R23.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ..inputs.env_schema import AttitudeKind, Case, CaseKind, Environment, PointWhere
from ..inputs.study_schema import ScheduleKind, Study
from ..report.tables import RUN_POINT, point_name
from ..types import Attitude

ORIENTATIONS: int = 24
MATCH_TOL: float = 1e-9


@dataclass(slots=True, frozen=True)
class Conditions:
    """What a point is solved under.

    Inputs: pose (str); attitude (Attitude | None): station environments;
        orientation (int | None): free environments; flux (str); schedule (str);
        beta_deg (float); duty (float | None): effective duty of a ``noon_window``
        schedule, None for a ``constant`` schedule.
    """

    pose: str
    attitude: Attitude | None
    orientation: int | None
    flux: str
    schedule: str
    beta_deg: float
    duty: float | None


@dataclass(slots=True, frozen=True)
class CasePoint:
    """One point of a case.

    Inputs: name (str): R23 point name; orientation (int | None), beta_deg
        (float | None), duty (float | None): the table columns; cond (Conditions).
    """

    name: str
    orientation: int | None
    beta_deg: float | None
    duty: float | None
    cond: Conditions


def is_free(env: Environment) -> bool:
    """True for a ``free`` environment. Inputs: env. Outputs: bool."""
    return env.attitude.kind is AttitudeKind.FREE


def schedule_duty(study: Study, schedule: str) -> float | None:
    """Duty of a schedule in ``study.json``: its ``duty`` for a noon window, else None.

    Inputs: study; schedule (str). Outputs: float | None.
    """
    sched = study.schedules.get(schedule)
    if sched is None or sched.kind is not ScheduleKind.NOON_WINDOW:
        return None
    return sched.duty if sched.duty is not None else 0.0


def _need(value: str | None, what: str, case: Case) -> str:
    """A stated value or ValueError. Inputs: value; what; case. Outputs: str."""
    if value is None:
        raise ValueError(f"case '{case.id}' states no {what} and inherits none; add it.")
    return value


def grid_points(env: Environment, study: Study, case: Case) -> list[CasePoint]:
    """Points of a sweep case without ``at``, in grid order (orientation, beta, duty).

    Inputs: env; study; case (a sweep without ``at``). Outputs: list[CasePoint].
    Notes: raises ValueError when the case lacks a pose, flux set, schedule, attitude
    (station) or beta (rule S4 reports these first).
    """
    free = is_free(env)
    pose = _need(case.pose, "pose", case)
    flux = _need(case.flux, "flux set", case)
    schedule = _need(case.schedule, "schedule", case)
    if not case.beta_deg:
        raise ValueError(f"case '{case.id}' states no beta_deg; add it.")
    if not free and case.attitude is None:
        raise ValueError(f"case '{case.id}' states no attitude; add it.")
    orients: Sequence[int | None] = (
        (case.orientations or tuple(range(ORIENTATIONS))) if free else (None,)
    )
    duty_axis = bool(case.duty)
    duties: Sequence[float | None] = case.duty if duty_axis else (schedule_duty(study, schedule),)
    out: list[CasePoint] = []
    for orient, beta, duty in itertools.product(orients, case.beta_deg, duties):
        cond = Conditions(pose, None if free else case.attitude, orient, flux, schedule, beta, duty)
        col_duty = duty if duty_axis else None
        name = point_name(orient, beta, col_duty)
        out.append(CasePoint(name, orient, beta, col_duty, cond))
    return out


def _inherit(case: Case, study: Study, src: Conditions) -> list[tuple[Conditions, bool]]:
    """Conditions of a case at one source point (R4), crossed with its own lists.

    Inputs: case; study; src (Conditions of the ``at`` point).
    Outputs: list of (Conditions, the case states its own duty list).
    """
    schedule = case.schedule if case.schedule is not None else src.schedule
    if case.duty:
        duties: Sequence[float | None] = case.duty
    elif case.schedule is not None:
        duties = (schedule_duty(study, case.schedule),)
    else:
        duties = (src.duty,)
    orients: Sequence[int | None] = case.orientations or (src.orientation,)
    betas: Sequence[float] = case.beta_deg or (src.beta_deg,)
    out: list[tuple[Conditions, bool]] = []
    for orient, beta, duty in itertools.product(orients, betas, duties):
        cond = Conditions(
            case.pose if case.pose is not None else src.pose,
            case.attitude if case.attitude is not None else src.attitude,
            orient,
            case.flux if case.flux is not None else src.flux,
            schedule,
            beta,
            duty,
        )
        out.append((cond, bool(case.duty)))
    return out


def at_points(case: Case, study: Study, sources: Sequence[CasePoint]) -> list[CasePoint]:
    """Points of a cyclic sweep with ``at``.

    Inputs: case; study; sources (Sequence[CasePoint]): the resolved ``at`` points in
        ``at`` order. Outputs: list[CasePoint], duplicates removed.
    """
    out: list[CasePoint] = []
    seen: set[str] = set()
    for src in sources:
        for cond, own_duty in _inherit(case, study, src.cond):
            duty_col = cond.duty if (own_duty or src.duty is not None) else None
            name = point_name(cond.orientation, cond.beta_deg, duty_col)
            if name not in seen:
                seen.add(name)
                out.append(CasePoint(name, cond.orientation, cond.beta_deg, duty_col, cond))
    return out


def transient_point(
    env: Environment, case: Case, study: Study, source: CasePoint | None
) -> CasePoint:
    """The single point of a transient.

    Inputs: env; case (a transient); study; source (CasePoint | None): its ``at`` point.
    Outputs: CasePoint named ``run``.
    Notes: without ``at`` the case must state pose, flux set, schedule, one beta and, in
    a station environment, the attitude (a free environment without ``orientations``
    runs at orientation 0); raises ValueError otherwise.
    """
    if source is not None:
        cond = _inherit(case, study, source.cond)[0][0]
    else:
        schedule = _need(case.schedule, "schedule", case)
        if not case.beta_deg:
            raise ValueError(f"case '{case.id}' states no beta_deg and has no 'at'; add one.")
        free = is_free(env)
        if not free and case.attitude is None:
            raise ValueError(f"case '{case.id}' states no attitude; add it.")
        duty = case.duty[0] if case.duty else schedule_duty(study, schedule)
        cond = Conditions(
            _need(case.pose, "pose", case),
            None if free else case.attitude,
            (case.orientations[0] if case.orientations else 0) if free else None,
            _need(case.flux, "flux set", case),
            schedule,
            case.beta_deg[0],
            duty,
        )
    return CasePoint(RUN_POINT, cond.orientation, cond.beta_deg, cond.duty, cond)


def matches(point: CasePoint, where: PointWhere) -> bool:
    """True when a point has every value a ``where`` states.

    Inputs: point (CasePoint); where (PointWhere). Outputs: bool.
    """
    cond = point.cond
    if where.beta_deg is not None and abs(cond.beta_deg - where.beta_deg) > MATCH_TOL:
        return False
    if where.duty is not None and (cond.duty is None or abs(cond.duty - where.duty) > MATCH_TOL):
        return False
    return where.orientation is None or cond.orientation == where.orientation


def dependency_levels(env: Environment, selected: Sequence[str]) -> list[list[Case]]:
    """Selected cases grouped by depth in the ``at`` graph, file order inside a level.

    Inputs: env; selected (Sequence[str]): case ids (already closed under ``at``).
    Outputs: list of levels; level 0 has no ``at``. A loop (rule S4) raises ValueError.
    """
    by_id = {case.id: case for case in env.cases}
    depth: dict[str, int] = {}

    def level(case_id: str, chain: tuple[str, ...]) -> int:
        """Depth of one case. Inputs: case_id; chain (ids on the path). Outputs: int."""
        if case_id in chain:
            raise ValueError(f"the 'at' chain of case '{case_id}' loops; break the loop.")
        if case_id not in depth:
            refs = by_id[case_id].at
            deps = [level(ref.case, (*chain, case_id)) for ref in refs if ref.case in by_id]
            depth[case_id] = 1 + max(deps) if deps else 0
        return depth[case_id]

    for case_id in selected:
        level(case_id, ())
    out: list[list[Case]] = [[] for _ in range(1 + max(depth.values(), default=-1))]
    for case in env.cases:
        if case.id in selected:
            out[depth[case.id]].append(case)
    return out


def needed_cases(env: Environment, only: Sequence[str] | None) -> list[str]:
    """The named cases and every case they depend on through ``at``, in file order.

    Inputs: env; only (Sequence[str] | None): None selects every case.
    Outputs: list[str]; a name that is not a case of the environment is left out.
    """
    by_id = {case.id: case for case in env.cases}
    if only is None:
        return list(by_id)
    keep: set[str] = set()
    stack = [name for name in only if name in by_id]
    while stack:
        name = stack.pop()
        if name not in keep:
            keep.add(name)
            stack.extend(ref.case for ref in by_id[name].at if ref.case in by_id)
    return [case.id for case in env.cases if case.id in keep]


def static_points(env: Environment, study: Study, case_id: str) -> list[CasePoint] | None:
    """Points of a case when they do not depend on results (no ``pick`` on the way).

    Inputs: env; study; case_id. Outputs: list[CasePoint] | None (None when a ``pick``
    decides the points, or the inputs are incomplete).
    """
    by_id = {case.id: case for case in env.cases}
    case = by_id.get(case_id)
    if case is None:
        return None
    try:
        if case.kind is not CaseKind.TRANSIENT and not case.at:
            return grid_points(env, study, case)
        sources: list[CasePoint] = []
        for ref in case.at:
            if ref.sel.where is None or ref.case == case_id:
                return None
            targets = static_points(env, study, ref.case)
            if targets is None:
                return None
            found = [p for p in targets if matches(p, ref.sel.where)]
            if not found:
                return None
            sources.append(found[0])
        if case.kind is CaseKind.TRANSIENT:
            return [transient_point(env, case, study, sources[0] if sources else None)]
        return at_points(case, study, sources)
    except (ValueError, RecursionError):
        return None


def reduce_values(values: tuple[float, ...], keep: set[float]) -> tuple[float, ...]:
    """First, middle and last value of a list, plus values in ``keep`` (file order).

    Inputs: values (tuple[float, ...]); keep (set[float]). Outputs: tuple[float, ...].
    """
    if len(values) <= 3:
        return values
    picked = {0, len(values) // 2, len(values) - 1}
    return tuple(v for i, v in enumerate(values) if i in picked or v in keep)


def _named(env: Environment, case_id: str) -> tuple[set[float], set[float]]:
    """Betas and duties that a ``where`` of the environment names for a case.

    Inputs: env; case_id. Outputs: (betas, duties).
    """
    wheres: list[PointWhere] = []
    for case in env.cases:
        wheres += [r.sel.where for r in case.at if r.case == case_id and r.sel.where]
        if case.id == case_id:
            wheres += [sel.where for sel in case.time_charts if sel.where is not None]
    wheres += [r.sel.where for r in env.heatflow if r.case == case_id and r.sel.where]
    betas = {w.beta_deg for w in wheres if w.beta_deg is not None}
    duties = {w.duty for w in wheres if w.duty is not None}
    return betas, duties


def quick_env(env: Environment) -> Environment:
    """The environment with every ``beta_deg`` and ``duty`` list reduced (R1).

    Inputs: env. Outputs: Environment (a modified copy).
    """
    cases: list[Case] = []
    for case in env.cases:
        betas, duties = _named(env, case.id)
        cases.append(
            replace(
                case,
                beta_deg=reduce_values(case.beta_deg, betas),
                duty=reduce_values(case.duty, duties),
            )
        )
    return replace(env, cases=tuple(cases))
