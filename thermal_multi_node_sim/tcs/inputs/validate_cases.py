"""Static rules of a case file, alone and against the graph, environments, study and configs.

Non-obvious behaviour:
    - Rules that read a point (attitude or orientation by environment kind, the duty and
      schedule pair, the same point of ``until_settled``, the environment of ``end_of``)
      work on the cases after ``resolve_cases``, so a transient is checked with what it
      takes by ``like``. Rules on written values (names, ranges) work on the case as
      written, so a value taken by ``like`` is reported once, on its own case.
    - A transient without ``like`` must write every point field. A transient with
      ``until_settled`` writes none (its point is that of ``like`` and of the reference);
      a set-duration transient with ``like`` may write any but ``environment``.
    - A cycle of references (``start.end_of``, ``until_settled.reference``) is reported
      once, on the case with the smallest id of the cycle, naming every case of it.
    - A ``max_orbits`` below ``transient.settle_confirm_orbits`` of the configs can never
      settle; it is S5.
    - A bound needs the three flux sets of its side; a study without a flux set of that
      side is S4.

Functions: validate_cases.

Satisfies: spec 3.1, 3.3, 4.1, 5.1, rules S3, S4, S5, S6 (thermal tool redesign).
"""

from collections.abc import Sequence

from ..settings import Configs
from ..types import Finding, Side
from .case_schema import (
    POINT_FIELDS,
    CaseDef,
    CaseFile,
    CaseKind,
    StartKind,
    orientation_index,
    references,
    resolve_cases,
    same_point,
)
from .env_schema import AttitudeKind, Environment
from .graph_schema import Graph
from .study_schema import ScheduleKind, Study
from .validate_common import ABSOLUTE_ZERO_K, OFF_MODE, Out, check_id, check_unique
from .validate_graph import check_tags

BETA_LIMIT_DEG = 90.0
BOUND_SIDES = {CaseKind.BOUND_HOT: Side.HIGH, CaseKind.BOUND_COLD: Side.LOW}


def _path(case: CaseDef) -> str:
    """Object path of a case. Inputs: case (CaseDef). Outputs: str."""
    return f"cases[{case.id}]"


def _written_point(case: CaseDef) -> list[str]:
    """Point fields a case writes itself. Inputs: case (CaseDef). Outputs: list[str]."""
    values = (
        case.environment, case.pose, case.attitude, case.orientation, case.beta_deg,
        case.flux, case.schedule, case.duty, case.life,
    )  # fmt: skip
    return [name for name, value in zip(POINT_FIELDS, values, strict=True) if value is not None]


def _check_ids(out: Out, cases: tuple[CaseDef, ...]) -> None:
    """S3: case ids follow the id pattern and are unique. Inputs: out; cases. Outputs: None."""
    for case in cases:
        check_id(out, _path(case), case.id, "case id")
    check_unique(out, [(case.id, _path(case)) for case in cases], "case id")


def _check_beta(out: Out, path: str, values: tuple[float, ...]) -> None:
    """S5: every beta within -90 to 90 deg. Inputs: out; path; values. Outputs: None."""
    if any(not -BETA_LIMIT_DEG <= beta <= BETA_LIMIT_DEG for beta in values):
        out.add("S5", path, "beta must be in [-90, 90] deg.")


def _check_ranges(out: Out, case: CaseDef, configs: Configs) -> None:
    """S5 of the values a case writes.

    Inputs: out (Out); case (CaseDef): as written; configs (Configs). Outputs: None.
    """
    path = _path(case)
    if case.beta_deg is not None:
        _check_beta(out, f"{path}.beta_deg", (case.beta_deg,))
    search = case.beta_search_deg
    if search is not None:
        _check_beta(out, f"{path}.beta_search_deg", search)
        if not search:
            out.add("S5", f"{path}.beta_search_deg", "beta_search_deg is empty; list a beta.")
        elif len(set(search)) != len(search):
            out.add("S5", f"{path}.beta_search_deg", "a beta is listed twice; list it once.")
    if case.duty is not None and not 0.0 <= case.duty <= 1.0:
        out.add("S5", f"{path}.duty", "duty must be in [0, 1].")
    if case.orientation is not None and orientation_index(case.orientation) is None:
        out.add(
            "S5",
            f"{path}.orientation",
            "x and z point along the same LVLH axis; make them perpendicular.",
        )
    if case.duration_s is not None and case.duration_s <= 0.0:
        out.add("S5", f"{path}.duration_h", "duration_h must be above 0.")
    if case.duration_orbits is not None and case.duration_orbits < 1:
        out.add("S5", f"{path}.duration_orbits", "duration_orbits must be 1 or more.")
    _check_settle_range(out, case, configs)
    start = case.start
    if start is not None:
        for name, value in (("uniform_c", start.uniform_k), ("default_c", start.default_k)):
            if value is not None and value <= ABSOLUTE_ZERO_K:
                out.add("S5", f"{path}.start.{name}", f"{name} must be above -273.15 C.")


def _check_settle_range(out: Out, case: CaseDef, configs: Configs) -> None:
    """S5 of ``until_settled.max_orbits``. Inputs: out; case; configs. Outputs: None."""
    settle = case.until_settled
    if settle is None or settle.max_orbits is None:
        return
    path = f"{_path(case)}.until_settled.max_orbits"
    confirm = configs.transient.settle_confirm_orbits
    if settle.max_orbits < 1:
        out.add("S5", path, "max_orbits must be 1 or more.")
    elif settle.max_orbits < confirm:
        out.add(
            "S5",
            path,
            f"max_orbits {settle.max_orbits} is below settle_confirm_orbits {confirm} of "
            "the configs, so the case can never settle; raise it.",
        )


def _check_place(
    out: Out, case: CaseDef, point: CaseDef, graph: Graph, envs: dict[str, Environment]
) -> None:
    """S4 of environment, pose, attitude and orientation.

    Inputs: out (Out); case (CaseDef): as written; point (CaseDef): resolved;
        graph (Graph); envs (dict[str, Environment]): by name. Outputs: None.
    """
    path = _path(case)
    if case.environment is not None and case.environment not in envs:
        out.add(
            "S4",
            f"{path}.environment",
            f"environment '{case.environment}' is not loaded; correct the name.",
        )
    env = envs.get(point.environment) if point.environment is not None else None
    if case.pose is not None:
        if case.pose not in graph.poses:
            out.add("S4", f"{path}.pose", f"pose '{case.pose}' is not in '{graph.source}'.")
        elif env is not None and env.poses is not None and case.pose not in env.poses:
            out.add(
                "S4",
                f"{path}.pose",
                f"pose '{case.pose}' cannot occur in '{env.name}' (poses: {', '.join(env.poses)}).",
            )
    if env is None:
        return
    if env.attitude.kind is AttitudeKind.STATION:
        if case.orientation is not None:
            out.add(
                "S4",
                f"{path}.orientation",
                f"'{env.name}' is a station environment; name an 'attitude', not an orientation.",
            )
        if point.attitude is None:
            out.add("S4", path, f"'{env.name}' is a station environment; add 'attitude'.")
    else:
        if case.attitude is not None:
            out.add(
                "S4",
                f"{path}.attitude",
                f"'{env.name}' is a free environment; write an 'orientation', not a "
                "station attitude.",
            )
        if point.orientation is None:
            out.add("S4", path, f"'{env.name}' is a free environment; add 'orientation'.")


def _check_study(out: Out, case: CaseDef, point: CaseDef, graph: Graph, study: Study) -> None:
    """S4 of mode, flux set and schedule; S5 of the duty and schedule pair.

    Inputs: out (Out); case (CaseDef): as written; point (CaseDef): resolved;
        graph (Graph); study (Study). Outputs: None.
    """
    path = _path(case)
    modes = {mode for row in graph.power for mode in row.w} | {OFF_MODE}
    if case.mode is not None and case.mode not in modes:
        out.add(
            "S4",
            f"{path}.mode",
            f"mode '{case.mode}' is in no power row of '{graph.source}' and is not 'off'.",
        )
    if case.flux is not None and case.flux not in study.flux_sets:
        out.add("S4", f"{path}.flux", f"flux set '{case.flux}' is not in '{study.source}'.")
    if case.schedule is not None and case.schedule not in study.schedules:
        out.add("S4", f"{path}.schedule", f"schedule '{case.schedule}' is not in '{study.source}'.")
    side = BOUND_SIDES.get(case.kind)
    if side is not None and not any(f.side is side for f in study.flux_sets.values()):
        out.add(
            "S4",
            path,
            f"'{study.source}' has no flux set of side '{side.value.lower()}' for this bound.",
        )
    schedule = study.schedules.get(point.schedule) if point.schedule is not None else None
    if point.duty is not None and schedule is not None:
        if schedule.kind is not ScheduleKind.NOON_WINDOW:
            out.add(
                "S5",
                f"{path}.duty",
                f"schedule '{schedule.id}' is constant and takes no duty; remove 'duty'.",
            )


def _check_like(out: Out, case: CaseDef, by_id: dict[str, CaseDef]) -> None:
    """S4 of ``like`` and of the point fields a transient writes.

    Inputs: out (Out); case (CaseDef): as written; by_id (dict[str, CaseDef]): written
        cases. Outputs: None.
    """
    if case.kind is not CaseKind.TRANSIENT:
        return
    path = _path(case)
    written = _written_point(case)
    if case.like is not None:
        target = by_id.get(case.like)
        if target is None:
            out.add("S4", f"{path}.like", f"case '{case.like}' is not in this file.")
        elif target.kind is not CaseKind.ORBIT:
            out.add("S4", f"{path}.like", f"case '{case.like}' is not an 'orbit' case; name one.")
    if case.until_settled is not None and written:
        out.add(
            "S4",
            path,
            "an 'until_settled' transient takes its point from 'like' and writes no point "
            f"field; remove {', '.join(written)}.",
        )
    elif case.like is not None and case.environment is not None:
        out.add(
            "S4",
            f"{path}.environment",
            "a transient with 'like' takes the environment of its 'like' case; remove it.",
        )
    if case.like is None:
        needed = ("environment", "pose", "beta_deg", "flux", "schedule", "life")
        missing = [name for name in needed if name not in written]
        if missing:
            out.add(
                "S4",
                path,
                f"a transient without 'like' writes every point field; add {', '.join(missing)}.",
            )


def _check_refs(out: Out, case: CaseDef, point: CaseDef, resolved: dict[str, CaseDef]) -> None:
    """S4 of ``start.end_of`` and ``until_settled.reference``.

    Inputs: out (Out); case (CaseDef): as written; point (CaseDef): resolved;
        resolved (dict[str, CaseDef]): resolved cases by id. Outputs: None.
    """
    path = _path(case)
    start = case.start
    if start is not None and start.kind is StartKind.END_OF and start.end_of is not None:
        target = resolved.get(start.end_of)
        if target is None:
            out.add("S4", f"{path}.start.end_of", f"case '{start.end_of}' is not in this file.")
        elif target.kind not in (CaseKind.ORBIT, CaseKind.TRANSIENT):
            out.add(
                "S4",
                f"{path}.start.end_of",
                f"case '{start.end_of}' is a bound; start from an 'orbit' or 'transient' case.",
            )
        elif point.environment is not None and target.environment != point.environment:
            out.add(
                "S4",
                f"{path}.start.end_of",
                f"case '{start.end_of}' is in environment '{target.environment}', not "
                f"'{point.environment}'; use a 'state_file' start across environments.",
            )
    settle = case.until_settled
    if settle is not None:
        ref = resolved.get(settle.reference)
        at = f"{path}.until_settled.reference"
        if ref is None:
            out.add("S4", at, f"case '{settle.reference}' is not in this file.")
        elif ref.kind is not CaseKind.ORBIT:
            out.add("S4", at, f"case '{settle.reference}' is not an 'orbit' case.")
        elif not same_point(point, ref):
            out.add(
                "S4",
                at,
                f"case '{settle.reference}' has another point; the reference must have "
                "the same environment, pose, attitude or orientation, beta, flux set, "
                "schedule, duty and life.",
            )


def _check_cycles(out: Out, cases: tuple[CaseDef, ...]) -> None:
    """S4: no cycle of references (``start.end_of``, ``until_settled.reference``).

    Inputs: out (Out); cases (tuple[CaseDef, ...]). Outputs: None.
    Notes: depth-first search from each case in id order; a reference back onto the
    current path closes a cycle. A cycle is reported once, keyed by the sorted set of its
    ids, on its smallest id. References to cases that do not exist are skipped here.
    """
    graph = {case.id: references(case) for case in cases}
    state: dict[str, bool] = {}
    path: list[str] = []
    reported: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        """Depth-first visit. Inputs: node (str). Outputs: None."""
        state[node] = True
        path.append(node)
        for ref in graph[node]:
            if ref not in graph:
                continue
            if state.get(ref) is True:
                cycle = tuple(sorted(path[path.index(ref) :]))
                if cycle not in reported:
                    reported.add(cycle)
                    out.add(
                        "S4",
                        f"cases[{cycle[0]}]",
                        f"the references of cases {', '.join(cycle)} form a cycle; break it.",
                    )
            elif ref not in state:
                visit(ref)
        path.pop()
        state[node] = False

    for node in sorted(graph):
        if node not in state:
            visit(node)


def validate_cases(
    case_file: CaseFile,
    graph: Graph,
    environments: Sequence[Environment],
    study: Study,
    configs: Configs,
) -> list[Finding]:
    """Static rules of a case file.

    Inputs: case_file (CaseFile); graph (Graph); environments (Sequence[Environment]): the
        loaded environments the cases may name; study (Study); configs (Configs).
    Outputs: list[Finding] of rules S3, S4, S5 and S6, ids prefixed by the file name.
    """
    out = Out(case_file.source.name)
    cases = case_file.cases
    envs = {env.name: env for env in environments}
    by_id = {case.id: case for case in cases}
    points = resolve_cases(case_file)
    resolved = {point.id: point for point in points}
    _check_ids(out, cases)
    for case, point in zip(cases, points, strict=True):
        _check_ranges(out, case, configs)
        _check_place(out, case, point, graph, envs)
        _check_study(out, case, point, graph, study)
        _check_like(out, case, by_id)
        _check_refs(out, case, point, resolved)
    _check_cycles(out, cases)
    check_tags(out, [(_path(case), case.prov.tag, False) for case in cases])
    return out.findings
