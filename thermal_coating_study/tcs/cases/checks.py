"""Rules E1 to E7 after solving, and the point references the input rules cannot check
(spec 5.14; notes R3, R15, R24).

Point references (rule S4, run before solving). A ``where`` of an ``at`` entry, of a
``time_charts`` entry or of a ``heatflow`` entry must name a point of the grid of the
case it refers to: none is an ERROR; more than one is a WARN (the first point in grid
order is used; add ``duty`` or ``orientation`` to name one). Only cases whose points do
not depend on a ``pick`` can be checked before solving; the runner applies the same rule
(``where_finding``) when the points are known.

E rules (one finding per rule, case, life and coating, naming the count and the worst
point and node; the object is ``<environment file>:cases[<case>]``):
    - E1 ERROR: energy imbalance above 1e-3 (R24).
    - E2 ERROR: a repeating orbit that did not converge, a steady state with no
      self-consistent solution, or a solver failure (the point then has no rows).
    - E3 ERROR: absorbed plus lost differs from incident by more than 1e-9 per band.
    - E4 ERROR: a solved temperature outside 3 K to 1000 K.
    - E5 INFO: a node with coated surfaces whose minimum is below the coating's
      ``min_temp_c``.
    - E6 WARN: time mean of a repeating orbit more than 3 K from the steady value (the
      nearest branch) on some node.
    - E7 INFO: a node's largest rate above its ``max_rate_c_per_min``.

Classes: Issue. Functions: point_reference_findings, where_finding, e_findings.

Satisfies: spec 5.14 rules S4 (cases named by other cases, their points), E1 to E7.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..inputs.env_schema import Case, Environment, PointWhere
from ..inputs.graph_schema import Graph
from ..inputs.study_schema import Study
from ..types import Finding, Severity
from .points import CasePoint, matches, static_points
from .results import PointSolution

E1_REL: float = 1e-3
E3_REL: float = 1e-9
E4_MIN_K: float = 3.0
E4_MAX_K: float = 1000.0
E6_K: float = 3.0


def _where_text(where: PointWhere) -> str:
    """A ``where`` in words. Inputs: where. Outputs: str."""
    parts = [
        f"{k} {v:g}"
        for k, v in (("beta_deg", where.beta_deg), ("duty", where.duty))
        if v is not None
    ]
    if where.orientation is not None:
        parts.append(f"orientation {where.orientation}")
    return ", ".join(parts) if parts else "(nothing)"


def where_finding(
    obj: str, target: str, where: PointWhere, points: Sequence[CasePoint]
) -> tuple[Finding | None, CasePoint | None]:
    """Rule S4 of one ``where`` against known points.

    Inputs: obj (str): finding object; target (str): case id; where; points (grid order).
    Outputs: (finding or None, matched point or None).
    """
    found = [p for p in points if matches(p, where)]
    text = _where_text(where)
    if not found:
        msg = f"'{text}' is no point of case '{target}'; name a point of its grid."
        return Finding("S4", Severity.ERROR, obj, msg), None
    if len(found) > 1:
        msg = (
            f"'{text}' names {len(found)} points of case '{target}'; the first "
            f"({found[0].name}) is used. Add duty or orientation to name one."
        )
        return Finding("S4", Severity.WARN, obj, msg), found[0]
    return None, found[0]


def point_reference_findings(env: Environment, study: Study) -> list[Finding]:
    """Rule S4 of every ``where`` whose target points are known before solving.

    Inputs: env; study. Outputs: list[Finding].
    """
    out: list[Finding] = []
    refs: list[tuple[str, str, PointWhere]] = []
    for case in env.cases:
        for i, ref in enumerate(case.at):
            if ref.sel.where is not None:
                refs.append((f"cases[{case.id}].at[{i}].where", ref.case, ref.sel.where))
        for i, sel in enumerate(case.time_charts):
            if sel.where is not None:
                refs.append((f"cases[{case.id}].time_charts[{i}]", case.id, sel.where))
    for i, hf in enumerate(env.heatflow):
        if hf.sel.where is not None:
            refs.append((f"heatflow[{i}].where", hf.case, hf.sel.where))
    for path, target, where in refs:
        points = static_points(env, study, target)
        if points is not None:
            finding, _ = where_finding(f"{env.source}:{path}", target, where, points)
            if finding is not None:
                out.append(finding)
    return out


@dataclass(slots=True)
class Issue:
    """Collected occurrences of one rule for one case, life and coating.

    Inputs: count (int); worst (float); point (str); node (str).
    """

    count: int
    worst: float
    point: str
    node: str


def _add(issues: dict[tuple[str, str], Issue], key: tuple[str, str], value: float,
         where: tuple[str, str]) -> None:  # fmt: skip
    """Record one occurrence, keeping the worst. Inputs: issues; key (rule, coating);
    value (larger is worse); where (point, node). Outputs: None.
    """
    issue = issues.get(key)
    if issue is None:
        issues[key] = Issue(1, value, where[0], where[1])
        return
    issue.count += 1
    if value > issue.worst:
        issue.worst, issue.point, issue.node = value, where[0], where[1]


def _coated_nodes(graph: Graph) -> set[str]:
    """Payload nodes with a surface that takes the coating. Outputs: set[str]."""
    return {n.id for n in graph.nodes if any(s.finish is None for s in n.surfaces)}


def _scan(
    sol: PointSolution, names: tuple[str, ...], outputs: tuple[int, ...], graph: Graph,
    study: Study, issues: dict[tuple[str, str], Issue],
) -> None:  # fmt: skip
    """Collect the E issues of one solution. Outputs: None (fills ``issues``)."""
    c, p = sol.coating, sol.point.name
    if sol.error is not None or not sol.branches:
        _add(issues, ("E2", c), 1.0, (p, sol.error or "no solution"))
        return
    if sol.e3 > E3_REL:
        _add(issues, ("E3", c), sol.e3, (p, "-"))
    series = sol.series
    for br in sol.branches:
        if not br.converged:
            _add(issues, ("E2", c), 1.0, (p, "steady state"))
        if br.imbalance > E1_REL and series is None:
            _add(issues, ("E1", c), br.imbalance, (p, "-"))
    temps = [br.temps_k for br in sol.branches]
    if series is not None:
        temps.append(series.temps_k.ravel())
        if series.imbalance > E1_REL:
            _add(issues, ("E1", c), series.imbalance, (p, "-"))
        if series.cycle_error_k is not None and not series.converged:
            _add(issues, ("E2", c), series.cycle_error_k, (p, "-"))
    low = min(float(np.min(t)) for t in temps)
    high = max(float(np.max(t)) for t in temps)
    if low < E4_MIN_K or high > E4_MAX_K:
        _add(issues, ("E4", c), max(E4_MIN_K - low, high - E4_MAX_K), (p, "-"))
    coating = next((x for x in study.coatings if x.id == c), None)
    coated = _coated_nodes(graph)
    limits = {n.id: n.limits for n in graph.nodes}
    for i in outputs:
        name = names[i]
        t_min = (
            float(np.min(series.temps_k[:, i]))
            if series is not None
            else min(float(br.temps_k[i]) for br in sol.branches)
        )
        if coating is not None and coating.min_temp_k is not None and name in coated:
            if t_min < coating.min_temp_k:
                _add(issues, ("E5", c), coating.min_temp_k - t_min, (p, name))
        if series is None:
            continue
        lim = limits.get(name)
        if lim is not None and lim.max_rate_k_per_s is not None:
            rate = float(series.rate_k_per_min[i])
            if rate > lim.max_rate_k_per_s * 60.0:
                _add(issues, ("E7", c), rate, (p, name))
        if series.cycle_error_k is not None:
            gap = min(abs(float(series.t_mean_k[i]) - float(b.temps_k[i])) for b in sol.branches)
            if gap > E6_K:
                _add(issues, ("E6", c), gap, (p, name))


def _severity(rule: str) -> Severity:
    """Severity of an E rule. Inputs: rule (str). Outputs: Severity."""
    if rule in ("E5", "E7"):
        return Severity.INFO
    if rule == "E6":
        return Severity.WARN
    return Severity.ERROR


def _message(rule: str, life: str, coating: str, issue: Issue) -> str:
    """Sentence of one E finding. Inputs: rule; life; coating; issue. Outputs: str."""
    where = f"{life}, {coating}: {issue.count} occurrence(s); worst at {issue.point}"
    if rule == "E1":
        return f"{where}: energy imbalance {issue.worst:.2e}; report this as a tool error."
    if rule == "E2":
        return f"{where} ({issue.node}); raise cyclic_max_orbits or check switches."
    if rule == "E3":
        return f"{where}: bookkeeping error {issue.worst:.2e}; report this as a tool error."
    if rule == "E4":
        return f"{where}: temperature {issue.worst:.3g} K outside 3 K to 1000 K; check inputs."
    if rule == "E5":
        return f"{where}, node {issue.node}: {issue.worst:.1f} K below the coating min_temp_c."
    if rule == "E6":
        return (
            f"{where}, node {issue.node}: orbit mean {issue.worst:.2f} K from the steady "
            "value; check the time step."
        )
    return f"{where}, node {issue.node}: rate {issue.worst:.2f} C/min above max_rate_c_per_min."


def e_findings(
    env: Environment, life: str, case: Case, sols: Sequence[PointSolution],
    names: tuple[str, ...], outputs: tuple[int, ...], graph: Graph, study: Study,
) -> list[Finding]:  # fmt: skip
    """Rules E1 to E7 of one case and life (see module notes).

    Inputs: env; life; case; sols (every point and coating); names (network order);
        outputs (written node indices); graph; study. Outputs: list[Finding].
    """
    issues: dict[tuple[str, str], Issue] = {}
    for sol in sols:
        _scan(sol, names, outputs, graph, study, issues)
    obj = f"{env.source}:cases[{case.id}]"
    out: list[Finding] = []
    for rule in ("E1", "E2", "E3", "E4", "E5", "E6", "E7"):
        for coating in study.coatings:
            issue = issues.get((rule, coating.id))
            if issue is not None:
                message = _message(rule, life, coating.id, issue)
                out.append(Finding(rule, _severity(rule), obj, message))
    return out
