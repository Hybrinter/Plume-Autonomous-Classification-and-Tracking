"""Rows of the case tables, histories, end states and point picking (spec 5.7, 5.12;
notes R3, R14, R15, R23, R25, R32).

Non-obvious behaviour:
    - Row order (the writers do not sort): coating in study order, point in grid order,
      branch, node (payload nodes in graph order, then environment diffusion nodes).
      Boundary nodes and ``space`` are not written.
    - Steady rows: ``t_min_c = t_max_c = t_mean_c = t_steady_c``, no rate, no cycle error.
      Repeating-orbit rows: one row per steady branch with the same orbit values and the
      branch's ``t_steady_c``. Under ``--steady`` a repeating-orbit case is written like a
      steady case (its kind stays ``cyclic_sweep``). Transient rows: statistics over the
      run, ``t_steady_c`` the steady state of the run's own conditions, ``converged`` and
      ``cycle_error_k`` empty.
    - Limits and margins (R15): ``limits.applicable_limits`` of the node for the point's
      schedule; environment nodes have no limits.
    - Picks (R3): one point per case, environment and life: the smallest margin over
      every coating, node and branch with an applicable limit on that side; ties keep the
      first point in grid order. Without any such limit: the highest maximum (hot) or the
      lowest minimum (cold), and the caller adds an INFO finding.
    - A point whose solve failed has no rows (rule E2 reports it).

Classes: PointSolution, RowContext. Functions: solution_rows, case_rows, pick_point,
final_temps, history_of, end_label.

Satisfies: spec 5.7 (picks, which limit applies), 5.12, notes R3, R14, R15, R23, R25, R32.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..inputs.env_schema import Case, CaseKind, Pick
from ..inputs.graph_schema import Limits
from ..report.limits import applicable_limits, is_off_schedule, margins
from ..report.tables import CaseRow, History, HistoryRow
from ..types import ZERO_C_K, FloatArray, k_to_c
from .points import CasePoint
from .schedule import ModePlan, mode_at, sunlit_at
from .series import Series
from .steady import SteadyBranch


@dataclass(frozen=True, slots=True, eq=False)
class PointSolution:
    """Everything solved for one point and coating.

    Inputs: point (CasePoint); coating (str); branches (tuple[SteadyBranch, ...]);
        series (Series | None); error (str | None); plan (ModePlan); e3 (float);
        altitude_m (float).
    """

    point: CasePoint
    coating: str
    branches: tuple[SteadyBranch, ...]
    series: Series | None
    error: str | None
    plan: ModePlan
    e3: float
    altitude_m: float


@dataclass(frozen=True, slots=True, eq=False)
class RowContext:
    """What the rows of one case need besides the solutions.

    Inputs: environment, life (str); case (Case); names (tuple[str, ...]): network node
        order; outputs (tuple[int, ...]): indices of the written nodes; limits (dict[str,
        Limits | None]): payload node limits; steady_only (bool): ``--steady``.
    """

    environment: str
    life: str
    case: Case
    names: tuple[str, ...]
    outputs: tuple[int, ...]
    limits: dict[str, Limits | None]
    steady_only: bool


def _c(value_k: float | None) -> float | None:
    """Kelvin to deg C, None kept. Inputs: value_k. Outputs: float | None."""
    return None if value_k is None else k_to_c(value_k)


def _row(
    ctx: RowContext,
    sol: PointSolution,
    branch: int,
    node: int,
    stats: tuple[float, float, float, float | None, float | None],
    run: tuple[bool | None, float | None, float, float | None, float | None],
) -> CaseRow:
    """One table row.

    Inputs: ctx; sol; branch (int); node (int): network index; stats (t_min, t_max,
        t_mean, t_steady, rate) in kelvin and K/min; run (converged, cycle error,
        imbalance, q mount mean, q mount max).
    Outputs: CaseRow.
    """
    name = ctx.names[node]
    t_min, t_max, t_mean, t_steady, rate = stats
    applied = applicable_limits(ctx.limits.get(name), is_off_schedule(sol.point.cond.schedule))
    cold, hot = margins(t_min, t_max, applied)
    p = sol.point
    return CaseRow(
        environment=ctx.environment,
        life=ctx.life,
        case=ctx.case.id,
        kind=ctx.case.kind,
        schedule=p.cond.schedule,
        coating=sol.coating,
        point=p.name,
        orientation=p.orientation,
        beta_deg=p.beta_deg,
        duty=p.duty,
        duty_actual=sol.plan.duty_actual,
        branch=branch,
        node=name,
        t_min_c=k_to_c(t_min),
        t_max_c=k_to_c(t_max),
        t_mean_c=k_to_c(t_mean),
        t_steady_c=_c(t_steady),
        max_rate_c_per_min=rate,
        limit_cold_c=_c(applied.cold),
        limit_hot_c=_c(applied.hot),
        margin_cold_k=cold,
        margin_hot_k=hot,
        converged=run[0],
        cycle_error_k=run[1],
        energy_imbalance=run[2],
        q_mount_mean_w=run[3],
        q_mount_max_w=run[4],
    )


def solution_rows(ctx: RowContext, sol: PointSolution) -> list[CaseRow]:
    """Rows of one point and coating (see module notes).

    Inputs: ctx (RowContext); sol (PointSolution). Outputs: list[CaseRow].
    """
    if sol.error is not None or not sol.branches:
        return []
    out: list[CaseRow] = []
    series = sol.series
    transient = ctx.case.kind is CaseKind.TRANSIENT
    for b, br in enumerate(sol.branches):
        if transient and b > 0:
            break
        q = br.q_mount_w
        for node in ctx.outputs:
            t_st = float(br.temps_k[node])
            stats: tuple[float, float, float, float | None, float | None]
            if series is None or ctx.steady_only:
                stats = (t_st, t_st, t_st, t_st, None)
                run: tuple[bool | None, float | None, float, float | None, float | None] = (
                    br.converged, None, br.imbalance, q, q
                )  # fmt: skip
            else:
                col = series.temps_k[:, node]  # np.ndarray[float64, (T,)]
                stats = (
                    float(np.min(col)),
                    float(np.max(col)),
                    float(series.t_mean_k[node]),
                    t_st,
                    float(series.rate_k_per_min[node]),
                )
                qm = series.q_mount_w
                run = (
                    None if transient else series.converged,
                    series.cycle_error_k,
                    series.imbalance,
                    None if qm is None else qm[0],
                    None if qm is None else qm[1],
                )
            out.append(_row(ctx, sol, b, node, stats, run))
    return out


def case_rows(
    ctx: RowContext, coatings: Sequence[str], points: Sequence[CasePoint],
    solutions: dict[tuple[str, str], PointSolution],
) -> list[CaseRow]:  # fmt: skip
    """Rows of a whole case in table order.

    Inputs: ctx; coatings (study order); points (grid order); solutions (by (point name,
        coating)). Outputs: list[CaseRow].
    """
    out: list[CaseRow] = []
    for coating in coatings:
        for point in points:
            sol = solutions.get((point.name, coating))
            if sol is not None:
                out += solution_rows(ctx, sol)
    return out


def pick_point(
    points: Sequence[CasePoint], rows: Sequence[CaseRow], pick: Pick
) -> tuple[CasePoint | None, bool]:
    """The picked point of a case (R3).

    Inputs: points (grid order); rows (the case's rows, any coating); pick (Pick).
    Outputs: (point or None when the case has no rows, fallback used (bool)).
    """
    hot = pick is Pick.MIN_HOT_MARGIN
    by_point: dict[str, list[CaseRow]] = {}
    for row in rows:
        by_point.setdefault(row.point, []).append(row)
    best: CasePoint | None = None
    best_value = float("inf")
    for point in points:
        margins_ = [
            r.margin_hot_k if hot else r.margin_cold_k for r in by_point.get(point.name, [])
        ]
        present = [m for m in margins_ if m is not None]
        if present and min(present) < best_value:
            best, best_value = point, min(present)
    if best is not None:
        return best, False
    for point in points:
        group = by_point.get(point.name, [])
        if not group:
            continue
        value = -max(r.t_max_c for r in group) if hot else min(r.t_min_c for r in group)
        if value < best_value:
            best, best_value = point, value
    return best, True


def final_temps(sol: PointSolution) -> FloatArray:
    """End state of a point: the end of the history, else steady branch 0.

    Inputs: sol. Outputs: FloatArray, (N,), K.
    """
    if sol.series is not None:
        out: FloatArray = sol.series.temps_k[-1].copy()
        return out
    return sol.branches[0].temps_k.copy()


def end_label(sol: PointSolution, kind: CaseKind) -> str:
    """The ``at`` text of a state file. Inputs: sol; kind. Outputs: str."""
    if sol.series is None:
        return "steady state"
    if kind is CaseKind.TRANSIENT:
        return "end of the run"
    return "end of the last orbit"


def history_of(
    names: tuple[str, ...], outputs: tuple[int, ...], sols: Sequence[PointSolution]
) -> History | None:
    """History table of one point over every coating (``t_s`` as solved: from orbit noon
    for an orbit, from the start for a transient).

    Inputs: names (network order); outputs (written node indices); sols (study order).
    Outputs: History, or None when no coating has a history.
    """
    rows: list[HistoryRow] = []
    for sol in sols:
        series = sol.series
        if series is None:
            continue
        cond = sol.point.cond
        sunlit = sunlit_at(cond.beta_deg, sol.altitude_m, sol.plan.period_s, series.t_s)
        modes = mode_at(sol.plan, series.t_s)
        temps_c = series.temps_k[:, list(outputs)] - ZERO_C_K  # np.ndarray[float64, (T, n)]
        for i, t in enumerate(series.t_s):
            values = tuple(float(v) for v in temps_c[i])
            rows.append(HistoryRow(sol.coating, float(t), bool(sunlit[i]), modes[i], values))
    if not rows:
        return None
    return History(tuple(names[i] for i in outputs), tuple(rows))
