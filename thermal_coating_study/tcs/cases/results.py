"""Rows of ``summary.csv`` from the solutions of a case file (spec 3.1 to 3.4, 6).

``summary_rows`` gives one ``SummaryRow`` per case, flux set and node, in file order:
cases in case-file order, flux sets in study order (a bound has one row per flux set of
its side, an ``orbit`` or ``transient`` one flux set), nodes in ``problem.outputs`` order
(payload nodes, then environment diffusion nodes). A ``Failed`` case gives no rows.

Cells by kind (a cell that does not apply is None, an empty cell):
    - Every kind: ``pose``; ``attitude`` (the attitude word) or ``orientation``
      (``x=ram z=nadir``) and ``orientation_index``; ``regime`` (``regime_of`` of the
      schedule of an orbit or transient, of the mode of a bound); ``limit_cold_c`` and
      ``limit_hot_c`` (``applicable_limits`` of the node in that regime, deg C;
      environment nodes have none).
    - Bound: ``t_max_c = t_min_c`` = the temperature of branch 0; ``mode``;
      ``converged``, ``energy_imbalance`` of branch 0; ``q_mount_mean_w =
      q_mount_max_w`` = the mount flow of branch 0. Hot bound: ``envelope_load_w``,
      ``envelope_beta_deg`` and ``envelope_angle_deg`` of the node. ``life``,
      ``beta_deg``, ``schedule``, ``duty``, ``t_mean_c``, ``t_orbit_mean_c``, the rate,
      the margins and ``orbits`` stay empty: a bound is not a pass or fail criterion.
    - Orbit: peaks of the last orbit, time mean over it, the orbit-mean state (branch 0),
      the largest rate, margins, ``converged``, ``orbits``, ``energy_imbalance`` of the
      last orbit, mount flow mean and largest over the last orbit.
    - Transient: run maximum and minimum (start state included), time mean, largest
      rate, margins, ``orbits`` (whole orbits run), ``energy_imbalance`` of the run,
      mount flow of the run. With ``until_settled``: ``converged`` (it settled),
      ``settle_orbit`` of the node (empty when the node is not settled) and
      ``settle_time_h``, the end time of that orbit in hours. A set-duration transient
      leaves these three empty.
    - Rates are K per minute, equal to deg C per minute.

Functions: orientation_word, summary_rows.

Satisfies: spec 3.1 (bound rows), 3.2, 3.3, 3.4 (limits by regime), 4.1 (orientation
names and index), 6 (``summary.csv``).
"""

import dataclasses
from collections.abc import Mapping

from ..inputs.case_schema import CaseDef, Orientation, orientation_index
from ..inputs.env_schema import Environment
from ..inputs.graph_schema import Graph, Limits
from ..inputs.study_schema import Study
from ..report.limits import Regime, applicable_limits, margins, regime_of
from ..report.tables import SummaryRow
from ..types import FloatArray, k_to_c
from .bounds import BoundSolve
from .point import Point
from .settle import Stopped
from .solve_case import BoundSolution, CaseSolution, OrbitSolution, TransientSolution

SECONDS_PER_HOUR: float = 3600.0

type LimitPair = tuple[float | None, float | None]


def orientation_word(orientation: Orientation) -> str:
    """Orientation in the words of the case file.

    Inputs: orientation (Orientation). Outputs: str, e.g. ``x=ram z=nadir``.
    """
    return f"x={orientation.x.value.lower()} z={orientation.z.value.lower()}"


def _limits_c(limits: Limits | None, regime: Regime) -> LimitPair:
    """Cold and hot limit that apply, deg C.

    Inputs: limits (Limits | None): kelvin; regime (Regime). Outputs: (cold, hot).
    """
    applied = applicable_limits(limits, regime)
    cold = None if applied.cold is None else k_to_c(applied.cold)
    hot = None if applied.hot is None else k_to_c(applied.hot)
    return cold, hot


def _row(
    case: CaseDef,
    regime: Regime,
    flux: str,
    node: str,
    limits: LimitPair,
    peaks_c: tuple[float, float],
) -> SummaryRow:
    """A row with the case, place, node, limit and peak cells; every other cell empty.

    Inputs: case (CaseDef); regime (Regime); flux (str); node (str); limits (LimitPair):
        cold and hot, deg C; peaks_c (tuple[float, float]): largest and smallest, deg C.
    Outputs: SummaryRow.
    """
    attitude = case.attitude.value if case.attitude is not None else None
    orientation = index = None
    if case.orientation is not None:
        orientation = orientation_word(case.orientation)
        index = orientation_index(case.orientation)
    return SummaryRow(
        environment=case.environment or "", case=case.id, kind=case.kind, regime=regime,
        flux=flux, life=None, pose=case.pose or "", attitude=attitude,
        orientation=orientation, orientation_index=index, beta_deg=None, schedule=None,
        duty=None, mode=None, node=node, t_max_c=peaks_c[0], t_min_c=peaks_c[1],
        t_mean_c=None, t_orbit_mean_c=None, max_rate_c_per_min=None,
        limit_cold_c=limits[0], limit_hot_c=limits[1], margin_cold_k=None,
        margin_hot_k=None, converged=None, orbits=None, settle_orbit=None,
        settle_time_h=None, energy_imbalance=None, q_mount_mean_w=None,
        q_mount_max_w=None, envelope_load_w=None, envelope_beta_deg=None,
        envelope_angle_deg=None,
    )  # fmt: skip


def _bound_rows(
    case: CaseDef, solve: BoundSolve, limits: Mapping[str, Limits | None]
) -> list[SummaryRow]:
    """Rows of one flux set of a bound case (see module notes).

    Inputs: case (CaseDef): ``bound_hot`` or ``bound_cold``; solve (BoundSolve);
        limits (Mapping[str, Limits | None]): payload node id -> limits.
    Outputs: list[SummaryRow], one per output node.
    """
    regime = regime_of(case.mode)
    problem = solve.problem
    branch = solve.branches[0]
    env = solve.envelope
    out: list[SummaryRow] = []
    for i in problem.outputs:
        name = problem.network.nodes[i].name
        temp = k_to_c(float(branch.temps_k[i]))
        row = _row(case, regime, solve.flux, name, _limits_c(limits.get(name), regime),
                   (temp, temp))  # fmt: skip
        row = dataclasses.replace(
            row,
            mode=case.mode,
            converged=branch.converged,
            energy_imbalance=branch.imbalance,
            q_mount_mean_w=branch.q_mount_w,
            q_mount_max_w=branch.q_mount_w,
        )
        if env is not None:
            row = dataclasses.replace(
                row,
                envelope_load_w=float(env.loads_w[i]),
                envelope_beta_deg=float(env.beta_deg[i]),
                envelope_angle_deg=float(env.angle_deg[i]),
            )
        out.append(row)
    return out


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Timed:
    """The values of an orbit or transient that its rows show.

    Inputs (fields): case (CaseDef); point (Point); outputs (tuple[int, ...]); names
        (tuple[str, ...]): network order; t_max_k, t_min_k, t_mean_k, rate_k_per_min
        (FloatArray (N,)); t_orbit_mean_k (FloatArray (N,) | None): orbit only;
        converged (bool | None); orbits (int); imbalance (float); q_mount_w
        (tuple[float, float] | None); settle_orbit (FloatArray (N,) | None): 0 where
        not settled; period_s (float).
    """

    case: CaseDef
    point: Point
    outputs: tuple[int, ...]
    names: tuple[str, ...]
    t_max_k: FloatArray  # np.ndarray[float64, (N,)]
    t_min_k: FloatArray  # np.ndarray[float64, (N,)]
    t_mean_k: FloatArray  # np.ndarray[float64, (N,)]
    rate_k_per_min: FloatArray  # np.ndarray[float64, (N,)]
    t_orbit_mean_k: FloatArray | None  # np.ndarray[float64, (N,)]
    converged: bool | None
    orbits: int
    imbalance: float
    q_mount_w: tuple[float, float] | None
    settle_orbit: FloatArray | None  # np.ndarray[float64, (N,)]
    period_s: float


def _timed_of(solution: OrbitSolution | TransientSolution) -> _Timed:
    """The row values of an orbit or transient solution.

    Inputs: solution (OrbitSolution | TransientSolution). Outputs: _Timed.
    """
    problem = solution.problem
    names = tuple(n.name for n in problem.network.nodes)
    if isinstance(solution, OrbitSolution):
        res = solution.result
        series = res.series
        return _Timed(
            solution.case, solution.point, problem.outputs, names, res.t_max_k, res.t_min_k,
            series.t_mean_k, series.rate_k_per_min, res.branches[0].temps_k, res.converged,
            res.orbits, series.imbalance, series.q_mount_w, None, problem.plan.period_s,
        )  # fmt: skip
    run = solution.run
    totals = run.totals
    settle = None if run.settle_orbit is None else run.settle_orbit.astype(float)
    converged = None if run.settle_orbit is None else run.stopped is Stopped.SETTLED
    return _Timed(
        solution.case, solution.point, problem.outputs, names, totals.t_max_k, totals.t_min_k,
        totals.t_mean_k, totals.rate_k_per_min, None, converged, run.orbits_run,
        totals.imbalance, totals.q_mount_w, settle, problem.plan.period_s,
    )  # fmt: skip


def _timed_rows(timed: _Timed, limits: Mapping[str, Limits | None]) -> list[SummaryRow]:
    """Rows of an orbit or transient case (see module notes).

    Inputs: timed (_Timed); limits (Mapping[str, Limits | None]): payload node limits.
    Outputs: list[SummaryRow], one per output node.
    """
    case, point = timed.case, timed.point
    regime = regime_of(point.schedule)
    mount = timed.q_mount_w
    out: list[SummaryRow] = []
    for i in timed.outputs:
        name = timed.names[i]
        t_max = k_to_c(float(timed.t_max_k[i]))
        t_min = k_to_c(float(timed.t_min_k[i]))
        limit = _limits_c(limits.get(name), regime)
        applied = applicable_limits(limits.get(name), regime)
        cold, hot = margins(float(timed.t_min_k[i]), float(timed.t_max_k[i]), applied)
        settle: int | None = None
        settle_h: float | None = None
        if timed.settle_orbit is not None and timed.settle_orbit[i] > 0:
            settle = int(timed.settle_orbit[i])
            settle_h = settle * timed.period_s / SECONDS_PER_HOUR
        mean = timed.t_orbit_mean_k
        row = _row(case, regime, point.flux, name, limit, (t_max, t_min))
        out.append(
            dataclasses.replace(
                row,
                life=point.life.value.lower(),
                beta_deg=point.beta_deg,
                schedule=point.schedule,
                duty=point.duty,
                t_mean_c=k_to_c(float(timed.t_mean_k[i])),
                t_orbit_mean_c=None if mean is None else k_to_c(float(mean[i])),
                max_rate_c_per_min=float(timed.rate_k_per_min[i]),
                margin_cold_k=cold,
                margin_hot_k=hot,
                converged=timed.converged,
                orbits=timed.orbits,
                settle_orbit=settle,
                settle_time_h=settle_h,
                energy_imbalance=timed.imbalance,
                q_mount_mean_w=None if mount is None else mount[0],
                q_mount_max_w=None if mount is None else mount[1],
            )
        )
    return out


def summary_rows(
    solutions: Mapping[str, CaseSolution],
    graph: Graph,
    environments: Mapping[str, Environment],
    study: Study,
) -> list[SummaryRow]:
    """Every row of ``summary.csv`` in file order (see module notes).

    Inputs: solutions (Mapping[str, CaseSolution]): by case id in case-file order;
        graph (Graph): node limits; environments (Mapping[str, Environment]): by name
        (environment nodes have no limits; kept for the signature of later stages);
        study (Study): flux-set order.
    Outputs: list[SummaryRow].
    Notes: the flux sets of a bound are solved in study order already; the rows keep
        that order.
    """
    del environments, study
    limits = {node.id: node.limits for node in graph.nodes}
    out: list[SummaryRow] = []
    for solution in solutions.values():
        if isinstance(solution, BoundSolution):
            for solve in solution.solves:
                out += _bound_rows(solution.case, solve, limits)
        elif isinstance(solution, OrbitSolution | TransientSolution):
            out += _timed_rows(_timed_of(solution), limits)
    return out
