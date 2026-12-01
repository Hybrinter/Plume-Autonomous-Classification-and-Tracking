"""Solve one point of a case and return its heat flows (for the ``heatflow`` command, spec
5.13; spec 5.10, 5.11 (d)).

``solve_point_flows`` takes one environment (an ``EnvSetup`` with its traced geometry),
a coating life, a case, a coating and the point values (orientation, beta, duty) and
solves that point in the main process: a ``steady_sweep`` case gives the steady state, a
``cyclic_sweep`` case the repeating orbit. The conditions come from the case and, when
it has ``at``, from the chain of cases it names (pose, attitude, flux set, schedule;
duty by R4), never from a pick, so nothing else is solved. Transients are refused.

Classes: PointFlows. Functions: point_conditions, solve_point_flows.

Satisfies: spec 5.13 ``heatflow`` (solver part), 5.10, 5.11 (d).
"""

from dataclasses import dataclass

from ..inputs.env_schema import Case, CaseKind, Environment
from ..inputs.study_schema import Study
from ..report.tables import FlowRow, point_name
from ..resolve.exchange import Life
from ..types import ZERO_C_K
from .assemble import Assembler, EnvSetup
from .cyclic import cyclic_point
from .flows import node_temps_c, point_flows
from .points import CasePoint, Conditions, is_free, schedule_duty
from .results import PointSolution, final_temps
from .steady import steady_branches


@dataclass(frozen=True, slots=True, eq=False)
class PointFlows:
    """Result of ``solve_point_flows``.

    Inputs: point (CasePoint); solution (PointSolution); flows (list[FlowRow]): the flow
        table rows of the coating; temps_c (dict[str, tuple[float, float, float]]): node
        -> (mean, min, max) deg C over the orbit (equal for a steady point); end_c
        (dict[str, float]): end state per node, deg C (the state-file entry).
    """

    point: CasePoint
    solution: PointSolution
    flows: list[FlowRow]
    temps_c: dict[str, tuple[float, float, float]]
    end_c: dict[str, float]


def _chain(env: Environment, case: Case) -> list[Case]:
    """The case and the cases its first ``at`` names, in order. Outputs: list[Case]."""
    by_id = {c.id: c for c in env.cases}
    out = [case]
    while out[-1].at and out[-1].at[0].case in by_id and len(out) <= len(env.cases):
        out.append(by_id[out[-1].at[0].case])
    return out


def point_conditions(
    env: Environment, study: Study, case: Case, orientation: int | None, beta_deg: float,
    duty: float | None,
) -> CasePoint:  # fmt: skip
    """The point of a case at given values (see module notes).

    Inputs: env; study; case; orientation (int | None): free environments (None is 0);
        beta_deg (float); duty (float | None): None takes the schedule's duty.
    Outputs: CasePoint. Raises ValueError for missing conditions.
    """
    chain = _chain(env, case)
    pose = next((c.pose for c in chain if c.pose is not None), None)
    flux = next((c.flux for c in chain if c.flux is not None), None)
    attitude = next((c.attitude for c in chain if c.attitude is not None), None)
    owner = next((c for c in chain if c.schedule is not None), None)
    if pose is None or flux is None or owner is None or owner.schedule is None:
        raise ValueError(f"case '{case.id}': pose, flux set or schedule cannot be found.")
    free = is_free(env)
    if not free and attitude is None:
        raise ValueError(f"case '{case.id}': no station attitude.")
    eff = duty if duty is not None else schedule_duty(study, owner.schedule)
    orient = (orientation if orientation is not None else 0) if free else None
    cond = Conditions(pose, None if free else attitude, orient, flux, owner.schedule, beta_deg, eff)
    duty_col = eff if any(c.duty for c in chain) else None
    return CasePoint(point_name(orient, beta_deg, duty_col), orient, beta_deg, duty_col, cond)


def solve_point_flows(
    setup: EnvSetup, life: Life, case_id: str, coating_id: str, orientation: int | None,
    beta_deg: float, duty: float | None,
) -> PointFlows:  # fmt: skip
    """Solve one point and return its flows (the heat-flow command's solver).

    Inputs: setup (EnvSetup); life (Life); case_id, coating_id (str); orientation (int |
        None); beta_deg (float); duty (float | None).
    Outputs: PointFlows. Raises ValueError for an unknown case or coating, a transient
        case, or a solver failure.
    """
    case = next((c for c in setup.env.cases if c.id == case_id), None)
    coating = next((c for c in setup.study.coatings if c.id == coating_id), None)
    if case is None or coating is None:
        raise ValueError(f"case '{case_id}' or coating '{coating_id}' does not exist.")
    if case.kind is CaseKind.TRANSIENT:
        raise ValueError(f"case '{case_id}' is a transient; pick a steady or orbit case.")
    point = point_conditions(setup.env, setup.study, case, orientation, beta_deg, duty)
    asm = Assembler(setup)
    cyclic = case.kind is CaseKind.CYCLIC_SWEEP
    problem = asm.problem(point.cond, coating, life, cyclic)
    if cyclic:
        branches, series = cyclic_point(problem, setup.study.numerics)
    else:
        branches, series = steady_branches(problem), None
    sol = PointSolution(
        point, coating.id, branches, series, None, problem.plan, problem.e3_error,
        setup.study.orbit.altitude_m,
    )  # fmt: skip
    end = final_temps(sol)
    end_c = {asm.names[i]: float(end[i]) - ZERO_C_K for i in asm.outputs}
    return PointFlows(
        point, sol, point_flows(asm, sol, coating, life), node_temps_c(asm, sol), end_c
    )
