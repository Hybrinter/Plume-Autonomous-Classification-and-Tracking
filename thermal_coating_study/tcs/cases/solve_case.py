"""Solve one case of a case file, given the solved cases it refers to (spec 3.1 to 3.3).

``solve_case`` maps one resolved case to one solution record. It reads no file and starts
no process: the caller reads state files, orders the cases (``tcs.cases.order``) and
passes the solutions of the cases a transient refers to.

Non-obvious behaviour:
    - A bound case gives one ``BoundSolve`` per flux set of its side (``HIGH`` for
      ``bound_hot``, ``LOW`` for ``bound_cold``) in study order. Its point has beta 0,
      life ``BOL`` and no schedule; the bounds module sets beta and life itself.
    - The point of an ``orbit`` or ``transient`` case takes the duty of the schedule
      (``schedule_duty``) when the case writes none.
    - Transient start (N,), network node order: ``uniform`` sets every node; ``end_of``
      takes the last row of the last orbit of an ``orbit`` solution or ``final_k`` of a
      ``transient`` solution; ``state_file`` takes the deg C value of each node name from
      ``state_temps_c`` and ``default_k`` for a node the map does not hold. Boundary
      entries are replaced by the solver.
    - Stop: ``duration_s``; ``duration_orbits`` times the orbit period of the problem;
      ``until_settled`` against the peaks of the reference ``orbit`` solution, with
      ``max_orbits`` or ``transient.default_max_orbits``.
    - An ``until_settled`` transient whose point equals the point of its reference reuses
      the reference problem (the same loads, no second assembly).
    - A reference that is ``Failed``, missing from ``deps``, or an ``orbit`` that did not
      converge gives ``Failed`` with ``blocked_by`` set, without a solve (spec 3.3).
    - ``RuntimeError``, ``ValueError`` and ``ArithmeticError`` of a solve give
      ``Failed`` with ``blocked_by`` None. Other exceptions propagate (tool errors).
    - The records hold arrays and plain records only (the problem included: network,
      load schedule, mode plan), so they pickle and cross a process pool.

Classes: BoundSolution, OrbitSolution, TransientSolution, Failed.
Functions: point_of, bound_point, solve_case, end_state_k, peaks_k.

Satisfies: spec 3.1, 3.2, 3.3 (start, stop, order and failures).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..inputs.case_schema import CaseDef, CaseKind, StartKind, hot_betas, orientation_index
from ..inputs.study_schema import Study
from ..settings import Configs
from ..types import FloatArray, Life, Side, c_to_k
from .assemble import Assembler, Problem
from .bounds import BoundSolve, bound_fluxes, solve_cold_bound, solve_hot_bound
from .point import Point, schedule_duty
from .repeating import RepeatingOrbit, repeating_orbit
from .settle import Duration, Stop, TransientRun, UntilSettled, run_transient


@dataclass(frozen=True, slots=True, eq=False)
class BoundSolution:
    """A solved bound case.

    Inputs (fields): case (CaseDef); solves (tuple[BoundSolve, ...]): one per flux set
        of the side, in study order.
    """

    case: CaseDef
    solves: tuple[BoundSolve, ...]


@dataclass(frozen=True, slots=True, eq=False)
class OrbitSolution:
    """A solved ``orbit`` case.

    Inputs (fields): case (CaseDef); point (Point); problem (Problem): with its load
        schedule; result (RepeatingOrbit).
    """

    case: CaseDef
    point: Point
    problem: Problem
    result: RepeatingOrbit


@dataclass(frozen=True, slots=True, eq=False)
class TransientSolution:
    """A solved ``transient`` case.

    Inputs (fields): case (CaseDef); point (Point); problem (Problem); run
        (TransientRun); start_k (FloatArray (N,)): the start state given to the solver,
        K, boundary entries as given (the solver replaces them).
    """

    case: CaseDef
    point: Point
    problem: Problem
    run: TransientRun
    start_k: FloatArray  # np.ndarray[float64, (N,)]


@dataclass(frozen=True, slots=True)
class Failed:
    """A case without a solution.

    Inputs (fields): case (CaseDef); error (str): what went wrong; blocked_by
        (str | None): the id of the referenced case that failed or did not converge,
        None when the solve of this case itself failed.
    """

    case: CaseDef
    error: str
    blocked_by: str | None


type CaseSolution = BoundSolution | OrbitSolution | TransientSolution | Failed


def _need[T](value: T | None, what: str, case: CaseDef) -> T:
    """A field of a resolved case that must be set.

    Inputs: value (T | None); what (str): field name; case (CaseDef).
    Outputs: T. Notes: raises ValueError when the value is None.
    """
    if value is None:
        raise ValueError(f"case '{case.id}' has no {what}")
    return value


def _orientation(case: CaseDef) -> int | None:
    """Orientation index of a case, None without an orientation.

    Inputs: case (CaseDef). Outputs: int | None.
    Notes: raises ValueError for two directions that are not perpendicular.
    """
    if case.orientation is None:
        return None
    index = orientation_index(case.orientation)
    if index is None:
        raise ValueError(f"case '{case.id}': the orientation directions are not perpendicular")
    return index


def point_of(case: CaseDef, study: Study) -> Point:
    """Point of a resolved ``orbit`` or ``transient`` case.

    Inputs: case (CaseDef): resolved (``like`` applied); study (Study).
    Outputs: Point: ``duty`` as written, or the duty of the schedule (``schedule_duty``)
        when the case writes none.
    Notes: raises ValueError when a point field is missing.
    """
    schedule = _need(case.schedule, "schedule", case)
    duty = case.duty if case.duty is not None else schedule_duty(study, schedule)
    return Point(
        environment=_need(case.environment, "environment", case),
        pose=_need(case.pose, "pose", case),
        attitude=case.attitude,
        orientation=_orientation(case),
        beta_deg=float(_need(case.beta_deg, "beta_deg", case)),
        flux=_need(case.flux, "flux", case),
        schedule=schedule,
        duty=duty,
        life=_need(case.life, "life", case),
    )


def bound_point(case: CaseDef, flux: str) -> Point:
    """Point of a bound case for one flux set.

    Inputs: case (CaseDef): a bound case; flux (str): flux set id.
    Outputs: Point: beta 0, life ``BOL``, no schedule and no duty.
    Notes: raises ValueError when environment or pose is missing.
    """
    return Point(
        environment=_need(case.environment, "environment", case),
        pose=_need(case.pose, "pose", case),
        attitude=case.attitude,
        orientation=_orientation(case),
        beta_deg=0.0,
        flux=flux,
        schedule=None,
        duty=None,
        life=Life.BOL,
    )


def end_state_k(solution: CaseSolution) -> FloatArray | None:
    """End state of an ``orbit`` or ``transient`` solution.

    Inputs: solution (CaseSolution).
    Outputs: FloatArray (N,) | None: the last row of the last orbit of an orbit, the
        final state of a transient, K; None for a bound or a failed case.
    """
    if isinstance(solution, OrbitSolution):
        last: FloatArray = solution.result.series.temps_k[-1]  # np.ndarray[float64, (N,)]
        return last
    if isinstance(solution, TransientSolution):
        return solution.run.final_k
    return None


def peaks_k(solution: CaseSolution) -> tuple[FloatArray, FloatArray] | None:
    """Largest and smallest temperature of each node.

    Inputs: solution (CaseSolution).
    Outputs: (t_max_k (N,), t_min_k (N,)) | None, K: the peaks of the last orbit of an
        orbit; the run maximum and minimum of a transient (start state included); None
        for a bound (the caller reads branch 0 of each flux set) or a failed case.
    """
    if isinstance(solution, OrbitSolution):
        return solution.result.t_max_k, solution.result.t_min_k
    if isinstance(solution, TransientSolution):
        return solution.run.totals.t_max_k, solution.run.totals.t_min_k
    return None


def _blocked(case: CaseDef, deps: Mapping[str, CaseSolution]) -> Failed | None:
    """``Failed`` when a referenced case failed, is missing or did not converge.

    Inputs: case (CaseDef); deps (Mapping[str, CaseSolution]).
    Outputs: Failed | None: None when every reference is usable.
    """
    refs: list[str] = []
    if case.start is not None and case.start.kind is StartKind.END_OF:
        refs.append(_need(case.start.end_of, "end_of", case))
    if case.until_settled is not None:
        refs.append(case.until_settled.reference)
    for ref in refs:
        dep = deps.get(ref)
        if dep is None:
            return Failed(case, f"case '{ref}' was not solved before this case", ref)
        if isinstance(dep, Failed):
            return Failed(case, f"case '{ref}' failed", ref)
        if isinstance(dep, OrbitSolution) and not dep.result.converged:
            return Failed(case, f"case '{ref}' did not converge", ref)
    return None


def _solve_bound(asm: Assembler, case: CaseDef, configs: Configs) -> BoundSolution:
    """Every flux set of the side of a bound case.

    Inputs: asm (Assembler); case (CaseDef): ``bound_hot`` or ``bound_cold``; configs.
    Outputs: BoundSolution. Notes: raises ValueError without a mode or (hot) a beta.
    """
    mode = _need(case.mode, "mode", case)
    study = asm.setup.study
    solves: list[BoundSolve] = []
    if case.kind is CaseKind.BOUND_HOT:
        betas = hot_betas(case)
        if not betas:
            raise ValueError(f"case '{case.id}' has no beta")
        for flux in bound_fluxes(study, Side.HIGH):
            point = bound_point(case, flux)
            solves.append(solve_hot_bound(asm, point, betas, mode, configs))
    else:
        for flux in bound_fluxes(study, Side.LOW):
            solves.append(solve_cold_bound(asm, bound_point(case, flux), mode, configs))
    return BoundSolution(case, tuple(solves))


def _start_k(
    case: CaseDef,
    problem: Problem,
    deps: Mapping[str, CaseSolution],
    state_temps_c: Mapping[str, float] | None,
) -> FloatArray:
    """Start state of a transient (see module notes).

    Inputs: case (CaseDef); problem (Problem); deps (Mapping[str, CaseSolution]);
        state_temps_c (Mapping[str, float] | None): node name -> deg C.
    Outputs: FloatArray (N,), K.
    Notes: raises ValueError for a missing start, a state-file start without a map, an
        ``end_of`` that names no orbit or transient solution, or a state of another size.
    """
    start = _need(case.start, "start", case)
    nodes = problem.network.nodes
    n = len(nodes)
    if start.kind is StartKind.UNIFORM:
        return np.full(n, _need(start.uniform_k, "uniform_c", case), dtype=np.float64)
    if start.kind is StartKind.STATE_FILE:
        if state_temps_c is None:
            raise ValueError(f"case '{case.id}': the state file was not read")
        default_k = _need(start.default_k, "default_c", case)
        values = [
            c_to_k(state_temps_c[node.name]) if node.name in state_temps_c else default_k
            for node in nodes
        ]
        return np.array(values, dtype=np.float64)  # np.ndarray[float64, (N,)]
    ref = _need(start.end_of, "end_of", case)
    end = end_state_k(deps[ref])
    if end is None:
        raise ValueError(f"case '{case.id}': end_of '{ref}' is not an orbit or transient")
    if end.shape != (n,):
        raise ValueError(f"case '{case.id}': the end state of '{ref}' has another size")
    return np.array(end, dtype=np.float64)  # np.ndarray[float64, (N,)]


def _stop(
    case: CaseDef, problem: Problem, deps: Mapping[str, CaseSolution], configs: Configs
) -> Stop:
    """Stop rule of a transient (see module notes).

    Inputs: case (CaseDef); problem (Problem); deps; configs (Configs).
    Outputs: Duration | UntilSettled.
    Notes: raises ValueError without a stop form or for a reference that is no orbit.
    """
    if case.duration_s is not None:
        return Duration(case.duration_s)
    if case.duration_orbits is not None:
        return Duration(case.duration_orbits * problem.plan.period_s)
    settle = _need(case.until_settled, "stop rule", case)
    ref = deps[settle.reference]
    if not isinstance(ref, OrbitSolution):
        raise ValueError(f"case '{case.id}': reference '{settle.reference}' is not an orbit")
    max_orbits = settle.max_orbits
    if max_orbits is None:
        max_orbits = configs.transient.default_max_orbits
    return UntilSettled(ref.result.t_max_k, ref.result.t_min_k, max_orbits)


def _solve_transient(
    asm: Assembler,
    case: CaseDef,
    configs: Configs,
    deps: Mapping[str, CaseSolution],
    state_temps_c: Mapping[str, float] | None,
) -> TransientSolution:
    """One transient. Inputs: see ``solve_case``. Outputs: TransientSolution."""
    point = point_of(case, asm.setup.study)
    ref = deps.get(case.until_settled.reference) if case.until_settled is not None else None
    if isinstance(ref, OrbitSolution) and ref.point == point:
        problem = ref.problem
    else:
        problem = asm.problem(point, True)
    start = _start_k(case, problem, deps, state_temps_c)
    stop = _stop(case, problem, deps, configs)
    run = run_transient(problem, start, stop, configs, case.history)
    return TransientSolution(case, point, problem, run, start)


def solve_case(
    asm: Assembler,
    case: CaseDef,
    configs: Configs,
    deps: Mapping[str, CaseSolution],
    state_temps_c: Mapping[str, float] | None,
) -> CaseSolution:
    """Solve one case (see module notes).

    Inputs:
        asm (Assembler): the environment of the case.
        case (CaseDef): a resolved case.
        configs (Configs): every numerical setting.
        deps (Mapping[str, CaseSolution]): solutions by case id; must hold every case
            the case refers to (``references``); other entries are ignored.
        state_temps_c (Mapping[str, float] | None): the state file of a ``state_file``
            start, node name -> deg C, read by the caller; None otherwise.
    Outputs: CaseSolution: ``Failed`` for a blocked case or a failed solve.
    """
    blocked = _blocked(case, deps)
    if blocked is not None:
        return blocked
    try:
        if case.kind in (CaseKind.BOUND_HOT, CaseKind.BOUND_COLD):
            return _solve_bound(asm, case, configs)
        if case.kind is CaseKind.ORBIT:
            point = point_of(case, asm.setup.study)
            problem = asm.problem(point, True)
            return OrbitSolution(case, point, problem, repeating_orbit(problem, configs))
        return _solve_transient(asm, case, configs, deps, state_temps_c)
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return Failed(case, str(exc), None)
