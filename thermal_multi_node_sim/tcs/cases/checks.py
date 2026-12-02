"""Rules E1 to E8 and B1 on the solutions of a case file (spec 3.1, 3.3, 4.3, 4.4).

``case_findings`` checks every solution of one case file and gives the findings in the
order of the solutions (each case: E1 to E8, then B1 against each bound case). The
object of a finding is ``<case file>:cases[<id>]``, the path the case validators write.

Rules (severity from ``SEVERITY``; limits from ``ChecksConfig`` or the constants here):
    - E1 ERROR: relative energy imbalance above ``energy_imbalance_max``: each branch of
      each flux set of a bound (with the bound loads), the last orbit of an orbit, the
      whole run of a transient.
    - E2 ERROR: a ``Failed`` case (named, with the case that blocked it); a bound branch
      or an orbit-mean state that did not converge; an orbit that did not converge within
      ``orbit.max_orbits``.
    - E3 ERROR: load bookkeeping error above ``E3_REL`` (worst problem of the case).
    - E4 ERROR: a diffusion-node temperature outside ``E4_MIN_K`` to ``E4_MAX_K``
      (bound branches; orbit history and orbit-mean branches; transient run peaks).
    - E5 INFO (orbit, transient): the smallest temperature of a diffusion node is below
      ``min_temp_k`` of a finish on one of its surfaces. Payload surfaces come from the
      graph, near surfaces from the environment; the finish table is the merged one of
      the assembly (the environment wins a clash). One finding per node and finish.
    - E6 WARN (orbit): the time mean of a diffusion node over the last orbit differs from
      the orbit-mean state (branch 0) by more than ``mean_vs_steady_warn_k``. Not applied
      when branch 0 did not converge (E2 reports that).
    - E7 INFO (orbit, transient): the largest rate of a node is above its
      ``max_rate`` limit. One finding per node.
    - E8 WARN: an ``until_settled`` transient that stopped at ``max_orbits``; the message
      lists every diffusion node that is not settled with ``max(|d_max|, |d_min|)`` of the
      last orbit.
    - B1 ERROR / INFO (``B1_SKIPPED``): the bound bracket, see ``rule_b1``.

Classes: none. Functions: case_path, rule_e1 to rule_e8, rule_b1, case_findings.

Satisfies: spec 3.1 (rule B1), 3.3 (E2 for blocked cases, WARN at max_orbits), 4.3 (E5),
4.4 (checks.json), 9 (Rule B1, Energy).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from ..inputs.case_schema import CaseKind, hot_betas
from ..inputs.env_schema import Environment
from ..inputs.graph_schema import Finish, Graph
from ..inputs.study_schema import Study
from ..inputs.validate_common import OFF_MODE
from ..resolve.build import finish_table
from ..resolve.refloads import flux_params
from ..settings import Configs
from ..types import BoolArray, EnvParams, Finding, FloatArray, Network, Severity, k_to_c
from .assemble import Problem
from .bounds import BoundSolve
from .schedule import node_power
from .settle import Stopped
from .solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    TransientSolution,
    peaks_k,
)

SEVERITY: dict[str, Severity] = {
    "E1": Severity.ERROR, "E2": Severity.ERROR, "E3": Severity.ERROR, "E4": Severity.ERROR,
    "E5": Severity.INFO, "E6": Severity.WARN, "E7": Severity.INFO, "E8": Severity.WARN,
    "B1": Severity.ERROR,
}  # fmt: skip
B1_SKIPPED: Severity = Severity.INFO
E3_REL: float = 1e-9
E4_MIN_K: float = 3.0
E4_MAX_K: float = 1000.0
BETA_TOL_DEG: float = 1e-9
SECONDS_PER_MINUTE: float = 60.0

type Timed = OrbitSolution | TransientSolution


def case_path(source: str, case_id: str) -> str:
    """Object path of a case.

    Inputs: source (str): case file name; case_id (str). Outputs: str.
    """
    return f"{source}:cases[{case_id}]"


def _find(rule: str, source: str, case_id: str, message: str) -> Finding:
    """A finding with the fixed severity of its rule.

    Inputs: rule (str); source (str); case_id (str); message (str). Outputs: Finding.
    """
    return Finding(rule, SEVERITY[rule], case_path(source, case_id), message)


def _diffusion(network: Network) -> BoolArray:
    """True for the diffusion nodes. Inputs: network (Network). Outputs: BoolArray (N,)."""
    return np.array([not n.boundary for n in network.nodes], dtype=np.bool_)


def _names(network: Network) -> tuple[str, ...]:
    """Node names in network order. Inputs: network (Network). Outputs: tuple[str, ...]."""
    return tuple(n.name for n in network.nodes)


def _problems(solution: CaseSolution) -> tuple[Problem, ...]:
    """Problems of a solution. Inputs: solution. Outputs: tuple[Problem, ...]."""
    if isinstance(solution, BoundSolution):
        return tuple(s.problem for s in solution.solves)
    if isinstance(solution, (OrbitSolution, TransientSolution)):
        return (solution.problem,)
    return ()


def rule_e1(solution: CaseSolution, configs: Configs, source: str) -> list[Finding]:
    """E1: energy imbalance above ``checks.energy_imbalance_max``.

    Inputs: solution (CaseSolution); configs (Configs); source (str): case file name.
    Outputs: list[Finding]: one per bound branch, orbit or run above the limit.
    """
    limit = configs.checks.energy_imbalance_max
    values: list[tuple[str, float]] = []
    if isinstance(solution, BoundSolution):
        for s in solution.solves:
            for k, br in enumerate(s.branches):
                values.append((f"flux set '{s.flux}', branch {k}", br.imbalance))
    elif isinstance(solution, OrbitSolution):
        values.append(("repeating orbit", solution.result.series.imbalance))
    elif isinstance(solution, TransientSolution):
        values.append(("transient run", solution.run.totals.imbalance))
    cid = solution.case.id
    return [
        _find(
            "E1",
            source,
            cid,
            f"case '{cid}', {what}: energy imbalance {value:.2e} above "
            f"{limit:g}; report this as a tool error.",
        )  # fmt: skip
        for what, value in values
        if value > limit
    ]


def _failed_message(solution: Failed) -> str:
    """Message of a failed case. Inputs: solution (Failed). Outputs: str."""
    cid = solution.case.id
    if solution.blocked_by is not None:
        return (
            f"case '{cid}' is not solved: the case it refers to, '{solution.blocked_by}', "
            f"failed or did not converge ({solution.error})."
        )
    return f"case '{cid}' failed: {solution.error}."


def rule_e2(solution: CaseSolution, configs: Configs, source: str) -> list[Finding]:
    """E2: a failed or blocked case, or a solve that did not converge.

    Inputs: solution (CaseSolution); configs (Configs): ``orbit.max_orbits`` for the
        message; source (str). Outputs: list[Finding].
    """
    cid = solution.case.id
    if isinstance(solution, Failed):
        return [_find("E2", source, cid, _failed_message(solution))]
    out: list[Finding] = []
    if isinstance(solution, BoundSolution):
        for s in solution.solves:
            bad = [k for k, br in enumerate(s.branches) if not br.converged]
            if bad:
                msg = (f"case '{cid}', flux set '{s.flux}': steady branch {bad} did not "
                       "converge; check the switches and the steady settings.")  # fmt: skip
                out.append(_find("E2", source, cid, msg))
    elif isinstance(solution, OrbitSolution):
        res = solution.result
        if not res.branches[0].converged:
            msg = f"case '{cid}': the orbit-mean state did not converge; check the switches."
            out.append(_find("E2", source, cid, msg))
        if not res.converged:
            msg = (f"case '{cid}': the repeating orbit did not converge within "
                   f"{configs.orbit.max_orbits} orbits (orbit.max_orbits); raise it or "
                   "check the switches.")  # fmt: skip
            out.append(_find("E2", source, cid, msg))
    return out


def rule_e3(solution: CaseSolution, source: str) -> list[Finding]:
    """E3: load bookkeeping error above ``E3_REL``.

    Inputs: solution (CaseSolution); source (str). Outputs: list[Finding]: at most one.
    """
    errors = [p.e3_error for p in _problems(solution)]
    worst = max(errors, default=0.0)
    if worst <= E3_REL:
        return []
    cid = solution.case.id
    msg = f"case '{cid}': load bookkeeping error {worst:.2e}; report this as a tool error."
    return [_find("E3", source, cid, msg)]


def _temps(solution: CaseSolution) -> tuple[Network, list[FloatArray]] | None:
    """Every solved temperature array of a solution, each (..., N).

    Inputs: solution (CaseSolution). Outputs: (network, arrays) | None for a failed case
        or a bound without flux sets.
    """
    if isinstance(solution, BoundSolution):
        if not solution.solves:
            return None
        arrays = [br.temps_k for s in solution.solves for br in s.branches]
        return solution.solves[0].problem.network, arrays
    if isinstance(solution, OrbitSolution):
        res = solution.result
        return solution.problem.network, [res.series.temps_k, *(b.temps_k for b in res.branches)]
    if isinstance(solution, TransientSolution):
        totals = solution.run.totals
        return solution.problem.network, [totals.t_max_k, totals.t_min_k]
    return None


def rule_e4(solution: CaseSolution, source: str) -> list[Finding]:
    """E4: a diffusion-node temperature outside ``E4_MIN_K`` to ``E4_MAX_K``.

    Inputs: solution (CaseSolution); source (str).
    Outputs: list[Finding]: at most one, naming the worst node.
    """
    found = _temps(solution)
    if found is None:
        return []
    network, arrays = found
    mask = _diffusion(network)
    names = _names(network)
    worst, node, value = 0.0, "", 0.0
    for arr in arrays:
        rows = np.atleast_2d(arr)  # np.ndarray[float64, (R, N)]
        low = np.min(rows, axis=0)  # np.ndarray[float64, (N,)]
        high = np.max(rows, axis=0)  # np.ndarray[float64, (N,)]
        for i in np.flatnonzero(mask):
            for excess, temp in ((E4_MIN_K - low[i], low[i]), (high[i] - E4_MAX_K, high[i])):
                if excess > worst:
                    worst, node, value = float(excess), names[i], float(temp)
    if worst <= 0.0:
        return []
    cid = solution.case.id
    msg = (f"case '{cid}', node '{node}': temperature {value:.4g} K outside {E4_MIN_K:g} K "
           f"to {E4_MAX_K:g} K; check the inputs.")  # fmt: skip
    return [_find("E4", source, cid, msg)]


def _node_finishes(graph: Graph, env: Environment | None) -> dict[str, tuple[str, ...]]:
    """Finish ids on the surfaces of each node, in surface order, each once.

    Inputs: graph (Graph); env (Environment | None). Outputs: dict[str, tuple[str, ...]].
    """
    out: dict[str, tuple[str, ...]] = {}
    nodes = [(n.id, n.surfaces) for n in graph.nodes]
    if env is not None:
        nodes += [(n.id, n.surfaces) for n in env.nodes]
    for name, surfaces in nodes:
        out[name] = tuple(dict.fromkeys(s.finish for s in surfaces))
    return out


def rule_e5(
    solution: CaseSolution, graph: Graph, env: Environment | None, source: str
) -> list[Finding]:
    """E5: a node colder than the ``min_temp_k`` of a finish on one of its surfaces.

    Inputs: solution (CaseSolution): only orbit and transient are checked; graph (Graph);
        env (Environment | None): the environment of the case (near surfaces);
        source (str).
    Outputs: list[Finding]: one per node and finish.
    """
    if not isinstance(solution, (OrbitSolution, TransientSolution)):
        return []
    peaks = peaks_k(solution)
    assert peaks is not None
    t_min = peaks[1]
    table: dict[str, Finish] = finish_table(graph, env) if env is not None else graph.finishes
    per_node = _node_finishes(graph, env)
    network = solution.problem.network
    cid = solution.case.id
    out: list[Finding] = []
    for i, node in enumerate(network.nodes):
        if node.boundary:
            continue
        for fid in per_node.get(node.name, ()):
            finish = table.get(fid)
            if finish is None or finish.min_temp_k is None or t_min[i] >= finish.min_temp_k:
                continue
            msg = (f"case '{cid}', node '{node.name}': smallest temperature "
                   f"{k_to_c(float(t_min[i])):.2f} C is below {k_to_c(finish.min_temp_k):.2f} C, "
                   f"the min_temp_c of finish '{fid}'.")  # fmt: skip
            out.append(_find("E5", source, cid, msg))
    return out


def rule_e6(solution: CaseSolution, configs: Configs, source: str) -> list[Finding]:
    """E6: orbit time mean far from the orbit-mean state (branch 0).

    Inputs: solution (CaseSolution): only orbit is checked; configs (Configs); source.
    Outputs: list[Finding]: one per diffusion node above ``mean_vs_steady_warn_k``.
    """
    if not isinstance(solution, OrbitSolution):
        return []
    res = solution.result
    if not res.branches[0].converged:
        return []
    limit = configs.checks.mean_vs_steady_warn_k
    gap = np.abs(res.series.t_mean_k - res.branches[0].temps_k)  # np.ndarray[float64, (N,)]
    network = solution.problem.network
    mask = _diffusion(network)
    cid = solution.case.id
    out: list[Finding] = []
    for i in np.flatnonzero(mask & (gap > limit)):
        name = network.nodes[i].name
        msg = (f"case '{cid}', node '{name}': orbit time mean {float(gap[i]):.2f} K from the "
               f"orbit-mean state (above {limit:g} K); check the time step.")  # fmt: skip
        out.append(_find("E6", source, cid, msg))
    return out


def rule_e7(solution: CaseSolution, graph: Graph, source: str) -> list[Finding]:
    """E7: the largest rate of a node above its ``max_rate`` limit.

    Inputs: solution (CaseSolution): orbit and transient are checked; graph (Graph):
        node limits; source (str).
    Outputs: list[Finding]: one per node.
    """
    if isinstance(solution, OrbitSolution):
        rates = solution.result.series.rate_k_per_min
    elif isinstance(solution, TransientSolution):
        rates = solution.run.totals.rate_k_per_min
    else:
        return []
    names = _names(solution.problem.network)
    index = {name: i for i, name in enumerate(names)}
    cid = solution.case.id
    out: list[Finding] = []
    for node in graph.nodes:
        if node.limits is None or node.limits.max_rate_k_per_s is None or node.id not in index:
            continue
        limit = node.limits.max_rate_k_per_s * SECONDS_PER_MINUTE
        rate = float(rates[index[node.id]])
        if rate > limit:
            msg = (f"case '{cid}', node '{node.id}': rate {rate:.3g} C/min above "
                   f"max_rate_c_per_min {limit:.3g}.")  # fmt: skip
            out.append(_find("E7", source, cid, msg))
    return out


def rule_e8(solution: CaseSolution, source: str) -> list[Finding]:
    """E8: an ``until_settled`` transient that stopped at ``max_orbits``.

    Inputs: solution (CaseSolution); source (str).
    Outputs: list[Finding]: at most one, listing each unsettled diffusion node with its
        remaining distance ``max(|d_max|, |d_min|)`` of the last orbit, K.
    """
    if not isinstance(solution, TransientSolution):
        return []
    run = solution.run
    if run.stopped is not Stopped.MAX_ORBITS or run.d_max_k is None or run.d_min_k is None:
        return []
    assert run.settle_orbit is not None
    dist = np.maximum(np.abs(run.d_max_k[-1]), np.abs(run.d_min_k[-1]))  # (N,)
    mask = _diffusion(solution.problem.network) & (run.settle_orbit == 0)
    parts = [f"{run.node_names[i]} {float(dist[i]):.3g} K" for i in np.flatnonzero(mask)]
    cid = solution.case.id
    msg = (f"case '{cid}': not settled after {run.orbits_run} orbits (max_orbits); "
           f"remaining distance: {', '.join(parts) or 'none'}.")  # fmt: skip
    return [_find("E8", source, cid, msg)]


def _skip(source: str, bound_id: str, case_id: str, why: str) -> Finding:
    """The INFO finding of a B1 comparison that is not made.

    Inputs: source (str); bound_id, case_id (str); why (str). Outputs: Finding.
    """
    msg = f"bound '{bound_id}' is not compared with case '{case_id}': {why}."
    return Finding("B1", B1_SKIPPED, case_path(source, case_id), msg)


def _dominates(bound: EnvParams, case: EnvParams, hot: bool) -> bool:
    """True when a flux set of the bound dominates the flux set of the case.

    Inputs: bound, case (EnvParams): resolved flux sets; hot (bool).
    Outputs: bool: hot: solar, albedo and OLR each at least the case's; cold: OLR at most.
    """
    if hot:
        return (
            bound.solar_w_per_m2 >= case.solar_w_per_m2
            and bound.albedo >= case.albedo
            and bound.olr_w_per_m2 >= case.olr_w_per_m2
        )
    return bound.olr_w_per_m2 <= case.olr_w_per_m2


def _mode_power(graph: Graph, mode: str, names: tuple[str, ...]) -> FloatArray:
    """Power of a mode per node; ``off`` is zero. Outputs: FloatArray (N,), W."""
    if mode == OFF_MODE:
        return np.zeros(len(names), dtype=np.float64)
    return node_power(graph, mode, names)


def _boundary_reason(bound: Network, case: Network, hot: bool) -> str | None:
    """Why the boundary temperatures of the bound do not dominate, None when they do.

    Inputs: bound, case (Network); hot (bool). Outputs: str | None.
    """
    if _names(bound) != _names(case):
        return "the networks have other nodes"
    for b, c in zip(bound.nodes, case.nodes, strict=True):
        if not (b.boundary and c.boundary):
            continue
        ok = b.temp_k >= c.temp_k if hot else b.temp_k <= c.temp_k
        if not ok:
            return (f"the boundary temperature of node '{b.name}' ({k_to_c(b.temp_k):.2f} C) "
                    f"does not dominate that of the case ({k_to_c(c.temp_k):.2f} C)")  # fmt: skip
    return None


def _power_reason(
    bound: BoundSolution, solution: Timed, graph: Graph, study: Study, hot: bool
) -> str | None:
    """Why the power of the bound's mode does not dominate the case, None when it does.

    Inputs: bound (BoundSolution); solution (Timed); graph (Graph); study (Study);
        hot (bool). Outputs: str | None.
    """
    names = _names(solution.problem.network)
    mode = bound.case.mode if bound.case.mode is not None else OFF_MODE
    p_bound = _mode_power(graph, mode, names)  # np.ndarray[float64, (N,)]
    schedule = study.schedules.get(solution.point.schedule or "")
    if schedule is None:
        return f"schedule '{solution.point.schedule}' is not in the study"
    for case_mode in schedule.modes() or (OFF_MODE,):
        p_case = _mode_power(graph, case_mode, names)  # np.ndarray[float64, (N,)]
        bad = p_bound < p_case if hot else p_bound > p_case
        if bool(np.any(bad)):
            node = names[int(np.flatnonzero(bad)[0])]
            word = "below" if hot else "above"
            return (f"on node '{node}' the power of mode '{mode}' is {word} that of mode "
                    f"'{case_mode}' of schedule '{schedule.id}'")  # fmt: skip
    return None


def _b1_conditions(
    bound: BoundSolution, solution: Timed, graph: Graph, study: Study
) -> tuple[str | None, tuple[BoundSolve, ...]]:
    """The first B1 condition that fails, and the dominating flux sets of the bound.

    Inputs: bound (BoundSolution); solution (Timed); graph (Graph); study (Study).
    Outputs: (reason or None, dominating BoundSolve records).
    """
    b, c = bound.case, solution.case
    hot = b.kind is CaseKind.BOUND_HOT
    if b.attitude != c.attitude or b.orientation != c.orientation:
        return "the attitude or orientation differs", ()
    beta = solution.point.beta_deg
    if hot and not any(abs(x - beta) <= BETA_TOL_DEG for x in hot_betas(b)):
        return f"beta {beta:g} deg is not one of the betas of the bound", ()
    case_flux = flux_params(study, solution.point.flux)
    dominating = tuple(
        s for s in bound.solves if _dominates(flux_params(study, s.flux), case_flux, hot)
    )
    if not dominating:
        return f"no flux set of the bound dominates flux set '{solution.point.flux}'", ()
    reason = _boundary_reason(dominating[0].problem.network, solution.problem.network, hot)
    if reason is None:
        reason = _power_reason(bound, solution, graph, study, hot)
    return reason, dominating


def rule_b1(
    bound: BoundSolution,
    solution: CaseSolution,
    graph: Graph,
    study: Study,
    configs: Configs,
    source: str,
) -> list[Finding]:
    """B1: the peaks of an orbit or a transient against one bound case (spec 3.1).

    Inputs: bound (BoundSolution); solution (CaseSolution): only orbit and transient are
        compared; graph (Graph); study (Study); configs (Configs): ``checks.bound_tol_k``;
        source (str).
    Outputs: list[Finding].
    Notes:
        - A pair of another environment or pose gives nothing. Otherwise the conditions
          are tested in this order: attitude and orientation; (hot) the case beta is one
          of the bound's betas within ``BETA_TOL_DEG``; at least one flux set of the bound
          dominates the case's; the boundary temperatures of the bound's side dominate
          on every boundary node; the power of the bound's mode dominates every mode of
          the case's schedule on every node. The first that fails gives one INFO
          (``B1_SKIPPED``) and no comparison.
        - Each dominating flux set is compared on its own, with branch 0 of its steady
          state; a flux set whose branch 0 did not converge is skipped (E2 reports it).
        - ERROR for each diffusion node whose peak is above the hot bound, or below the
          cold bound, by more than ``bound_tol_k``.
        - Transient: the peaks are the run maximum and minimum. A flux set is compared
          only when the start state is inside its bound on every diffusion node (within
          ``bound_tol_k``); the flux sets where it is not are named in one INFO.
    """
    if not isinstance(solution, (OrbitSolution, TransientSolution)):
        return []
    b, c = bound.case, solution.case
    if b.environment != c.environment or b.pose != c.pose:
        return []
    reason, dominating = _b1_conditions(bound, solution, graph, study)
    if reason is not None:
        return [_skip(source, b.id, c.id, reason)]
    hot = b.kind is CaseKind.BOUND_HOT
    tol = configs.checks.bound_tol_k
    peaks = peaks_k(solution)
    assert peaks is not None
    peak = peaks[0] if hot else peaks[1]
    network = solution.problem.network
    mask = _diffusion(network)
    word = "hot" if hot else "cold"
    out: list[Finding] = []
    outside: list[str] = []
    for s in dominating:
        if not s.branches[0].converged:
            continue
        t_bound = s.branches[0].temps_k  # np.ndarray[float64, (N,)]
        if isinstance(solution, TransientSolution):
            gap = solution.start_k - t_bound if hot else t_bound - solution.start_k
            if bool(np.any(gap[mask] > tol)):
                outside.append(f"'{s.flux}'")
                continue
        excess = peak - t_bound if hot else t_bound - peak  # np.ndarray[float64, (N,)]
        for i in np.flatnonzero(mask & (excess > tol)):
            msg = (f"case '{c.id}', node '{network.nodes[i].name}': peak "
                   f"{k_to_c(float(peak[i])):.3f} C is {float(excess[i]):.4g} K "
                   f"{'above' if hot else 'below'} the {word} bound '{b.id}' "
                   f"(flux set '{s.flux}').")  # fmt: skip
            out.append(_find("B1", source, c.id, msg))
    if outside:
        why = f"the start state is outside the {word} bound of flux set {', '.join(outside)}"
        out.append(_skip(source, b.id, c.id, why))
    return out


def case_findings(
    solutions: Mapping[str, CaseSolution],
    graph: Graph,
    environments: Mapping[str, Environment],
    study: Study,
    configs: Configs,
    source: str,
) -> list[Finding]:
    """Every result rule on the solutions of one case file (see module notes).

    Inputs: solutions (Mapping[str, CaseSolution]): by case id, in file order; graph
        (Graph); environments (Mapping[str, Environment]): by name; study (Study);
        configs (Configs); source (str): case file name for the object paths.
    Outputs: list[Finding]: per case E1 to E8, then B1 against each bound case.
    """
    bounds: Sequence[BoundSolution] = [
        s for s in solutions.values() if isinstance(s, BoundSolution)
    ]
    out: list[Finding] = []
    for solution in solutions.values():
        env_name = solution.case.environment
        env = environments.get(env_name) if env_name is not None else None
        out += rule_e1(solution, configs, source)
        out += rule_e2(solution, configs, source)
        out += rule_e3(solution, source)
        out += rule_e4(solution, source)
        out += rule_e5(solution, graph, env, source)
        out += rule_e6(solution, configs, source)
        out += rule_e7(solution, graph, source)
        out += rule_e8(solution, source)
        for bound in bounds:
            out += rule_b1(bound, solution, graph, study, configs, source)
    return out
