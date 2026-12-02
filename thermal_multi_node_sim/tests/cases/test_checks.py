"""Tests of tcs.cases.checks: rules E1 to E8 and B1 on solved cases."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.checks import case_findings, rule_b1
from tcs.cases.envload import ViewStore
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    TransientSolution,
    solve_case,
)
from tcs.cases.steady import SteadyBranch
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import cases_from_text
from tcs.settings import Configs
from tcs.types import Attitude, Finding, Severity, c_to_k

SRC = "t.json"
CHAIN: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {"id": "o", "kind": "orbit", "beta_deg": 0.0, "flux": "bench_low",
                         "schedule": "win", "life": "bol"}  # fmt: skip


def _cases(*cases: dict[str, Any]) -> dict[str, CaseDef]:
    """Resolved cases by id of a case file made of the given entries."""
    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, SRC)
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


def _solve(setup: EnvSetup, cases: dict[str, CaseDef], configs: Configs) -> dict[str, CaseSolution]:
    """Solve the cases in file order."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for cid, case in cases.items():
        out[cid] = solve_case(asm, case, configs, out, None)
    return out


def _tr(cid: str, start_c: float, stop: dict[str, Any]) -> dict[str, Any]:
    """A transient like orbit o from a uniform start."""
    return {"id": cid, "kind": "transient", "like": "o", "start": {"uniform_c": start_c}, **stop}


def _chain(setup: EnvSetup, configs: Configs, *extra: dict[str, Any]) -> dict[str, CaseSolution]:
    """Hot and cold bound, orbit o and a transient from its end on the chain bench."""
    cases = _cases(
        {**CHAIN, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0.0, 30.0]},
        {**CHAIN, "id": "cold", "kind": "bound_cold", "mode": "off"},
        {**CHAIN, **ORBIT},
        {"id": "t", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_orbits": 1},
        *extra,
    )  # fmt: skip
    return _solve(setup, cases, configs)


def _check(
    setup: EnvSetup, sols: dict[str, CaseSolution], configs: Configs, graph: Graph | None = None
) -> list[Finding]:
    """case_findings of a bench."""
    g = setup.graph if graph is None else graph
    return case_findings(sols, g, {setup.env.name: setup.env}, setup.study, configs, SRC)


def _rules(found: list[Finding]) -> list[tuple[str, Severity, str]]:
    """Rule, severity and object of each finding."""
    return [(f.rule, f.severity, f.obj) for f in found]


def _bound(sol: CaseSolution) -> BoundSolution:
    """Narrow to a bound solution."""
    assert isinstance(sol, BoundSolution)
    return sol


def _orbit(sol: CaseSolution) -> OrbitSolution:
    """Narrow to an orbit solution."""
    assert isinstance(sol, OrbitSolution)
    return sol


def _transient(sol: CaseSolution) -> TransientSolution:
    """Narrow to a transient solution."""
    assert isinstance(sol, TransientSolution)
    return sol


def _first_branch(bound: BoundSolution, branch: SteadyBranch) -> BoundSolution:
    """The bound with branch 0 of its first flux set replaced."""
    s0 = bound.solves[0]
    return replace(bound, solves=(replace(s0, branches=(branch, *s0.branches[1:])),
                                  *bound.solves[1:]))  # fmt: skip


def _set_bound(bound: BoundSolution, temps_k: np.ndarray) -> BoundSolution:
    """The bound with branch 0 of every flux set replaced by the given temperatures."""
    solves = tuple(
        replace(s, branches=(replace(s.branches[0], temps_k=temps_k), *s.branches[1:]))
        for s in bound.solves
    )
    return replace(bound, solves=solves)


def test_good_solutions_are_silent(chain_setup: EnvSetup, configs: Configs) -> None:
    """Bounds, an orbit and a transient of the chain bench give no finding."""
    assert _check(chain_setup, _chain(chain_setup, configs), configs) == []


def test_e1_energy_imbalance(chain_setup: EnvSetup, configs: Configs) -> None:
    """E1 for an orbit, a transient and a bound branch with a large imbalance."""
    sols = _chain(chain_setup, configs)
    o, t, hot = _orbit(sols["o"]), _transient(sols["t"]), _bound(sols["hot"])
    sols["o"] = replace(o, result=replace(o.result, series=replace(o.result.series, imbalance=0.1)))
    sols["t"] = replace(t, run=replace(t.run, totals=replace(t.run.totals, imbalance=0.1)))
    sols["hot"] = _first_branch(hot, replace(hot.solves[0].branches[0], imbalance=0.1))
    found = _rules(_check(chain_setup, sols, configs))
    err = Severity.ERROR
    assert found == [("E1", err, f"{SRC}:cases[hot]"), ("E1", err, f"{SRC}:cases[o]"),
                     ("E1", err, f"{SRC}:cases[t]")]  # fmt: skip


def test_e2_failed_and_unconverged(chain_setup: EnvSetup, configs: Configs) -> None:
    """E2 names a blocked case and its blocker; unconverged bounds and orbits are E2."""
    sols = _chain(chain_setup, configs)
    o, cold = _orbit(sols["o"]), _bound(sols["cold"])
    sols["o"] = replace(o, result=replace(o.result, converged=False))
    s0 = cold.solves[0]
    sols["cold"] = _first_branch(cold, replace(s0.branches[0], converged=False))
    sols["t"] = Failed(sols["t"].case, "case 'o' did not converge", "o")
    found = [f for f in _check(chain_setup, sols, configs) if f.rule == "E2"]
    assert [f.obj for f in found] == [f"{SRC}:cases[{c}]" for c in ("cold", "o", "t")]
    assert all(f.severity is Severity.ERROR for f in found)
    assert "'t'" in found[2].message and "'o'" in found[2].message
    assert str(configs.orbit.max_orbits) in found[1].message
    assert s0.flux in found[0].message


def test_e3_bookkeeping(chain_setup: EnvSetup, configs: Configs) -> None:
    """E3 for a problem with a large bookkeeping error."""
    sols = _chain(chain_setup, configs)
    o = _orbit(sols["o"])
    sols["o"] = replace(o, problem=replace(o.problem, e3_error=1e-6))
    assert _rules(_check(chain_setup, sols, configs)) == [("E3", Severity.ERROR, f"{SRC}:cases[o]")]


def test_e4_temperature_range(chain_setup: EnvSetup, configs: Configs) -> None:
    """E4 for a bound branch below 3 K, naming the node."""
    sols = _chain(chain_setup, configs)
    hot = _bound(sols["hot"])
    s0 = hot.solves[0]
    temps = s0.branches[0].temps_k.copy()
    temps[1] = 2.0
    sols["hot"] = _first_branch(hot, replace(s0.branches[0], temps_k=temps))
    found = [f for f in _check(chain_setup, sols, configs) if f.rule == "E4"]
    assert len(found) == 1 and found[0].severity is Severity.ERROR and "'b'" in found[0].message


def test_e5_finish_min_temp(chain_setup: EnvSetup, configs: Configs) -> None:
    """E5 names the node and the finish for orbit and transient, not for a bound."""
    sols = _chain(chain_setup, configs)
    graph = chain_setup.graph
    dead = replace(graph.finishes["dead"], min_temp_k=c_to_k(50.0))
    cold_graph = replace(graph, finishes={**graph.finishes, "dead": dead})
    found = _check(chain_setup, sols, configs, cold_graph)
    assert _rules(found) == [("E5", Severity.INFO, f"{SRC}:cases[o]"),
                             ("E5", Severity.INFO, f"{SRC}:cases[t]")]  # fmt: skip
    assert "'b'" in found[0].message and "'dead'" in found[0].message
    assert "50.00 C" in found[0].message


def test_e6_mean_against_orbit_mean_state(chain_setup: EnvSetup, configs: Configs) -> None:
    """E6 for an orbit whose time mean is far from the orbit-mean state."""
    sols = _chain(chain_setup, configs)
    o = _orbit(sols["o"])
    series = replace(o.result.series, t_mean_k=o.result.series.t_mean_k + 5.0)
    sols["o"] = replace(o, result=replace(o.result, series=series))
    found = _rules(_check(chain_setup, sols, configs))
    assert found == [("E6", Severity.WARN, f"{SRC}:cases[o]")] * 2


def test_e7_rate_limit(chain_setup: EnvSetup, configs: Configs) -> None:
    """E7 for orbit and transient when node a has a tiny rate limit."""
    sols = _chain(chain_setup, configs)
    graph = chain_setup.graph
    a = graph.nodes[0]
    assert a.limits is not None
    slow = replace(a, limits=replace(a.limits, max_rate_k_per_s=1e-9))
    found = _check(chain_setup, sols, configs, replace(graph, nodes=(slow, *graph.nodes[1:])))
    assert _rules(found) == [("E7", Severity.INFO, f"{SRC}:cases[o]"),
                             ("E7", Severity.INFO, f"{SRC}:cases[t]")]  # fmt: skip
    assert "'a'" in found[0].message


def test_e8_not_settled(chain_setup: EnvSetup, configs: Configs) -> None:
    """E8 lists the unsettled nodes of a run stopped at max_orbits; a settled run is silent."""
    extra = (_tr("far", 100.0, {"until_settled": {"reference": "o", "max_orbits": 1}}),
             {"id": "near", "kind": "transient", "like": "o", "start": {"end_of": "o"},
              "until_settled": {"reference": "o"}})  # fmt: skip
    sols = _chain(chain_setup, configs, *extra)
    found = [f for f in _check(chain_setup, sols, configs) if f.rule == "E8"]
    assert [(f.severity, f.obj) for f in found] == [(Severity.WARN, f"{SRC}:cases[far]")]
    assert "a " in found[0].message and "b " in found[0].message and "sink" not in found[0].message


def test_b1_holds_and_fails_on_a_real_bench(corner_setup: EnvSetup, configs: Configs) -> None:
    """A real hot bound brackets the corner orbit; the bound made too low is an ERROR."""
    place = {"environment": "sun", "pose": "p", "attitude": "XVV_POS"}
    cases = _cases(
        {**place, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0.0, 60.0]},
        {**place, "id": "cold", "kind": "bound_cold", "mode": "off"},
        {**place, **ORBIT, "beta_deg": 60.0},
    )
    sols = _solve(corner_setup, cases, configs)
    found = _check(corner_setup, sols, configs)
    assert [f for f in found if f.rule == "B1"] == []
    peak = _orbit(sols["o"]).result.t_max_k
    low = _set_bound(_bound(sols["hot"]), peak - 1.0)
    graph, study = corner_setup.graph, corner_setup.study
    found = rule_b1(low, sols["o"], graph, study, configs, SRC)
    assert found and all(f.severity is Severity.ERROR for f in found)
    assert {f.obj for f in found} == {f"{SRC}:cases[o]"}
    assert any("'wall'" in f.message for f in found)
    assert any("'floor'" in f.message for f in found)
    assert all("'hot'" in f.message and "above" in f.message for f in found)


def test_b1_each_failed_condition_gives_one_info(chain_setup: EnvSetup, configs: Configs) -> None:
    """Each condition that fails gives exactly one INFO and no comparison."""
    sols = _chain(chain_setup, configs)
    hot, o = _bound(sols["hot"]), sols["o"]
    low = _set_bound(hot, hot.solves[0].branches[0].temps_k - 50.0)
    graph, study = chain_setup.graph, chain_setup.study
    sink = 2
    nodes = list(low.solves[0].problem.network.nodes)
    nodes[sink] = replace(nodes[sink], temp_k=c_to_k(-10.0))
    s0 = low.solves[0]
    cold_sink = replace(s0.problem, network=replace(s0.problem.network, nodes=tuple(nodes)))
    variants = {
        "beta": replace(low, case=replace(hot.case, beta_search_deg=(30.0,))),
        "no flux set": replace(low, solves=tuple(s for s in low.solves if s.flux == "bench_high")),
        "boundary temperature": replace(low, solves=(replace(s0, problem=cold_sink),)),
        "power": replace(low, case=replace(hot.case, mode="off")),
        "attitude": replace(low, case=replace(hot.case, attitude=Attitude.XVV_NEG)),
    }
    for words, bound in variants.items():
        found = rule_b1(bound, o, graph, study, configs, SRC)
        assert len(found) == 1, (words, found)
        assert found[0].rule == "B1" and found[0].severity is Severity.INFO
        assert words in found[0].message
    assert all(f.severity is Severity.ERROR for f in rule_b1(low, o, graph, study, configs, SRC))
    other_pose = replace(low, case=replace(hot.case, pose="q"))
    assert rule_b1(other_pose, o, graph, study, configs, SRC) == []


def _widen(sol: CaseSolution, delta_k: float) -> TransientSolution:
    """The transient with its run peaks moved outward by delta_k."""
    t = _transient(sol)
    totals = replace(t.run.totals, t_max_k=t.run.totals.t_max_k + delta_k,
                     t_min_k=t.run.totals.t_min_k - delta_k)  # fmt: skip
    return replace(t, run=replace(t.run, totals=totals))


def test_b1_transient_start_outside_the_hot_bound(chain_setup: EnvSetup, configs: Configs) -> None:
    """A start above the hot bound: INFO for the hot side, the cold side still compared."""
    sols = _chain(chain_setup, configs, _tr("hot_start", 100.0, {"duration_h": 0.25}))
    tr = _widen(sols["hot_start"], 100.0)
    graph, study = chain_setup.graph, chain_setup.study
    hot = rule_b1(_bound(sols["hot"]), tr, graph, study, configs, SRC)
    assert [(f.rule, f.severity) for f in hot] == [("B1", Severity.INFO)]
    assert "start state is outside the hot bound" in hot[0].message
    cold = rule_b1(_bound(sols["cold"]), tr, graph, study, configs, SRC)
    assert cold and all(f.severity is Severity.ERROR and "below" in f.message for f in cold)


def test_b1_transient_start_inside(chain_setup: EnvSetup, configs: Configs) -> None:
    """A start inside both bounds: both sides compared."""
    sols = _chain(chain_setup, configs, _tr("mid", 10.0, {"duration_h": 0.25}))
    graph, study = chain_setup.graph, chain_setup.study
    assert [f for f in _check(chain_setup, sols, configs) if f.rule == "B1"] == []
    tr = _widen(sols["mid"], 100.0)
    for side in ("hot", "cold"):
        found = rule_b1(_bound(sols[side]), tr, graph, study, configs, SRC)
        assert found and all(f.severity is Severity.ERROR for f in found)
        assert any("node 'a'" in f.message for f in found)
        assert any("node 'b'" in f.message for f in found)
    assert np.all(_transient(sols["mid"]).start_k[:2] == c_to_k(10.0))
