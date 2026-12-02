"""Tests of tcs.cases.solve_case: one case of each kind, starts, stops and failures."""

import dataclasses
import json
import pickle
from typing import Any

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.bounds import bound_fluxes
from tcs.cases.envload import ViewStore
from tcs.cases.point import schedule_duty
from tcs.cases.settle import Stopped
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    TransientSolution,
    end_state_k,
    peaks_k,
    solve_case,
)
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.settings import Configs
from tcs.types import Side, c_to_k

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip


def _cases(*cases: dict[str, Any]) -> dict[str, CaseDef]:
    """Resolved cases by id of a case file made of the given entries."""
    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, "t.json")
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


def _tr(cid: str, start: dict[str, Any], stop: dict[str, Any]) -> dict[str, Any]:
    """A transient like orbit o."""
    return {"id": cid, "kind": "transient", "like": "o", "start": start, **stop}


def _solve_all(
    setup: EnvSetup, cases: dict[str, CaseDef], configs: Configs,
    state: dict[str, float] | None = None,
) -> dict[str, CaseSolution]:  # fmt: skip
    """Solve the cases in file order (they are written in a valid order)."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for cid, case in cases.items():
        out[cid] = solve_case(asm, case, configs, out, state)
    return out


def test_bounds_give_one_solve_per_flux_set(chain_setup: EnvSetup, configs: Configs) -> None:
    """A hot bound has one solve per high flux set, a cold bound one per low flux set."""
    cases = _cases(
        {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0, 30]},
        {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    )
    sols = _solve_all(chain_setup, cases, configs)
    hot, cold = sols["hot"], sols["cold"]
    assert isinstance(hot, BoundSolution) and isinstance(cold, BoundSolution)
    study = chain_setup.study
    assert tuple(s.flux for s in hot.solves) == bound_fluxes(study, Side.HIGH)
    assert tuple(s.flux for s in cold.solves) == bound_fluxes(study, Side.LOW)
    assert all(s.envelope is not None for s in hot.solves)
    assert all(s.envelope is None for s in cold.solves)
    a = 0
    hot_a = hot.solves[0].branches[0].temps_k[a]
    assert hot_a == pytest.approx(c_to_k(20.0) + 10.0 / 0.25 + 10.0 / 0.5, abs=1e-6)
    assert cold.solves[0].branches[0].temps_k[a] == pytest.approx(c_to_k(0.0), abs=1e-6)
    assert end_state_k(hot) is None and peaks_k(hot) is None


def test_orbit_and_transient_starts(chain_setup: EnvSetup, configs: Configs) -> None:
    """Orbit, then transients from each start form and with each stop form."""
    cases = _cases(
        ORBIT,
        _tr("uni", {"uniform_c": 20.0}, {"duration_h": 0.5}),
        _tr("end", {"end_of": "o"}, {"duration_orbits": 1}),
        _tr("chain", {"end_of": "end"}, {"duration_h": 0.25}),
        _tr("state", {"state_file": "s.json", "default_c": 5.0}, {"duration_h": 0.25}),
        _tr("settle", {"end_of": "o"}, {"until_settled": {"reference": "o"}}),
    )
    sols = _solve_all(chain_setup, cases, configs, {"a": 30.0, "nothing": 1.0})
    o = sols["o"]
    assert isinstance(o, OrbitSolution) and o.result.converged
    assert o.point.duty == schedule_duty(chain_setup.study, "win")
    uni, end, chain, state, settle = (sols[k] for k in ("uni", "end", "chain", "state", "settle"))
    assert isinstance(uni, TransientSolution)
    np.testing.assert_array_equal(uni.start_k, np.full(4, c_to_k(20.0)))
    assert uni.run.duration_s == pytest.approx(1800.0)
    assert isinstance(end, TransientSolution)
    np.testing.assert_array_equal(end.start_k, o.result.series.temps_k[-1])
    assert end.run.duration_s == pytest.approx(o.problem.plan.period_s)
    assert end.run.orbits_run == 1 and end.run.stopped is Stopped.DURATION
    assert isinstance(chain, TransientSolution)
    np.testing.assert_array_equal(chain.start_k, end.run.final_k)
    assert isinstance(state, TransientSolution)
    names = [n.name for n in state.problem.network.nodes]
    expected = [c_to_k(30.0) if n == "a" else c_to_k(5.0) for n in names]
    np.testing.assert_array_equal(state.start_k, expected)
    assert isinstance(settle, TransientSolution)
    assert settle.run.stopped is Stopped.SETTLED
    assert settle.problem is o.problem
    assert settle.run.orbits_run == configs.transient.settle_confirm_orbits
    np.testing.assert_array_equal(end_state_k(settle), settle.run.final_k)
    peaks = peaks_k(settle)
    assert peaks is not None
    np.testing.assert_array_equal(peaks[0], settle.run.totals.t_max_k)


def test_reference_failure_blocks_the_transient(chain_setup: EnvSetup, configs: Configs) -> None:
    """A Failed or unconverged reference gives Failed with blocked_by, without a solve."""
    cases = _cases(ORBIT, _tr("t", {"end_of": "o"}, {"until_settled": {"reference": "o"}}))
    asm = Assembler(chain_setup, ViewStore())
    deps: dict[str, CaseSolution] = {"o": Failed(cases["o"], "boom", None)}
    res = solve_case(asm, cases["t"], configs, deps, None)
    assert isinstance(res, Failed) and res.blocked_by == "o" and "'o'" in res.error
    orbit = solve_case(asm, cases["o"], configs, {}, None)
    assert isinstance(orbit, OrbitSolution)
    stuck = dataclasses.replace(orbit, result=dataclasses.replace(orbit.result, converged=False))
    res = solve_case(asm, cases["t"], configs, {"o": stuck}, None)
    assert isinstance(res, Failed) and res.blocked_by == "o"
    res = solve_case(asm, cases["t"], configs, {}, None)
    assert isinstance(res, Failed) and res.blocked_by == "o"


def test_solver_errors_become_failed(chain_setup: EnvSetup, configs: Configs) -> None:
    """A step that cannot converge, and a state file that was not read, give Failed."""
    cases = _cases(
        ORBIT,
        _tr("hot", {"uniform_c": 150.0}, {"duration_h": 0.5}),
        _tr("state", {"state_file": "s.json", "default_c": 5.0}, {"duration_h": 0.25}),
    )
    tight = dataclasses.replace(
        configs.integrator, max_iterations_per_step=1, max_split_depth=0, max_step_k=1e-3
    )
    stiff = dataclasses.replace(configs, integrator=tight)
    asm = Assembler(chain_setup, ViewStore())
    res = solve_case(asm, cases["hot"], stiff, {}, None)
    assert isinstance(res, Failed) and res.blocked_by is None
    assert "did not converge" in res.error
    res = solve_case(asm, cases["state"], configs, {}, None)
    assert isinstance(res, Failed) and res.blocked_by is None and "state file" in res.error


def test_solutions_pickle(chain_setup: EnvSetup, configs: Configs) -> None:
    """Every kind of solution survives pickle.dumps and loads."""
    cases = _cases(
        {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0},
        ORBIT,
        _tr("t", {"end_of": "o"}, {"duration_orbits": 1, "history": True}),
    )
    sols = _solve_all(chain_setup, cases, configs)
    sols["f"] = Failed(cases["o"], "x", "o")
    back = pickle.loads(pickle.dumps(sols))
    assert set(back) == set(sols)
    hot, orbit, tr = back["hot"], back["o"], back["t"]
    assert isinstance(hot, BoundSolution) and isinstance(orbit, OrbitSolution)
    assert isinstance(tr, TransientSolution) and tr.run.history is not None
    first = sols["hot"]
    assert isinstance(first, BoundSolution)
    np.testing.assert_array_equal(hot.solves[0].branches[0].temps_k,
                                  first.solves[0].branches[0].temps_k)  # fmt: skip
    assert hot.case == first.case
    np.testing.assert_array_equal(end_state_k(orbit), end_state_k(sols["o"]))
    np.testing.assert_array_equal(tr.run.final_k, end_state_k(sols["t"]))
    assert back["f"] == sols["f"]
