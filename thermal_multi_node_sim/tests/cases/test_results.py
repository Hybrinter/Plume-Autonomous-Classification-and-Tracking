"""Tests of tcs.cases.results: the cells of summary.csv for each case kind."""

import dataclasses
import json
from typing import Any

import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.bounds import bound_fluxes
from tcs.cases.envload import ViewStore
from tcs.cases.results import orientation_word, summary_rows
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    TransientSolution,
    solve_case,
)
from tcs.inputs.case_schema import CaseDef, LvlhDirection, Orientation, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.report.limits import Regime
from tcs.report.tables import SummaryRow
from tcs.settings import Configs
from tcs.types import Side, k_to_c

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip
NODES = ["a", "b", "tray"]


def _cases(*cases: dict[str, Any]) -> list[CaseDef]:
    """Resolved cases of a case file made of the entries."""
    entries = [{"title": c["id"], **c} for c in cases]
    loaded = cases_from_text(json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries}),
                             "t.json")  # fmt: skip
    assert loaded.value is not None, loaded.findings
    return list(resolve_cases(loaded.value))


def _solve(setup: EnvSetup, configs: Configs, *entries: dict[str, Any]) -> dict[str, CaseSolution]:
    """Solve the cases in file order (written in a valid order)."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for case in _cases(*entries):
        out[case.id] = solve_case(asm, case, configs, out, None)
    return out


def _rows(setup: EnvSetup, sols: dict[str, CaseSolution]) -> list[SummaryRow]:
    """Summary rows of the solutions."""
    return summary_rows(sols, setup.graph, {setup.env.name: setup.env}, setup.study)


def test_bound_rows(tray_setup: EnvSetup, configs: Configs) -> None:
    """A bound: one row per flux set of its side and node; bound cells only; empty
    margins; limits of the regime; envelope cells on the hot bound only."""
    sols = _solve(
        tray_setup, configs,
        {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0, 30]},
        {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    )  # fmt: skip
    rows = _rows(tray_setup, sols)
    high = bound_fluxes(tray_setup.study, Side.HIGH)
    low = bound_fluxes(tray_setup.study, Side.LOW)
    assert len(rows) == len(NODES) * (len(high) + len(low))
    hot = [r for r in rows if r.case == "hot"]
    assert [(r.flux, r.node) for r in hot] == [(f, n) for f in high for n in NODES]
    hot_sol = sols["hot"]
    assert isinstance(hot_sol, BoundSolution)
    solve = hot_sol.solves[0]
    a = hot[0]
    assert a.t_max_c == a.t_min_c == pytest.approx(k_to_c(float(solve.branches[0].temps_k[0])))
    assert a.mode == "on" and a.regime is Regime.OPERATING and a.converged is True
    assert (a.limit_cold_c, a.limit_hot_c) == pytest.approx((0.0, 70.0))
    assert a.margin_cold_k is None and a.margin_hot_k is None
    assert a.energy_imbalance == solve.branches[0].imbalance
    assert a.q_mount_mean_w == a.q_mount_max_w == solve.branches[0].q_mount_w
    env = solve.envelope
    assert env is not None
    assert a.envelope_load_w == float(env.loads_w[0])
    assert a.envelope_beta_deg == float(env.beta_deg[0])
    assert a.envelope_angle_deg == float(env.angle_deg[0])
    empty = (a.life, a.beta_deg, a.schedule, a.duty, a.t_mean_c, a.t_orbit_mean_c,
             a.max_rate_c_per_min, a.orbits, a.settle_orbit, a.settle_time_h)  # fmt: skip
    assert empty == (None,) * len(empty)
    assert (a.attitude, a.orientation, a.orientation_index, a.pose) == ("XVV_POS", None, None, "p")
    tray = hot[2]
    assert tray.limit_cold_c is None and tray.limit_hot_c is None
    cold = [r for r in rows if r.case == "cold"]
    assert [r.flux for r in cold[:: len(NODES)]] == list(low)
    assert cold[0].regime is Regime.SURVIVAL and cold[0].mode == "off"
    assert cold[0].envelope_load_w is None and cold[0].margin_cold_k is None


def test_orbit_rows(tray_setup: EnvSetup, configs: Configs) -> None:
    """An orbit: peaks, means, orbit-mean state, rate, margins, orbits, converged."""
    sols = _solve(tray_setup, configs, ORBIT)
    rows = _rows(tray_setup, sols)
    orbit = sols["o"]
    assert isinstance(orbit, OrbitSolution)
    res = orbit.result
    assert [r.node for r in rows] == NODES
    a = rows[0]
    assert a.t_max_c == pytest.approx(k_to_c(float(res.t_max_k[0])))
    assert a.t_min_c == pytest.approx(k_to_c(float(res.t_min_k[0])))
    assert a.t_mean_c == pytest.approx(k_to_c(float(res.series.t_mean_k[0])))
    assert a.t_orbit_mean_c == pytest.approx(k_to_c(float(res.branches[0].temps_k[0])))
    assert a.max_rate_c_per_min == float(res.series.rate_k_per_min[0])
    assert a.margin_cold_k == pytest.approx(a.t_min_c - 0.0)
    assert a.margin_hot_k == pytest.approx(70.0 - a.t_max_c)
    assert (a.converged, a.orbits) == (res.converged, res.orbits)
    assert (a.life, a.beta_deg, a.schedule, a.flux) == ("bol", 0.0, "win", "bench_low")
    assert a.duty == orbit.point.duty and a.mode is None and a.regime is Regime.OPERATING
    assert a.settle_orbit is None and a.envelope_load_w is None
    mount = res.series.q_mount_w
    assert mount is not None and (a.q_mount_mean_w, a.q_mount_max_w) == mount
    assert rows[2].margin_cold_k is None


def test_transient_rows(tray_setup: EnvSetup, configs: Configs) -> None:
    """Transients: run peaks and means; settle cells only for until_settled, empty for a
    node that did not settle; a failed case gives no rows."""
    sols = _solve(
        tray_setup, configs, ORBIT,
        {"id": "s", "kind": "transient", "like": "o", "start": {"uniform_c": 20.0},
         "until_settled": {"reference": "o"}},
        {"id": "short", "kind": "transient", "like": "o", "start": {"uniform_c": 40.0},
         "until_settled": {"reference": "o", "max_orbits": 1}},
        {"id": "d", "kind": "transient", "like": "o", "start": {"uniform_c": 20.0},
         "duration_h": 1.0, "schedule": "off"},
    )  # fmt: skip
    sols["gone"] = Failed(dataclasses.replace(_cases(ORBIT)[0], id="gone"), "boom", None)
    rows = _rows(tray_setup, sols)
    assert {r.case for r in rows} == {"o", "s", "short", "d"}
    settle = sols["s"]
    assert isinstance(settle, TransientSolution) and settle.run.settle_orbit is not None
    s_rows = [r for r in rows if r.case == "s"]
    period = settle.problem.plan.period_s
    for i, row in zip(settle.problem.outputs, s_rows, strict=True):
        orbit = int(settle.run.settle_orbit[i])
        assert row.settle_orbit == orbit and orbit >= 1
        assert row.settle_time_h == pytest.approx(orbit * period / 3600.0)
        assert row.converged is True and row.orbits == settle.run.orbits_run
        assert row.t_orbit_mean_c is None
    totals = settle.run.totals
    assert s_rows[0].t_max_c == pytest.approx(k_to_c(float(totals.t_max_k[0])))
    assert s_rows[0].t_mean_c == pytest.approx(k_to_c(float(totals.t_mean_k[0])))
    assert s_rows[0].energy_imbalance == totals.imbalance
    short = [r for r in rows if r.case == "short"]
    assert short[0].converged is False and short[0].settle_orbit is None
    assert short[0].settle_time_h is None and short[0].orbits == 1
    d = [r for r in rows if r.case == "d"]
    assert d[0].converged is None and d[0].settle_orbit is None and d[0].orbits == 0
    assert d[0].regime is Regime.SURVIVAL and d[0].schedule == "off"
    assert d[0].limit_cold_c is None and d[0].margin_cold_k is None


def test_orientation_cells(tray_setup: EnvSetup, configs: Configs) -> None:
    """A case with an orientation shows its words and its index; no attitude."""
    sols = _solve(tray_setup, configs, {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"})
    cold = sols["cold"]
    assert isinstance(cold, BoundSolution)
    turned = Orientation(LvlhDirection.RAM, LvlhDirection.NADIR)
    case = dataclasses.replace(cold.case, attitude=None, orientation=turned)
    rows = _rows(tray_setup, {"cold": dataclasses.replace(cold, case=case)})
    assert orientation_word(turned) == "x=ram z=nadir"
    assert (rows[0].attitude, rows[0].orientation) == (None, "x=ram z=nadir")
    assert rows[0].orientation_index is not None and 0 <= rows[0].orientation_index < 24
