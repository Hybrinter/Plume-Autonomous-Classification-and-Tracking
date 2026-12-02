"""Tests of tcs.cases.flows: flow rows and node balance of an orbit case, a hot bound and a
cold bound on the corner and tray benches; a transient is refused."""

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.flows import (
    BAND_KINDS,
    CaseFlows,
    case_flows,
    heatflow_solutions,
    node_balance,
)
from tcs.cases.solve_case import (
    BoundSolution,
    CaseSolution,
    Failed,
    OrbitSolution,
    bound_point,
    solve_case,
)
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.orbit import sunlit_fraction
from tcs.report.flow_rows import FlowKind
from tcs.settings import Configs
from tcs.types import ZERO_C_K, Life

CORNER: dict[str, Any] = {"environment": "sun", "pose": "p", "attitude": "XVV_POS"}
TRAY: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}


def _cases(*cases: dict[str, Any]) -> dict[str, CaseDef]:
    """Resolved cases by id of a case file made of the given entries."""
    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, "t.json")
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


def _solve(setup: EnvSetup, configs: Configs, *cases: dict[str, Any]) -> dict[str, CaseSolution]:
    """Solve the cases in file order."""
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for cid, case in _cases(*cases).items():
        out[cid] = solve_case(asm, case, configs, out, None)
    return out


def _sums(flows: CaseFlows, kinds: tuple[FlowKind, ...]) -> dict[str, float]:
    """Sum of the mean_w of the rows of the given kinds per node (column a)."""
    out: dict[str, float] = {}
    for row in flows.rows:
        if row.kind in kinds:
            out[row.a] = out.get(row.a, 0.0) + row.mean_w
    return out


def _closes(flows: CaseFlows, limit: float) -> None:
    """Every diffusion node balance is within the limit."""
    residual = node_balance(flows)
    assert set(residual) == set(flows.diffusion)
    assert max(residual.values()) <= limit, residual


def test_orbit_flows(corner_setup: EnvSetup, configs: Configs) -> None:
    """An orbit case: rows of every kind, the orbit-mean balance closes, temperatures are
    the (mean, min, max) of the last orbit."""
    orbit = {**CORNER, "id": "o", "kind": "orbit", "beta_deg": 30.0, "flux": "high_combined",
             "schedule": "win", "life": "eol", "heatflow": True}  # fmt: skip
    sol = _solve(corner_setup, configs, orbit)["o"]
    assert isinstance(sol, OrbitSolution)
    asm = Assembler(corner_setup, ViewStore())
    (flows,) = case_flows(asm, sol, None)
    assert (flows.case, flows.flux, flows.bound, flows.life) == ("o", "high_combined", False,
                                                                 Life.EOL)  # fmt: skip
    kinds = {r.kind for r in flows.rows}
    assert kinds == set(FlowKind)
    _closes(flows, configs.checks.energy_imbalance_max)
    temps = sol.result.series.temps_k
    for name in ("wall", "floor"):
        col = temps[:, asm.index[name]]
        mean, lo, hi = flows.temps_c[name]
        assert lo == pytest.approx(float(np.min(col)) - ZERO_C_K, abs=1e-12)
        assert hi == pytest.approx(float(np.max(col)) - ZERO_C_K, abs=1e-12)
        assert lo < mean < hi
    power = next(r for r in flows.rows if r.kind is FlowKind.POWER)
    assert (power.a, power.min_w, power.max_w) == ("wall", 0.0, 2.0)
    page = flows.page()
    assert (page.file_flux, page.scene) == (None, ("sun", "p", "eol"))


def _node_rows_check(asm: Assembler, sol: BoundSolution, flows: CaseFlows) -> None:
    """The solar and albedo rows of each surface are the absorbed loads of its node's own
    beta, life and sample (direct solar at weight 1 where the sample is sunlit)."""
    solve = next(s for s in sol.solves if s.flux == flows.flux)
    env = solve.envelope
    assert env is not None
    rows = {(r.kind, r.id): r.mean_w for r in flows.rows}
    point = bound_point(sol.case, solve.flux)
    altitude = asm.setup.study.orbit.altitude_m
    for surface, node in (("w", "wall"), ("f", "floor")):
        n = asm.index[node]
        beta, k = float(env.beta_deg[n]), int(env.sample[n])
        p = replace(point, beta_deg=beta, life=env.life[n], schedule="win", duty=0.3)
        inc = asm.incident(p).incident
        bands = asm.bands_at(p, inc.t_s[k : k + 1])
        lit = sunlit_fraction(beta, altitude, len(inc.t_s))[k]
        scale = 1.0 / lit if inc.sunlit[k] and lit > 0.0 else 1.0
        j = list(asm.exchange(p).ids).index(surface)
        want = (float(bands.solar[0, j]) * scale, float(bands.albedo[0, j]))
        got = (rows.get((FlowKind.ENV_SOLAR, surface), 0.0),
               rows.get((FlowKind.ENV_ALBEDO, surface), 0.0))  # fmt: skip
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_hot_bound_flows(corner_setup: EnvSetup, configs: Configs) -> None:
    """Hot bound: the surface loads of each node sum to its envelope load, at the node's
    own beta, life and sample; the balance closes; mean = min = max; the two nodes take
    their loads at different betas."""
    hot = {**CORNER, "id": "hot", "kind": "bound_hot", "mode": "on",
           "beta_search_deg": [0, 60, 90], "heatflow": True}  # fmt: skip
    sol = _solve(corner_setup, configs, hot)["hot"]
    assert isinstance(sol, BoundSolution)
    asm = Assembler(corner_setup, ViewStore())
    all_flows = case_flows(asm, sol, None)
    assert [f.flux for f in all_flows] == [s.flux for s in sol.solves]
    for flows, solve in zip(all_flows, sol.solves, strict=True):
        assert flows.bound and flows.life is None and flows.page().file_flux == solve.flux
        assert flows.page().scene == ("sun", "p", None)
        env = solve.envelope
        assert env is not None
        sums = _sums(flows, BAND_KINDS)
        for node in ("wall", "floor"):
            want = float(env.loads_w[asm.index[node]])
            assert sums[node] == pytest.approx(want, rel=1e-9)
        assert _sums(flows, (FlowKind.POWER,)) == {"wall": pytest.approx(2.0, abs=1e-12)}
        assert all(r.mean_w == r.min_w == r.max_w for r in flows.rows)
        _closes(flows, configs.checks.energy_imbalance_max)
        _node_rows_check(asm, sol, flows)
        temps = solve.branches[0].temps_k
        wall = flows.temps_c["wall"]
        assert wall[0] == wall[1] == wall[2]
        assert wall[0] == pytest.approx(float(temps[asm.index["wall"]]) - ZERO_C_K)
    env = sol.solves[0].envelope
    assert env is not None
    betas = {n: float(env.beta_deg[asm.index[n]]) for n in ("wall", "floor")}
    assert betas["wall"] != betas["floor"], betas
    assert [f.flux for f in case_flows(asm, sol, sol.solves[1].flux)] == [sol.solves[1].flux]
    assert case_flows(asm, sol, "no_such_set") == []


def test_cold_bound_flows(corner_setup: EnvSetup, configs: Configs) -> None:
    """Cold bound: no solar and no albedo row; the Earth infrared rows sum to the bound
    loads; the balance closes."""
    cold = {**CORNER, "id": "cold", "kind": "bound_cold", "mode": "off", "heatflow": True}
    sol = _solve(corner_setup, configs, cold)["cold"]
    assert isinstance(sol, BoundSolution)
    asm = Assembler(corner_setup, ViewStore())
    all_flows = case_flows(asm, sol, None)
    assert len(all_flows) == len(sol.solves) > 1
    for flows, solve in zip(all_flows, sol.solves, strict=True):
        kinds = {r.kind for r in flows.rows}
        assert FlowKind.ENV_SOLAR not in kinds and FlowKind.ENV_ALBEDO not in kinds
        assert FlowKind.POWER not in kinds
        sums = _sums(flows, (FlowKind.ENV_EARTH_IR,))
        for node in ("wall", "floor"):
            want = float(solve.env_loads_w[asm.index[node]])
            assert want > 0.0
            assert sums[node] == pytest.approx(want, rel=1e-9)
        _closes(flows, configs.checks.energy_imbalance_max)
    (one,) = case_flows(asm, sol, sol.solves[-1].flux)
    assert one.flux == sol.solves[-1].flux


def test_tray_bound_conduction_only(tray_setup: EnvSetup, configs: Configs) -> None:
    """A bound of the tray bench: no load rows but power; the balance of a, b and the
    environment diffusion node tray closes."""
    hot = {**TRAY, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0}
    sol = _solve(tray_setup, configs, hot)["hot"]
    assert isinstance(sol, BoundSolution)
    flows = case_flows(Assembler(tray_setup, ViewStore()), sol, None)[0]
    assert set(flows.diffusion) == {"a", "b", "tray"}
    _closes(flows, 1e-9)
    by_id = {r.id: r.mean_w for r in flows.rows if r.kind is FlowKind.CONDUCTOR}
    assert by_id["tray_sink"] == pytest.approx(10.0, rel=1e-9)


def test_transient_is_refused(tray_setup: EnvSetup, configs: Configs) -> None:
    """A transient (solved or failed) has no heat-flow page; a failed orbit gives none."""
    orbit = {**TRAY, "id": "o", "kind": "orbit", "beta_deg": 0.0, "flux": "bench_low",
             "schedule": "win", "life": "bol"}  # fmt: skip
    tr = {"id": "t", "kind": "transient", "like": "o", "start": {"uniform_c": 20.0},
          "duration_orbits": 1}  # fmt: skip
    sols = _solve(tray_setup, configs, orbit, tr)
    asm = Assembler(tray_setup, ViewStore())
    with pytest.raises(ValueError, match="transient"):
        case_flows(asm, sols["t"], None)
    with pytest.raises(ValueError, match="transient"):
        case_flows(asm, Failed(sols["t"].case, "x", None), None)
    assert case_flows(asm, Failed(sols["o"].case, "x", None), None) == []
    assert heatflow_solutions(sols) == []
