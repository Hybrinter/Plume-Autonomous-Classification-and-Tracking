"""Tests of tcs.cases.flows: flow rows of the chain, the sunlit plate and the corner."""

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.flows import node_temps_c, point_flows
from tcs.cases.onepoint import solve_point_flows
from tcs.cases.points import grid_points
from tcs.cases.results import PointSolution
from tcs.cases.steady import steady_branches
from tcs.report.tables import FlowKind, FlowRow
from tcs.resolve.exchange import Life


def _sol(setup: EnvSetup, case: int) -> tuple[Assembler, PointSolution]:
    """Steady solution of the first point of a case, first coating."""
    asm = Assembler(setup)
    point = grid_points(setup.env, setup.study, setup.env.cases[case])[0]
    coating = setup.study.coatings[0]
    prob = asm.problem(point.cond, coating, Life.BOL, False)
    sol = PointSolution(point, coating.id, steady_branches(prob), None, None, prob.plan,
                        0.0, 410000.0)  # fmt: skip
    return asm, sol


def test_chain_flows(chain_setup: EnvSetup) -> None:
    """10 W through both conductors and the mount; one power row."""
    asm, sol = _sol(chain_setup, 0)
    rows = point_flows(asm, sol, chain_setup.study.coatings[0], Life.BOL)
    by = {(r.kind, r.id): r for r in rows}
    for key in ((FlowKind.CONDUCTOR, "ab"), (FlowKind.CONDUCTOR, "mount")):
        assert abs(by[key].mean_w - 10.0) < 1e-6 and by[key].min_w == by[key].max_w
    power = by[(FlowKind.POWER, "a")]
    assert power.a == "a" and power.b is None and abs(power.mean_w - 10.0) < 1e-9
    temps = node_temps_c(asm, sol)
    assert abs(temps["a"][0] - 80.0) < 1e-6 and temps["a"][0] == temps["a"][2]


def test_plate_flows_balance(plate_setup: EnvSetup) -> None:
    """Per-surface absorbed solar equals the net flow of the surface to space."""
    asm, sol = _sol(plate_setup, 0)
    rows = point_flows(asm, sol, plate_setup.study.coatings[0], Life.BOL)
    solar = [r for r in rows if r.kind is FlowKind.ENV_SOLAR]
    space = [r for r in rows if r.kind is FlowKind.SURFACE_NET_TO_SPACE]
    assert [(r.id, r.a, r.b) for r in solar] == [("face", "pl", None)]
    assert [(r.id, r.a, r.b) for r in space] == [("face", "pl", "space")]
    assert abs(solar[0].mean_w - space[0].mean_w) < 1e-6 * solar[0].mean_w


def _node_net(rows: list[FlowRow]) -> dict[str, float]:
    """Mean power, environment rows and link flows into each node, W."""
    net: dict[str, float] = {}
    for r in rows:
        if r.kind is FlowKind.SURFACE_NET_TO_SPACE:
            continue
        net[r.a] = net.get(r.a, 0.0) + (r.mean_w if r.b is None else -r.mean_w)
        if r.b is not None:
            net[r.b] = net.get(r.b, 0.0) + r.mean_w
    return net


def test_corner_env_rows_close_node_balance_steady(corner_setup: EnvSetup) -> None:
    """Steady: power + env rows + flows in sum to zero per node; floor gets reflections."""
    out = solve_point_flows(corner_setup, Life.EOL, "st", "az93", None, 60.0, None)
    rows = out.flows
    net = _node_net(rows)
    for node in ("wall", "floor"):
        assert abs(net[node]) < 1e-6, (node, net[node])
    floor_solar = [r for r in rows if r.kind is FlowKind.ENV_SOLAR and r.id == "f"]
    assert floor_solar and floor_solar[0].mean_w > 0.0
    asm = Assembler(corner_setup)
    coating = corner_setup.study.coatings[0]
    prob = asm.problem(out.point.cond, coating, Life.EOL, False)
    env_rows = (FlowKind.ENV_SOLAR, FlowKind.ENV_ALBEDO, FlowKind.ENV_EARTH_IR)
    total_env = sum(r.mean_w for r in rows if r.kind in env_rows)
    total_power = sum(r.mean_w for r in rows if r.kind is FlowKind.POWER)
    total_loads = float(np.sum(prob.mean_loads_w))
    assert total_env + total_power == pytest.approx(total_loads, rel=1e-12, abs=1e-12)


def test_corner_env_rows_close_node_balance_orbit(corner_setup: EnvSetup) -> None:
    """Orbit means close per node within C tol / period + 1e-3 of the node's gross flow."""
    out = solve_point_flows(corner_setup, Life.EOL, "orb", "az93", None, 0.0, None)
    series = out.solution.series
    assert series is not None
    period = float(series.t_s[-1] - series.t_s[0])
    storage = 45.0 * corner_setup.study.numerics.cyclic_tol_k / period
    net = _node_net(out.flows)
    for node in ("wall", "floor"):
        rows = [r for r in out.flows if r.kind is not FlowKind.SURFACE_NET_TO_SPACE]
        gross = sum(abs(r.mean_w) for r in rows if node in (r.a, r.b))
        assert abs(net[node]) < storage + 1e-3 * gross, (node, net[node], gross)
