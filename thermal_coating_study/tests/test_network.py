"""Tests for tcs.network: validation, flows, switches and load schedules.

The last two tests are independent review checks (finite differences, a q_max limit).
"""

import math
from collections.abc import Callable

import numpy as np
import pytest
from tcs.network import (
    breakpoints,
    compile_network,
    conductance_matrix,
    conductor_flows,
    initial_switch_states,
    link_conductances,
    n_switches,
    node_residual,
    radiation_flows,
    residual_jacobian,
    schedule_at,
    steady_loads,
    update_switches,
    validate,
)
from tcs.settings import Configs
from tcs.solve import solve_steady
from tcs.types import (
    SIGMA_W_PER_M2_K4,
    Conductor,
    FloatArray,
    LoadSchedule,
    Network,
    Node,
    RadLink,
    SwitchSense,
    ThermalSwitch,
)


def _switch(
    t_on: float = 280.0,
    t_off: float = 270.0,
    sense: SwitchSense = SwitchSense.COLDER_END,
    q_max: float = math.inf,
    g_on: float = 2.0,
    g_off: float = 0.01,
) -> ThermalSwitch:
    """Build a thermal switch."""
    return ThermalSwitch(g_on, g_off, t_on, t_off, sense, q_max, False)


def _base() -> Network:
    """Three-node network with one switch and one radiation link."""
    return Network(
        nodes=(
            Node("a", 100.0, False, 300.0),
            Node("b", 200.0, False, 290.0),
            Node("sink", 0.0, True, 250.0),
        ),
        conductors=(
            Conductor("ab", "a", "b", 1.5, None),
            Conductor("bs", "b", "sink", 0.0, _switch()),
        ),
        rad_links=(RadLink("as", "a", "sink", 0.02),),
    )


def test_validate_accepts_good_network() -> None:
    """A well-formed network passes validation."""
    validate(_base())


def _bad_networks() -> dict[str, Callable[[], Network]]:
    """Builders for each kind of invalid network."""
    good = _base()
    nodes = good.nodes
    conds = good.conductors
    rads = good.rad_links
    return {
        "duplicate": lambda: Network((*nodes, Node("a", 1.0, False, 300.0)), conds, rads),
        "unknown_cond": lambda: Network(
            nodes, (*conds, Conductor("x", "a", "zz", 1.0, None)), rads
        ),
        "unknown_rad": lambda: Network(nodes, conds, (*rads, RadLink("x", "zz", "a", 0.1))),
        "zero_cap": lambda: Network((Node("a", 0.0, False, 300.0), *nodes[1:]), conds, rads),
        "neg_g": lambda: Network(nodes, (*conds, Conductor("x", "a", "b", -1.0, None)), rads),
        "neg_area": lambda: Network(nodes, conds, (*rads, RadLink("x", "a", "b", -0.1))),
        "inf_g": lambda: Network(
            nodes, (*conds, Conductor("x", "a", "b", float("inf"), None)), rads
        ),
        "inf_area": lambda: Network(nodes, conds, (*rads, RadLink("x", "a", "b", float("inf")))),
        "inf_switch_g": lambda: Network(
            nodes, (*conds, Conductor("x", "a", "b", 0.0, _switch(g_off=float("inf")))), rads
        ),
        "neg_switch_g": lambda: Network(
            nodes, (*conds, Conductor("x", "a", "b", 0.0, _switch(g_off=-1.0))), rads
        ),
        "toff_above_ton": lambda: Network(
            nodes, (*conds, Conductor("x", "a", "b", 0.0, _switch(t_on=270.0, t_off=280.0))), rads
        ),
        "isolated": lambda: Network((*nodes, Node("c", 5.0, False, 300.0)), conds, rads),
        "zero_g_only": lambda: Network(
            (*nodes, Node("c", 5.0, False, 300.0)),
            (*conds, Conductor("x", "a", "c", 0.0, None)),
            rads,
        ),
        "no_boundary": lambda: Network(
            (Node("a", 1.0, False, 300.0), Node("b", 1.0, False, 300.0)),
            (Conductor("ab", "a", "b", 1.0, None),),
            (),
        ),
    }


@pytest.mark.parametrize("kind", sorted(_bad_networks()))
def test_validate_rejects(kind: str) -> None:
    """Each kind of bad network raises ValueError."""
    net = _bad_networks()[kind]()
    with pytest.raises(ValueError):
        validate(net)


def test_switch_counts_and_initial_states() -> None:
    """Switch count and initial states follow conductor order."""
    net = _base()
    assert n_switches(net) == 1
    assert initial_switch_states(net) == (False,)


def test_conductance_matrix_symmetric_and_switched() -> None:
    """The pair-conductance matrix is symmetric and follows the switch state."""
    net = _base()
    g_off = conductance_matrix(net, (False,))
    g_on = conductance_matrix(net, (True,))
    assert np.allclose(g_off, g_off.T)
    assert g_off[0, 1] == pytest.approx(1.5)
    assert g_off[1, 2] == pytest.approx(0.01)
    assert g_on[2, 1] == pytest.approx(2.0)
    assert np.all(np.diag(g_on) == 0.0)


def test_conductor_flows_sign_and_soft_limit() -> None:
    """Flows are positive a to b, and an ON switch is capped near q_max."""
    nodes = (Node("h", 10.0, False, 400.0), Node("s", 0.0, True, 300.0))
    net = Network(nodes, (Conductor("hs", "h", "s", 0.0, _switch(q_max=5.0, g_on=10.0)),), ())
    temps = np.array([400.0, 300.0])  # np.ndarray[float64, (N,)]
    on = conductor_flows(net, temps, (True,))
    off = conductor_flows(net, temps, (False,))
    assert on[0] == pytest.approx(5.0, rel=1e-6)
    assert off[0] == pytest.approx(0.01 * 100.0)
    small = conductor_flows(net, np.array([300.01, 300.0]), (True,))
    assert small[0] == pytest.approx(0.1, rel=1e-6)


def test_radiation_flows() -> None:
    """Radiation flow equals SIGMA * k * (Ta^4 - Tb^4)."""
    net = _base()
    temps = np.array([320.0, 290.0, 250.0])  # np.ndarray[float64, (N,)]
    q = radiation_flows(net, temps)
    assert q[0] == pytest.approx(SIGMA_W_PER_M2_K4 * 0.02 * (320.0**4 - 250.0**4))


def test_node_residual_balances() -> None:
    """Boundary rows are zero and diffusion rows are load minus outflow."""
    net = _base()
    temps = np.array([320.0, 290.0, 250.0])  # np.ndarray[float64, (N,)]
    loads = np.array([5.0, 1.0, 99.0])  # np.ndarray[float64, (N,)]
    res = node_residual(net, temps, loads, (False,))
    qc = conductor_flows(net, temps, (False,))
    qr = radiation_flows(net, temps)
    assert res[2] == 0.0
    assert res[0] == pytest.approx(5.0 - qc[0] - qr[0])
    assert res[1] == pytest.approx(1.0 + qc[0] - qc[1])


def test_jacobian_matches_finite_difference() -> None:
    """The analytic Jacobian, including the soft-limit derivative, matches differences."""
    nodes = (
        Node("h", 10.0, False, 400.0),
        Node("m", 10.0, False, 350.0),
        Node("s", 0.0, True, 300.0),
    )
    net = Network(
        nodes,
        (
            Conductor("hm", "h", "m", 0.0, _switch(t_on=1.0, t_off=1.0, q_max=8.0, g_on=0.3)),
            Conductor("ms", "m", "s", 0.7, None),
        ),
        (RadLink("hs", "h", "s", 0.05),),
    )
    cn = compile_network(net)
    g, q_max = link_conductances(cn, (True,))
    temps = np.array([380.0, 330.0, 300.0])  # np.ndarray[float64, (N,)]
    loads = np.array([3.0, 1.0, 0.0])  # np.ndarray[float64, (N,)]
    _, jac = residual_jacobian(cn, temps, loads, g, q_max, with_jacobian=True)
    assert jac is not None
    eps = 1e-4
    for j in range(3):
        tp = temps.copy()
        tm = temps.copy()
        tp[j] += eps
        tm[j] -= eps
        rp, _ = residual_jacobian(cn, tp, loads, g, q_max, with_jacobian=False)
        rm, _ = residual_jacobian(cn, tm, loads, g, q_max, with_jacobian=False)
        assert np.allclose(jac[:, j], (rp - rm) / (2 * eps), rtol=1e-6, atol=1e-9)


def test_update_switches_hysteresis() -> None:
    """An OFF switch turns on above t_on; an ON switch turns off below t_off only."""
    net = _base()
    # node b is the colder end against the 250 K sink only if b < 250; use sense NODE_A.
    sw = _switch(sense=SwitchSense.NODE_A)
    net = Network(net.nodes, (net.conductors[0], Conductor("bs", "b", "sink", 0.0, sw)), ())
    t = np.array([300.0, 275.0, 250.0])  # np.ndarray[float64, (N,)]
    assert update_switches(net, t, (False,)) == (False,)
    assert update_switches(net, t, (True,)) == (True,)
    t[1] = 281.0
    assert update_switches(net, t, (False,)) == (True,)
    t[1] = 269.0
    assert update_switches(net, t, (True,)) == (False,)
    assert update_switches(net, t, (False,)) == (False,)


@pytest.mark.parametrize(
    ("sense", "expect_on"),
    [(SwitchSense.COLDER_END, False), (SwitchSense.NODE_A, True), (SwitchSense.NODE_B, False)],
)
def test_update_switches_sense(sense: SwitchSense, expect_on: bool) -> None:
    """The sensed temperature follows SwitchSense."""
    nodes = (Node("h", 10.0, False, 300.0), Node("s", 0.0, True, 250.0))
    net = Network(nodes, (Conductor("hs", "h", "s", 0.0, _switch(sense=sense)),), ())
    assert update_switches(net, np.array([300.0, 250.0]), (False,)) == (expect_on,)


def _periodic() -> LoadSchedule:
    """Two-node periodic schedule with a step written as two close samples."""
    t = np.array([0.0, 100.0, 100.001, 300.0])  # np.ndarray[float64, (M,)]
    q = np.array([[0.0, 1.0], [0.0, 1.0], [10.0, 1.0], [10.0, 1.0]])  # (M, N)
    return LoadSchedule(t, q, 400.0)


def test_schedule_at_interpolation_and_wrap() -> None:
    """Loads interpolate linearly, honor a close-sample step, and wrap periodically."""
    s = _periodic()
    assert schedule_at(s, 50.0)[0] == pytest.approx(0.0)
    assert schedule_at(s, 100.0005)[0] == pytest.approx(5.0)
    assert schedule_at(s, 200.0)[0] == pytest.approx(10.0)
    assert schedule_at(s, 350.0)[0] == pytest.approx(5.0)
    assert schedule_at(s, 400.0 + 200.0)[0] == pytest.approx(10.0)
    assert schedule_at(s, 3 * 400.0 + 50.0)[0] == pytest.approx(0.0)


def test_schedule_hold_last() -> None:
    """A non-periodic schedule holds its last sample."""
    s = LoadSchedule(np.array([0.0, 10.0]), np.array([[1.0], [3.0]]), None)
    assert schedule_at(s, 5.0)[0] == pytest.approx(2.0)
    assert schedule_at(s, 1e6)[0] == pytest.approx(3.0)


def test_steady_loads_trapezoid_with_wrap() -> None:
    """The period average uses the trapezoid rule over the periodic extension."""
    s = _periodic()
    # node 0: 0 to 100 at 0, ramp of 0.001 s, 10 to 300, ramp 300->400 from 10 to 0.
    expect = (0.0005 * 10.0 + 199.999 * 10.0 + 0.5 * 100.0 * 10.0) / 400.0
    avg = steady_loads(s)
    assert avg[0] == pytest.approx(expect, rel=1e-12)
    assert avg[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        steady_loads(LoadSchedule(np.array([0.0]), np.array([[1.0]]), None))


def test_breakpoints_kinks_only() -> None:
    """Only kink and step samples are breakpoints, repeated every period."""
    s = _periodic()
    bp = breakpoints(s, 900.0)
    expect = [100.0, 100.001, 300.0, 400.0, 500.0, 500.001, 700.0, 800.0]
    assert np.allclose(bp, expect)
    flat = LoadSchedule(np.array([0.0, 10.0, 20.0]), np.ones((3, 2)), None)
    assert breakpoints(flat, 100.0).size == 0
    ramp: FloatArray = np.array([[0.0], [1.0], [2.0]])  # np.ndarray[float64, (M, N)]
    lin = LoadSchedule(np.array([0.0, 10.0, 20.0]), ramp, None)
    assert np.allclose(breakpoints(lin, 100.0), [20.0])


def _node(name: str, cap: float, temp_k: float = 300.0) -> Node:
    """Return a diffusion node."""
    return Node(name, cap, False, temp_k)


def _bound(name: str, temp_k: float) -> Node:
    """Return a boundary node."""
    return Node(name, 0.0, True, temp_k)


def _random_switched_network(seed: int) -> Network:
    """Return a random 11-node network with radiation and three switches, two limited."""
    rng = np.random.default_rng(seed)
    n_free = 9
    nodes = [_node(f"n{i}", float(rng.uniform(1.0, 500.0))) for i in range(n_free)]
    nodes += [_bound("space", 3.0), _bound("fac", 288.0)]
    names = [n.name for n in nodes]
    conds: list[Conductor] = []
    rads: list[RadLink] = [RadLink("rs", "n0", "space", 0.03)]
    for i in range(n_free):
        j = int(rng.integers(0, len(nodes)))
        j = (i + 1) % len(nodes) if j == i else j
        conds.append(Conductor(f"c{i}", names[i], names[j], float(rng.uniform(0.02, 3.0)), None))
        k = int(rng.integers(0, len(nodes)))
        if k != i:
            rads.append(RadLink(f"r{i}", names[i], names[k], float(rng.uniform(1e-3, 0.05))))
    sw_a = ThermalSwitch(2.0, 0.02, 275.0, 273.0, SwitchSense.COLDER_END, 3.0, True)
    sw_b = ThermalSwitch(1.0, 0.01, 275.0, 273.0, SwitchSense.NODE_A, math.inf, False)
    sw_c = ThermalSwitch(5.0, 0.03, 275.0, 273.0, SwitchSense.NODE_B, 0.5, True)
    conds.append(Conductor("s1", "n1", "n2", 0.0, sw_a))
    conds.append(Conductor("s2", "n3", "n4", 0.0, sw_b))
    conds.append(Conductor("s3", "n5", "fac", 0.0, sw_c))
    return Network(tuple(nodes), tuple(conds), tuple(rads))


def test_jacobian_matches_central_differences_on_random_switched_network() -> None:
    """The analytic Jacobian equals central differences with saturated limited switches."""
    net = _random_switched_network(42)
    validate(net)
    cn = compile_network(net)
    rng = np.random.default_rng(7)
    for _ in range(8):
        temps = rng.uniform(150.0, 400.0, cn.n)
        loads = rng.uniform(-5.0, 20.0, cn.n)
        states = tuple(bool(x) for x in rng.integers(0, 2, 3))
        g, q_max = link_conductances(cn, states)
        res, jac = residual_jacobian(cn, temps, loads, g, q_max, with_jacobian=True)
        assert jac is not None
        fd = np.empty_like(jac)
        for j in range(cn.n):
            step = np.zeros(cn.n)
            step[j] = 1e-4
            up, _ = residual_jacobian(cn, temps + step, loads, g, q_max, with_jacobian=False)
            dn, _ = residual_jacobian(cn, temps - step, loads, g, q_max, with_jacobian=False)
            fd[:, j] = (up - dn) / 2e-4
        np.testing.assert_allclose(jac, fd, atol=1e-7 * max(1.0, float(np.abs(jac).max())))
        assert float(res.sum()) == pytest.approx(float(loads.sum()), abs=1e-9)


def test_soft_limit_never_exceeds_q_max_and_steady_solution_balances(configs: Configs) -> None:
    """A limited switch carries at most q_max, and the steady residual closes."""
    net = _random_switched_network(42)
    rng = np.random.default_rng(3)
    loads = np.concatenate([rng.uniform(0.0, 10.0, 9), [0.0, 0.0]])
    res = solve_steady(net, loads, configs.steady, (True, False, True))
    assert res.converged
    assert float(np.abs(node_residual(net, res.temps_k, loads, (True, False, True))).max()) < 1e-6
    cn = compile_network(net)
    g, q_max = link_conductances(cn, (True, False, True))
    q_lin = g * (res.temps_k[cn.cond_a] - res.temps_k[cn.cond_b])
    limited = np.isfinite(q_max)
    assert int(limited.sum()) == 2
    assert bool(np.any(np.abs(q_lin[limited]) > q_max[limited]))
    flows = conductor_flows(net, res.temps_k, (True, False, True))
    assert bool(np.all(np.abs(flows[limited]) <= q_max[limited]))
