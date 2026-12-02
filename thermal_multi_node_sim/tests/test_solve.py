"""Tests for tcs.solve: steady, branch, transient and cyclic solvers.

Four tests after the switch tests are independent review checks (a Radau reference, a
cycle energy balance, an analytic load step, an analytic periodic mean). The tests at the
end compare the compiled time-step kernel with the Python path and check where it hands
steps back to Python; the last one checks the kernel warm-up.
"""

import dataclasses
import math
import time
from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from tcs import accel, solve
from tcs.network import (
    CompiledNetwork,
    compile_network,
    conductor_flows,
    link_conductances,
    loads_at_times,
    node_residual,
    radiation_flows,
    schedule_at,
    steady_loads,
)
from tcs.settings import Configs, IntegratorConfig
from tcs.solve import (
    OrbitStepper,
    solve_cyclic,
    solve_steady,
    solve_steady_branches,
    solve_transient,
)
from tcs.types import (
    SIGMA_W_PER_M2_K4,
    T_SPACE_K,
    Conductor,
    FloatArray,
    LoadSchedule,
    Network,
    Node,
    RadLink,
    SwitchSense,
    ThermalSwitch,
    TransientResult,
)


def _const(q: list[float]) -> LoadSchedule:
    """Constant, non-periodic schedule."""
    return LoadSchedule(np.array([0.0]), np.array([q]), None)


def _rc(c: float = 1000.0, g: float = 1.0, t_b: float = 300.0) -> Network:
    """One diffusion node with one conductor to a boundary."""
    return Network(
        (Node("n", c, False, 400.0), Node("b", 0.0, True, t_b)),
        (Conductor("nb", "n", "b", g, None),),
        (),
    )


def test_single_node_radiating_to_space(configs: Configs) -> None:
    """Steady temperature equals (Q / (SIGMA k) + T_space^4)^(1/4)."""
    net = Network(
        (Node("n", 1.0, False, 300.0), Node("space", 0.0, True, T_SPACE_K)),
        (),
        (RadLink("ns", "n", "space", 0.1),),
    )
    res = solve_steady(net, np.array([20.0, 0.0]), configs.steady)
    expect = (20.0 / (SIGMA_W_PER_M2_K4 * 0.1) + T_SPACE_K**4) ** 0.25
    assert res.converged
    assert res.temps_k[0] == pytest.approx(expect, rel=1e-10)


def test_two_node_chain_linear_exact(configs: Configs) -> None:
    """A two-node conduction chain to a boundary matches the hand solution."""
    net = Network(
        (Node("n1", 1.0, False, 300.0), Node("n2", 1.0, False, 300.0), Node("b", 0, True, 280.0)),
        (Conductor("c1", "n1", "b", 2.0, None), Conductor("c2", "n2", "n1", 0.5, None)),
        (),
    )
    res = solve_steady(net, np.array([3.0, 5.0, 0.0]), configs.steady)
    assert res.temps_k[0] == pytest.approx(284.0, abs=1e-9)
    assert res.temps_k[1] == pytest.approx(294.0, abs=1e-9)


def _random_net(seed: int, n_free: int) -> Network:
    """Random connected network with conductors and radiation links, two boundaries."""
    rng = np.random.default_rng(seed)
    nodes = [Node(f"n{i}", float(rng.uniform(50, 500)), False, 290.0) for i in range(n_free)]
    nodes += [Node("space", 0.0, True, T_SPACE_K), Node("plate", 0.0, True, 290.0)]
    conds: list[Conductor] = []
    rads: list[RadLink] = []
    for i in range(1, n_free):
        j = int(rng.integers(0, i))
        conds.append(Conductor(f"c{i}", f"n{i}", f"n{j}", float(rng.uniform(0.05, 2.0)), None))
    for k in range(n_free):
        a, b = (int(x) for x in rng.choice(n_free, 2, replace=False))
        rads.append(RadLink(f"r{k}", f"n{a}", f"n{b}", float(rng.uniform(1e-3, 2e-2))))
        rads.append(RadLink(f"s{k}", f"n{k}", "space", float(rng.uniform(1e-3, 3e-2))))
    conds.append(Conductor("mount", "n0", "plate", 0.3, None))
    return Network(tuple(nodes), tuple(conds), tuple(rads))


def _boundary_inflow(net: Network, temps: FloatArray, states: tuple[bool, ...]) -> float:
    """Total heat flowing into the boundary nodes."""
    qc = conductor_flows(net, temps, states)
    qr = radiation_flows(net, temps)
    bnd = {nd.name for nd in net.nodes if nd.boundary}
    total = 0.0
    for c, q in zip(net.conductors, qc, strict=True):
        total += (q if c.node_b in bnd else 0.0) - (q if c.node_a in bnd else 0.0)
    for r, q in zip(net.rad_links, qr, strict=True):
        total += (q if r.node_b in bnd else 0.0) - (q if r.node_a in bnd else 0.0)
    return total


def test_energy_balance_random_network(configs: Configs) -> None:
    """Random 8-node network: residual below 1e-6 W and boundary inflow equals the load."""
    net = _random_net(7, 8)
    rng = np.random.default_rng(3)
    loads = np.append(rng.uniform(0.0, 10.0, 8), [0.0, 0.0])  # np.ndarray[float64, (N,)]
    res = solve_steady(net, loads, configs.steady)
    assert res.converged
    assert res.residual_w < 1e-6
    assert np.max(np.abs(node_residual(net, res.temps_k, loads, ()))) < 1e-6
    assert _boundary_inflow(net, res.temps_k, ()) == pytest.approx(loads.sum(), rel=1e-9)


def test_zero_load_equal_boundaries(configs: Configs) -> None:
    """Zero load and equal boundary temperatures give a uniform field and zero flow."""
    net = _random_net(11, 6)
    nodes = tuple(Node(n.name, n.capacitance_j_per_k, n.boundary, 250.0) for n in net.nodes)
    net = Network(nodes, net.conductors, net.rad_links)
    res = solve_steady(net, np.zeros(len(nodes)), configs.steady)
    assert res.converged
    assert np.allclose(res.temps_k, 250.0, atol=1e-9)
    assert np.allclose(conductor_flows(net, res.temps_k, ()), 0.0, atol=1e-9)
    assert np.allclose(radiation_flows(net, res.temps_k), 0.0, atol=1e-9)


def _rc_errors(dt: float, configs: Configs) -> float:
    """Largest error of the RC step response at t = 500, 1000, 2000, 3000 s."""
    net = _rc()
    out = solve_transient(
        net, _const([0.0, 0.0]), np.array([400.0, 300.0]), 3000.0, dt, configs.integrator
    )
    err = 0.0
    for t in (500.0, 1000.0, 2000.0, 3000.0):
        i = int(np.argmin(np.abs(out.t_s - t)))
        assert out.t_s[i] == pytest.approx(t)
        exact = 300.0 + 100.0 * math.exp(-t / 1000.0)
        err = max(err, abs(out.temps_k[i, 0] - exact))
    return err


def test_rc_step_response_second_order(configs: Configs) -> None:
    """RC decay matches the exponential and halving dt quarters the error (BDF2)."""
    e1 = _rc_errors(50.0, configs)
    e2 = _rc_errors(25.0, configs)
    assert e1 < 0.2
    assert 3.0 < e1 / e2 < 5.0


def test_radiative_cooldown(configs: Configs) -> None:
    """One node cooling to space follows dT/dt = -a T^4."""
    c, k, t0 = 500.0, 0.05, 350.0
    net = Network(
        (Node("n", c, False, t0), Node("space", 0.0, True, T_SPACE_K)),
        (),
        (RadLink("ns", "n", "space", k),),
    )
    out = solve_transient(
        net, _const([0.0, 0.0]), np.array([t0, T_SPACE_K]), 20000.0, 20.0, configs.integrator
    )
    a = SIGMA_W_PER_M2_K4 * k / c
    exact = (t0**-3 + 3.0 * a * out.t_s) ** (-1.0 / 3.0)
    assert np.max(np.abs(out.temps_k[:, 0] - exact)) < 0.05


def test_schedule_step_honored(configs: Configs) -> None:
    """A load step written as two close samples lands on the grid and gives the exact rise."""
    c, g, t_b, q = 1000.0, 1.0, 300.0, 10.0
    sched = LoadSchedule(
        np.array([0.0, 1007.3, 1007.301]), np.array([[0.0, 0.0], [0.0, 0.0], [q, 0.0]]), None
    )
    out = solve_transient(
        _rc(c, g, t_b), sched, np.array([t_b, t_b]), 4000.0, 50.0, configs.integrator
    )
    assert np.any(np.isclose(out.t_s, 1007.3, rtol=0, atol=1e-9))
    assert np.any(np.isclose(out.t_s, 1007.301, rtol=0, atol=1e-9))
    before = out.temps_k[out.t_s <= 1007.3, 0]
    assert np.allclose(before, t_b)
    tau = c / g
    exact = t_b + q / g * (1.0 - math.exp(-(4000.0 - 1007.3005) / tau))
    assert out.temps_k[-1, 0] == pytest.approx(exact, abs=0.02)


def test_periodic_wrap_in_transient(configs: Configs) -> None:
    """Kinks of a periodic schedule repeat in every period of a transient."""
    sched = LoadSchedule(np.array([0.0, 130.0]), np.array([[0.0, 0.0], [5.0, 0.0]]), 400.0)
    out = solve_transient(_rc(), sched, np.array([300.0, 300.0]), 1000.0, 60.0, configs.integrator)
    for t in (130.0, 400.0, 530.0, 800.0, 930.0):
        assert np.any(np.isclose(out.t_s, t, rtol=0, atol=1e-9))
    assert np.max(np.diff(out.t_s)) <= 60.0 + 1e-9


def test_cyclic_sinusoid_amplitude_phase_and_energy(configs: Configs) -> None:
    """Sinusoidal load: periodic amplitude and phase match the analytic RC response."""
    c, g, t_b, q0, q1, period = 5000.0, 1.0, 280.0, 10.0, 8.0, 5580.0
    m = 360
    ts = np.arange(m) * period / m  # np.ndarray[float64, (M,)]
    w = 2.0 * math.pi / period
    q = np.zeros((m, 2))  # np.ndarray[float64, (M, N)]
    q[:, 0] = q0 + q1 * np.sin(w * ts)
    sched = LoadSchedule(ts, q, period)
    out = solve_cyclic(_rc(c, g, t_b), sched, 15.0, 1e-6, 200, configs.steady, configs.integrator)
    assert out.converged
    assert out.cycle_error_k < 1e-6
    assert out.t_s[0] == 0.0
    assert out.t_s[-1] == pytest.approx(period)
    t = out.t_s[:-1]
    y = out.temps_k[:-1, 0]
    basis = np.column_stack([np.ones_like(t), np.sin(w * t), np.cos(w * t)])
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    amp = math.hypot(coef[1], coef[2])
    phase = math.atan2(-coef[2], coef[1])
    assert coef[0] == pytest.approx(t_b + q0 / g, abs=1e-3)
    assert amp == pytest.approx(q1 / math.hypot(g, c * w), rel=2e-3)
    assert phase == pytest.approx(math.atan2(c * w, g), abs=2e-3)
    loads = q0 + q1 * np.sin(w * out.t_s)
    flows = g * (out.temps_k[:, 0] - t_b)
    imbalance = np.trapezoid(loads - flows, out.t_s)
    assert abs(imbalance) < 1e-3 * np.trapezoid(np.abs(loads), out.t_s)


@pytest.mark.parametrize(("cap", "width"), [(5.0e4, 1e-3), (5000.0, 1e-4), (1000.0, 1e-5)])
def test_short_load_step_on_heavy_node_integrates(
    cap: float, width: float, configs: Configs
) -> None:
    """A very short load step (large C / h) converges and matches the exponential."""
    sched = LoadSchedule(
        np.array([0.0, 1000.0, 1000.0 + width]),
        np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]),
        None,
    )
    out = solve_transient(
        _rc(cap, 1.0, 300.0), sched, np.array([300.0, 300.0]), 3000.0, 15.0, configs.integrator
    )
    exact = 300.0 + 10.0 * (1.0 - math.exp(-(3000.0 - 1000.0 - 0.5 * width) / cap))
    assert out.temps_k[-1, 0] == pytest.approx(exact, abs=2e-3)


def test_pseudo_boundary_heavy_node_integrates(configs: Configs) -> None:
    """A 1e9 J/K pseudo-boundary node at 15 s steps does not fail Newton."""
    net = Network(
        (Node("n", 100.0, False, 300.0), Node("big", 1.0e9, False, 280.0), Node("b", 0, True, 3.0)),
        (Conductor("nbig", "n", "big", 1.0, None),),
        (RadLink("bs", "big", "b", 1e-3),),
    )
    sched = LoadSchedule(np.array([0.0, 100.0]), np.array([[0.0] * 3, [10.0, 0.0, 0.0]]), None)
    out = solve_transient(
        net, sched, np.array([300.0, 280.0, 3.0]), 3000.0, 15.0, configs.integrator
    )
    assert abs(out.temps_k[-1, 1] - 280.0) < 1e-3
    assert out.temps_k[-1, 0] == pytest.approx(290.0, abs=0.1)


def test_cyclic_converged_is_within_tol_of_periodic_mean(configs: Configs) -> None:
    """With a 7-orbit time constant, converged means within tol_k, not one-orbit drift."""
    cap, g, t_b, q0, q1, period = 2.0e4, 0.5, 280.0, 10.0, 8.0, 5566.0
    m = 90
    ts = np.arange(m) * period / m  # np.ndarray[float64, (M,)]
    q = np.zeros((m, 2))  # np.ndarray[float64, (M, N)]
    q[:, 0] = q0 + q1 * np.sin(2.0 * math.pi * ts / period)
    sched = LoadSchedule(ts, q, period)
    for tol in (0.1, 0.01):
        for start in (None, np.array([250.0, t_b])):
            out = solve_cyclic(
                _rc(cap, g, t_b), sched, 62.0, tol, 400, configs.steady, configs.integrator, start
            )
            assert out.converged
            assert out.cycle_error_k < tol
            mean = float(np.trapezoid(out.temps_k[:, 0], out.t_s)) / period
            assert abs(mean - (t_b + q0 / g)) < tol


def test_cyclic_needs_contraction_before_converging(configs: Configs) -> None:
    """One orbit is never enough unless the drift is at round-off; max_orbits=1 fails."""
    sched = LoadSchedule(np.array([0.0, 3000.0]), np.array([[20.0, 0.0], [0.0, 0.0]]), 5566.0)
    out = solve_cyclic(
        _rc(5000.0, 1.0, 280.0), sched, 30.0, 1.0, 1, configs.steady, configs.integrator
    )
    assert not out.converged
    assert out.orbits_run == 1
    assert out.cycle_error_k > 0.0
    flat = solve_cyclic(
        _rc(5000.0, 1.0, 280.0),
        _periodic_const(5.0),
        30.0,
        1e-6,
        1,
        configs.steady,
        configs.integrator,
    )
    assert flat.converged


def _periodic_const(q: float) -> LoadSchedule:
    """Constant periodic load on the diffusion node of ``_rc``."""
    return LoadSchedule(np.array([0.0]), np.array([[q, 0.0]]), 5566.0)


def test_cyclic_requires_periodic(configs: Configs) -> None:
    """solve_cyclic rejects a non-periodic schedule."""
    with pytest.raises(ValueError):
        solve_cyclic(_rc(), _const([1.0, 0.0]), 10.0, 1e-3, 5, configs.steady, configs.integrator)


def _latch_net(g_off: float = 0.3, initial_on: bool = False) -> Network:
    """Heated body tied to a white radiator only through a colder-end heat-pipe switch."""
    sw = ThermalSwitch(3.0, g_off, 277.0, 272.0, SwitchSense.COLDER_END, 60.0, initial_on)
    return Network(
        (
            Node("body", 4000.0, False, 290.0),
            Node("rad", 300.0, False, 250.0),
            Node("space", 0.0, True, T_SPACE_K),
        ),
        (Conductor("pipe", "body", "rad", 0.0, sw),),
        (RadLink("body_sp", "body", "space", 0.03), RadLink("rad_sp", "rad", "space", 0.0546)),
    )


def test_switch_soft_limit_caps_flow(configs: Configs) -> None:
    """An ON switch with a small q_max carries about q_max in steady state."""
    sw = ThermalSwitch(10.0, 0.0, 200.0, 190.0, SwitchSense.COLDER_END, 5.0, True)
    net = Network(
        (Node("h", 10.0, False, 300.0), Node("b", 0.0, True, 280.0)),
        (Conductor("sw", "h", "b", 0.0, sw), Conductor("leak", "h", "b", 0.1, None)),
        (),
    )
    res = solve_steady(net, np.array([50.0, 0.0]), configs.steady)
    assert res.converged and res.self_consistent
    q = conductor_flows(net, res.temps_k, res.switch_on)
    assert q[0] == pytest.approx(5.0, rel=1e-3)
    assert q[0] + q[1] == pytest.approx(50.0, rel=1e-9)


def test_switch_bistable_latch_off(configs: Configs) -> None:
    """Moderate heat gives both an ON and an OFF self-consistent branch."""
    branches = solve_steady_branches(_latch_net(), np.array([33.0, 0.0, 0.0]), configs.steady)
    assert [b.switch_on for b in branches] == [(False,), (True,)]
    off, on = branches
    assert off.temps_k[1] < 272.0
    assert on.temps_k[1] > 272.0


def test_switch_enough_heat_only_on(configs: Configs) -> None:
    """With enough heat only the ON branch is self-consistent."""
    branches = solve_steady_branches(_latch_net(), np.array([80.0, 0.0, 0.0]), configs.steady)
    assert [b.switch_on for b in branches] == [(True,)]


def test_transient_latch_stays_off(configs: Configs) -> None:
    """Started frozen at moderate heat, the radiator never thaws (latch-off)."""
    net = _latch_net()
    start = np.array([250.0, 200.0, T_SPACE_K])  # np.ndarray[float64, (N,)]
    out = solve_transient(
        net, _const([33.0, 0.0, 0.0]), start, 4.0 * 86400.0, 60.0, configs.integrator
    )
    assert not np.any(out.switch_on)
    assert out.temps_k[-1, 1] < 272.0


def test_branches_rejects_many_switches(configs: Configs) -> None:
    """Branch enumeration refuses more than four switches."""
    sw = ThermalSwitch(1.0, 0.1, 280.0, 270.0, SwitchSense.NODE_A, math.inf, False)
    conds = tuple(Conductor(f"c{i}", "h", "b", 0.0, sw) for i in range(5))
    net = Network((Node("h", 1.0, False, 300.0), Node("b", 0.0, True, 280.0)), conds, ())
    with pytest.raises(ValueError):
        solve_steady_branches(net, np.array([1.0, 0.0]), configs.steady)


def _thermostat(g_on: float, t_on: float, t_off: float) -> tuple[Network, LoadSchedule]:
    """Node with a ramped load and a node-sensed switch to a boundary."""
    sw = ThermalSwitch(g_on, 0.0, t_on, t_off, SwitchSense.NODE_A, math.inf, False)
    net = Network(
        (Node("h", 2000.0, False, 250.0), Node("b", 0.0, True, 250.0)),
        (Conductor("base", "h", "b", 0.2, None), Conductor("sw", "h", "b", 0.0, sw)),
        (),
    )
    sched = LoadSchedule(np.array([0.0, 40000.0]), np.array([[0.0, 0.0], [20.0, 0.0]]), None)
    return net, sched


def test_transient_switch_single_change(configs: Configs) -> None:
    """A switch whose ON state stays above t_off changes state exactly once."""
    net, sched = _thermostat(0.02, 300.0, 295.0)
    out = solve_transient(net, sched, np.array([250.0, 250.0]), 60000.0, 15.0, configs.integrator)
    changes = np.flatnonzero(np.diff(out.switch_on[:, 0].astype(int)) != 0)
    assert changes.size == 1
    assert out.temps_k[changes[0] + 1, 0] > 300.0


def test_transient_switch_no_chatter(configs: Configs) -> None:
    """Each state change follows a full crossing of the hysteresis band."""
    net, sched = _thermostat(0.5, 300.0, 295.0)
    out = solve_transient(net, sched, np.array([250.0, 250.0]), 60000.0, 15.0, configs.integrator)
    s = out.switch_on[:, 0]
    temp = out.temps_k[:, 0]
    changes = np.flatnonzero(s[1:] != s[:-1]) + 1
    assert changes.size >= 2
    for i in changes:
        assert (temp[i] > 300.0) if s[i] else (temp[i] < 295.0)
    assert np.min(np.diff(changes)) > 1


def test_performance_20_nodes(configs: Configs) -> None:
    """A 20-node steady solve and a 93-minute orbit at 15 s run fast."""
    net = _random_net(5, 18)
    loads = np.append(np.linspace(0.5, 5.0, 18), [0.0, 0.0])  # np.ndarray[float64, (N,)]
    solve_steady(net, loads, configs.steady)
    t0 = time.perf_counter()
    res = solve_steady(net, loads, configs.steady)
    t_steady = time.perf_counter() - t0
    period = 93.0 * 60.0
    ts = np.linspace(0.0, period, 120, endpoint=False)  # np.ndarray[float64, (M,)]
    q = np.outer(1.0 + 0.5 * np.sin(2 * math.pi * ts / period), loads)  # (M, N)
    solve_transient(net, LoadSchedule(ts, q, period), res.temps_k, 60.0, 15.0, configs.integrator)
    t0 = time.perf_counter()
    solve_transient(net, LoadSchedule(ts, q, period), res.temps_k, period, 15.0, configs.integrator)
    t_orbit = time.perf_counter() - t0
    assert res.converged
    assert t_steady < 0.05
    assert t_orbit < 1.0


def _node(name: str, cap: float, temp_k: float = 300.0) -> Node:
    """Return a diffusion node."""
    return Node(name, cap, False, temp_k)


def _bound(name: str, temp_k: float) -> Node:
    """Return a boundary node."""
    return Node(name, 0.0, True, temp_k)


def test_stiff_network_transient_matches_radau_reference(configs: Configs) -> None:
    """Tiny capacitance, a radiation-only node, a weak link and a 500 W step stay accurate."""
    net = Network(
        (
            _node("plate", 900.0),
            _node("tiny", 1e-6),
            _node("radonly", 50.0),
            _node("slow", 300.0),
            _node("hot", 20.0),
            _bound("space", 3.0),
            _bound("fac", 288.15),
        ),
        (
            Conductor("p_t", "plate", "tiny", 5.0, None),
            Conductor("t_f", "tiny", "fac", 0.3, None),
            Conductor("weak", "plate", "slow", 0.02, None),
            Conductor("p_h", "plate", "hot", 0.2, None),
        ),
        (
            RadLink("p_s", "plate", "space", 0.05),
            RadLink("ro_p", "radonly", "plate", 0.004),
            RadLink("ro_s", "radonly", "space", 0.002),
            RadLink("h_s", "hot", "space", 0.001),
        ),
    )
    caps = np.array([900.0, 1e-6, 50.0, 300.0, 20.0])
    knots = [0.0, 1000.0, 1000.001, 2000.0, 2000.001, 3000.0]
    q = np.zeros((5, 7))  # np.ndarray[float64, (M, N)]
    q[:, 0] = 10.0
    q[2:4, 4] = 500.0
    sched = LoadSchedule(np.array(knots[:5]), q, None)
    start = solve_steady(net, q[0], configs.steady).temps_k

    def rhs(t: float, y: FloatArray) -> FloatArray:
        """Return dT/dt of the diffusion nodes."""
        temps = np.concatenate([y, [3.0, 288.15]])
        out: FloatArray = node_residual(net, temps, schedule_at(sched, t), ())[:5] / caps
        return out

    y = start[:5].copy()
    for t0, t1 in zip(knots[:-1], knots[1:]):
        y = solve_ivp(rhs, (t0, t1), y, method="Radau", rtol=1e-9, atol=1e-9).y[:, -1]
    out = solve_transient(net, sched, start, 3000.0, 15.0, configs.integrator)
    fine = solve_transient(net, sched, start, 3000.0, 3.75, configs.integrator)
    np.testing.assert_allclose(out.temps_k[-1, :5], y, atol=0.15)
    np.testing.assert_allclose(fine.temps_k[-1, :5], y, atol=0.015)
    assert float(out.temps_k[:, 4].max()) > 1400.0


def test_cycle_energy_balance_and_periodic_wrap(configs: Configs) -> None:
    """Over a converged cycle the load energy equals the energy radiated to the sink."""
    period = 5566.0
    net = Network(
        (_node("plate", 900.0), _node("inner", 150.0), _bound("space", 3.0)),
        (Conductor("link", "plate", "inner", 0.2, None),),
        (RadLink("r", "plate", "space", 0.05), RadLink("ri", "inner", "plate", 0.01)),
    )
    t = np.array([0.0, 0.6 * period, 0.6 * period + 1e-3, period - 1e-3])
    q = np.zeros((4, 3))  # np.ndarray[float64, (M, N)]
    q[:2, 0] = 30.0
    q[2:, 0] = 5.0
    q[:, 1] = 2.0
    sched = LoadSchedule(t, q, period)
    assert schedule_at(sched, period)[0] == pytest.approx(30.0)
    assert schedule_at(sched, 3.0 * period + 0.3 * period)[0] == pytest.approx(30.0)
    assert schedule_at(sched, period - 0.5e-3)[0] == pytest.approx(17.5)
    assert steady_loads(sched)[0] == pytest.approx(0.6 * 30.0 + 0.4 * 5.0, abs=1e-4)
    out = solve_cyclic(net, sched, 15.0, 1e-6, 400, configs.steady, configs.integrator)
    assert out.converged
    loads = loads_at_times(sched, out.t_s)
    to_space = np.array([radiation_flows(net, temps)[0] for temps in out.temps_k])
    e_in = float(np.trapezoid(loads[:, 0] + loads[:, 1], out.t_s))
    e_out = float(np.trapezoid(to_space, out.t_s))
    assert e_out == pytest.approx(e_in, rel=1e-4)


def test_load_step_on_a_large_capacitance_node_integrates(configs: Configs) -> None:
    """A 1 ms load step on a 50 kJ/K node integrates without a Newton failure."""
    sched = LoadSchedule(
        np.array([0.0, 1000.0, 1000.001]), np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]), None
    )
    out = solve_transient(
        _rc(5.0e4, 1.0, 300.0), sched, np.array([300.0, 300.0]), 3000.0, 15.0, configs.integrator
    )
    exact = 300.0 + 10.0 * (1.0 - math.exp(-(3000.0 - 1000.0005) / 5.0e4))
    assert out.temps_k[-1, 0] == pytest.approx(exact, abs=1e-3)


def test_cyclic_converged_means_within_tolerance_of_periodic_state(configs: Configs) -> None:
    """A converged cyclic result lies within tol_k of the analytic periodic mean."""
    cap, g, t_b, q0, q1, period = 2.0e4, 0.5, 280.0, 10.0, 8.0, 5566.0
    m = 90
    ts = np.arange(m) * period / m
    q = np.zeros((m, 2))  # np.ndarray[float64, (M, N)]
    q[:, 0] = q0 + q1 * np.sin(2.0 * math.pi * ts / period)
    tol = 0.01
    out = solve_cyclic(
        _rc(cap, g, t_b),
        LoadSchedule(ts, q, period),
        62.0,
        tol,
        400,
        configs.steady,
        configs.integrator,
        np.array([250.0, t_b]),
    )
    assert out.converged
    mean = float(np.trapezoid(out.temps_k[:, 0], out.t_s)) / period
    assert abs(mean - (t_b + q0 / g)) < tol


_P_S = 5400.0
_DT_S = 70.0


def _orbit_case() -> tuple[Network, LoadSchedule, FloatArray]:
    """Two radiating nodes with a periodic load that has a kink at t = 0, and a start."""
    net = Network(
        (
            _node("a", 4.0e3, 290.0),
            _node("b", 1.5e3, 280.0),
            _bound("space", T_SPACE_K),
            _bound("plate", 290.0),
        ),
        (Conductor("ab", "a", "b", 0.8, None), Conductor("bp", "b", "plate", 0.3, None)),
        (RadLink("as", "a", "space", 0.02), RadLink("bs", "b", "space", 0.01)),
    )
    t = np.array([0.0, 0.3, 0.6]) * _P_S  # np.ndarray[float64, (M,)]
    q = np.array([[40.0, 5.0, 0.0, 0.0], [10.0, 15.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    start = np.array([300.0, 290.0, T_SPACE_K, 290.0])  # np.ndarray[float64, (N,)]
    return net, LoadSchedule(t, q, _P_S), start


def _assert_rows_match(
    segments: list[tuple[float, FloatArray, FloatArray]], t_long: FloatArray, temps: FloatArray
) -> None:
    """Every row (offset + t, temps) of the segments equals the long run at that time."""
    for offset, t_seg, temps_seg in segments:
        idx = np.searchsorted(t_long, offset + t_seg - 1.0e-6)
        assert np.allclose(t_long[idx], offset + t_seg, rtol=0.0, atol=1.0e-6)
        assert np.max(np.abs(temps[idx] - temps_seg)) < 1.0e-9


def test_orbit_stepper_matches_one_long_transient(configs: Configs) -> None:
    """N calls of step() equal one solve_transient over N periods."""
    net, sched, start = _orbit_case()
    stepper = OrbitStepper(net, sched, start, _DT_S, configs.integrator)
    n = 3
    segs = [stepper.step() for _ in range(n)]
    long = solve_transient(net, sched, start, n * _P_S, _DT_S, configs.integrator)
    assert stepper.orbits_done == n
    assert long.t_s.size == n * (segs[0].t_s.size - 1) + 1
    _assert_rows_match(
        [(k * _P_S, s.t_s, s.temps_k) for k, s in enumerate(segs)], long.t_s, long.temps_k
    )
    assert np.max(np.abs(stepper.temps_k - long.temps_k[-1])) < 1.0e-9


def test_orbit_stepper_part_orbit_matches_transient(configs: Configs) -> None:
    """step() twice then step_to(0.4 P) equals solve_transient to 2.4 P."""
    net, sched, start = _orbit_case()
    stepper = OrbitStepper(net, sched, start, _DT_S, configs.integrator)
    segs = [stepper.step(), stepper.step(), stepper.step_to(0.4 * _P_S)]
    assert segs[2].t_s[-1] == pytest.approx(0.4 * _P_S)
    assert stepper.orbits_done == 2
    long = solve_transient(net, sched, start, 2.4 * _P_S, _DT_S, configs.integrator)
    _assert_rows_match(
        [(k * _P_S, s.t_s, s.temps_k) for k, s in enumerate(segs)], long.t_s, long.temps_k
    )


def test_solve_cyclic_equals_manual_stepper_loop(configs: Configs, kernel: str) -> None:
    """solve_cyclic and a manual OrbitStepper loop give bit-identical arrays (both kernels)."""
    net, sched, start = _orbit_case()
    out = solve_cyclic(net, sched, _DT_S, 1.0e-12, 4, configs.steady, configs.integrator, start)
    stepper = OrbitStepper(net, sched, start, _DT_S, configs.integrator)
    seg = stepper.step()
    for _ in range(3):
        seg = stepper.step()
    assert out.orbits_run == 4
    assert not out.converged
    assert np.array_equal(out.t_s, seg.t_s)
    assert np.array_equal(out.temps_k, seg.temps_k)
    assert np.array_equal(out.switch_on, seg.switch_on)


def test_settings_change_solver_behaviour(configs: Configs) -> None:
    """A smaller iteration limit or BDF2 step ratio changes the result."""
    net = Network(
        (Node("n", 1.0, False, 300.0), Node("space", 0.0, True, T_SPACE_K)),
        (),
        (RadLink("ns", "n", "space", 0.1),),
    )
    one = dataclasses.replace(configs.steady, max_iterations=1)
    assert solve_steady(net, np.array([20.0, 0.0]), configs.steady).converged
    assert not solve_steady(net, np.array([20.0, 0.0]), one).converged
    net2, sched, start = _orbit_case()
    euler_ish = dataclasses.replace(configs.integrator, bdf2_max_step_ratio=1.0)
    base = solve_transient(net2, sched, start, _P_S, _DT_S, configs.integrator)
    other = solve_transient(net2, sched, start, _P_S, _DT_S, euler_ish)
    assert not np.array_equal(base.temps_k, other.temps_k)
    assert np.allclose(base.temps_k, other.temps_k, atol=0.5)


def test_orbit_stepper_rejects_bad_use(configs: Configs) -> None:
    """OrbitStepper needs a periodic schedule and stops after a part orbit."""
    net, sched, start = _orbit_case()
    flat = LoadSchedule(sched.t_s, sched.q_w, None)
    with pytest.raises(ValueError):
        OrbitStepper(net, flat, start, _DT_S, configs.integrator)
    stepper = OrbitStepper(net, sched, start, _DT_S, configs.integrator)
    stepper.step_to(0.4 * _P_S)
    with pytest.raises(ValueError):
        stepper.step()
    with pytest.raises(ValueError):
        stepper.step_to(0.5 * _P_S)


# Compiled time-step kernel against the Python path (speed-up spec 8.2).

_KERNEL_TOL_K = 1.0e-11

_AdvanceCalls = list[tuple[float, int]]


def _need_numba() -> None:
    """Skip the test when the compiled kernel cannot run."""
    if not accel.numba_available():
        pytest.skip(f"Numba is not available: {accel.fallback_reason()}")


def _record_advance(monkeypatch: pytest.MonkeyPatch) -> _AdvanceCalls:
    """Record (t1, depth) of every call of solve._advance, the recursive ones included."""
    calls: _AdvanceCalls = []
    real = solve._advance

    def wrapped(
        cn: CompiledNetwork,
        schedule: LoadSchedule,
        temps_n: FloatArray,
        hist: solve._History,
        t0: float,
        t1: float,
        loads_new: FloatArray,
        depth: int,
        cfg: IntegratorConfig,
    ) -> FloatArray:
        """Record the call and run the real _advance."""
        calls.append((t1, depth))
        return real(cn, schedule, temps_n, hist, t0, t1, loads_new, depth, cfg)

    monkeypatch.setattr(solve, "_advance", wrapped)
    return calls


def _split_steps(calls: _AdvanceCalls) -> list[float]:
    """End times of the depth-0 calls that were split (followed by a deeper call)."""
    nexts = [*calls[1:], (0.0, 0)]
    return [t for (t, d), nxt in zip(calls, nexts, strict=True) if d == 0 and nxt[1] > 0]


def _top_steps(calls: _AdvanceCalls) -> list[float]:
    """End times of the depth-0 calls (with the kernel: the hand-backs)."""
    return [t for t, d in calls if d == 0]


def _both[T](
    run: Callable[[], T], monkeypatch: pytest.MonkeyPatch
) -> tuple[T, T, list[float], list[float]]:
    """Run with the Python path, then the kernel; return both, Python splits, hand-backs."""
    _need_numba()
    calls = _record_advance(monkeypatch)
    accel.set_disabled(True)
    try:
        ref = run()
    finally:
        accel.set_disabled(False)
    splits = _split_steps(calls)
    calls.clear()
    new = run()
    return ref, new, splits, _top_steps(calls)


def _periodic_loads(n: int, nodes: int, period: float, seed: int) -> LoadSchedule:
    """Periodic schedule of random sinusoids on the first n nodes, sampled every 60 s."""
    rng = np.random.default_rng(seed)
    ts = np.arange(0.0, period, 60.0)  # np.ndarray[float64, (M,)]
    q = np.zeros((ts.size, nodes))  # np.ndarray[float64, (M, N)]
    for i in range(n):
        q[:, i] = rng.uniform(0.0, 8.0) * (1.0 + np.sin(2.0 * math.pi * ts / period + i))
    return LoadSchedule(ts, q, period)


@pytest.mark.parametrize(("seed", "n_free"), [(1, 3), (5, 12), (9, 30)])
def test_kernel_transient_matches_python(
    seed: int, n_free: int, configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient of random networks of several sizes: within 1e-11 K, no hand-back."""
    net = _random_net(seed, n_free)
    sched = _periodic_loads(n_free, n_free + 2, 5400.0, seed)
    start = np.append(np.linspace(250.0, 330.0, n_free), [T_SPACE_K, 290.0])

    def run() -> FloatArray:
        """Two periods of transient."""
        out = solve_transient(net, sched, start, 10800.0, 15.0, configs.integrator)
        return out.temps_k

    ref, new, splits, backs = _both(run, monkeypatch)
    assert ref.shape == new.shape
    assert np.max(np.abs(ref - new)) <= _KERNEL_TOL_K
    assert splits == [] and backs == []


def test_kernel_orbit_stepper_and_cyclic_match_python(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OrbitStepper over several orbits and solve_cyclic agree with the Python path."""
    net = _random_net(5, 12)
    sched = _periodic_loads(12, 14, 5400.0, 2)
    start = np.append(np.full(12, 300.0), [T_SPACE_K, 290.0])

    def run() -> tuple[list[FloatArray], TransientResult]:
        """Four stepper orbits, a part orbit, and a cyclic solve."""
        stepper = OrbitStepper(net, sched, start, 15.0, configs.integrator)
        segs = [stepper.step().temps_k for _ in range(4)]
        segs.append(stepper.step_to(2000.0).temps_k)
        cyc = solve_cyclic(net, sched, 15.0, 1e-3, 30, configs.steady, configs.integrator)
        return segs, cyc

    (ref_segs, ref_cyc), (new_segs, new_cyc), splits, backs = _both(run, monkeypatch)
    for a, b in zip(ref_segs, new_segs, strict=True):
        assert np.max(np.abs(a - b)) <= _KERNEL_TOL_K
    assert np.max(np.abs(ref_cyc.temps_k - new_cyc.temps_k)) <= _KERNEL_TOL_K
    assert ref_cyc.orbits_run == new_cyc.orbits_run
    assert ref_cyc.converged == new_cyc.converged
    assert splits == [] and backs == []


def _hot_net() -> Network:
    """A heavy plate and a light hot node that radiates; the hot node takes a 500 W step."""
    return Network(
        (_node("plate", 900.0), _node("hot", 20.0), _bound("space", 3.0), _bound("fac", 288.15)),
        (Conductor("p_h", "plate", "hot", 0.2, None), Conductor("p_f", "plate", "fac", 1.0, None)),
        (RadLink("p_s", "plate", "space", 0.05), RadLink("h_s", "hot", "space", 0.001)),
    )


def test_kernel_hands_back_split_steps_mid_grid(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load step that needs splits mid-grid goes to Python exactly where Python splits."""
    few = dataclasses.replace(configs.integrator, max_iterations_per_step=3)
    q = np.zeros((3, 4))  # np.ndarray[float64, (M, N)]
    q[2, 1] = 500.0
    sched = LoadSchedule(np.array([0.0, 1000.0, 1000.001]), q, None)
    start = np.array([290.0, 290.0, 3.0, 288.15])  # np.ndarray[float64, (N,)]

    def run() -> FloatArray:
        """A 3000 s transient."""
        return solve_transient(_hot_net(), sched, start, 3000.0, 15.0, few).temps_k

    ref, new, splits, backs = _both(run, monkeypatch)
    assert splits and min(splits) > 1000.0
    assert backs == splits
    assert np.max(np.abs(ref - new)) <= _KERNEL_TOL_K


def test_kernel_split_at_orbit_end_carries_empty_history(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A split on the last step of an orbit leaves no history for the next orbit's first step."""
    few = dataclasses.replace(configs.integrator, max_iterations_per_step=3)
    period = 5400.0
    q = np.zeros((3, 4))  # np.ndarray[float64, (M, N)]
    q[0, 1] = 500.0
    q[2, 1] = 500.0
    sched = LoadSchedule(np.array([0.0, period - 10.001, period - 10.0]), q, period)
    start = np.array([290.0, 290.0, 3.0, 288.15])  # np.ndarray[float64, (N,)]
    empty_after: list[bool] = []

    def run() -> list[FloatArray]:
        """Three orbits of the stepper."""
        stepper = OrbitStepper(_hot_net(), sched, start, 15.0, few)
        out = []
        for _ in range(3):
            out.append(stepper.step().temps_k)
            empty_after.append(stepper._hist.temps_prev is None)
        return out

    ref, new, splits, backs = _both(run, monkeypatch)
    assert splits.count(period) == 3
    assert backs == splits
    assert empty_after == [True] * 6
    for a, b in zip(ref, new, strict=True):
        assert np.max(np.abs(a - b)) <= _KERNEL_TOL_K


def test_kernel_hands_back_singular_matrix(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Underflowing capacitance and link make the matrix singular: every step goes to Python."""
    net = Network(
        (_node("a", 500.0), _node("dead", 5e-324, 200.0), _bound("space", 3.0), _bound("p", 290.0)),
        (Conductor("ap", "a", "p", 1.0, None),),
        (RadLink("as", "a", "space", 0.02), RadLink("ds", "dead", "space", 1e-320)),
    )
    sched = _periodic_loads(1, 4, 5400.0, 3)
    start = np.array([300.0, 200.0, 3.0, 290.0])  # np.ndarray[float64, (N,)]
    lstsq_calls = [0]
    real_lstsq = np.linalg.lstsq

    def counting_lstsq(
        a: FloatArray, b: FloatArray, rcond: float | None = None
    ) -> tuple[FloatArray, FloatArray, int, FloatArray]:
        """Count the least-squares fallbacks of the Python path."""
        lstsq_calls[0] += 1
        x, res, rank, sv = real_lstsq(a, b, rcond=rcond)
        return x, res, int(rank), sv

    monkeypatch.setattr(np.linalg, "lstsq", counting_lstsq)

    def run() -> FloatArray:
        """One period of transient."""
        return solve_transient(net, sched, start, 5400.0, 15.0, configs.integrator).temps_k

    ref, new, splits, backs = _both(run, monkeypatch)
    n_steps = ref.shape[0] - 1
    assert splits == []
    assert len(backs) == n_steps
    assert lstsq_calls[0] >= 2 * n_steps
    assert np.max(np.abs(ref - new)) <= _KERNEL_TOL_K


def test_kernel_not_entered_for_switch_network(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network with a switch runs every step in Python, bit-identical to the fallback."""
    net, sched = _thermostat(0.5, 300.0, 295.0)
    start = np.array([250.0, 250.0])  # np.ndarray[float64, (N,)]

    def refuse(
        cn: CompiledNetwork,
        grid: FloatArray,
        loads: FloatArray,
        temps_out: FloatArray,
        first: int,
        hist: solve._History,
        g: FloatArray,
        q_max: FloatArray,
        cfg: IntegratorConfig,
    ) -> int:
        """Fail if the kernel is entered."""
        raise AssertionError("kernel entered for a switch network")

    monkeypatch.setattr(solve, "_kernel_steps", refuse)

    def run() -> TransientResult:
        """A 30000 s thermostat transient."""
        return solve_transient(net, sched, start, 30000.0, 15.0, configs.integrator)

    ref, new, _, backs = _both(run, monkeypatch)
    assert len(backs) == new.t_s.size - 1
    assert np.array_equal(ref.temps_k, new.temps_k)
    assert np.array_equal(ref.switch_on, new.switch_on)


def test_kernel_step_ratio_above_limit_uses_backward_euler(
    configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a 1 ms step the 15 s step exceeds the BDF2 ratio; the kernel chooses as Python."""
    sched = LoadSchedule(
        np.array([0.0, 1000.0, 1000.001]), np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]), None
    )
    start = np.array([300.0, 300.0])  # np.ndarray[float64, (N,)]

    def run() -> FloatArray:
        """A 3000 s transient of the RC node."""
        return solve_transient(_rc(), sched, start, 3000.0, 15.0, configs.integrator).temps_k

    ref, new, splits, backs = _both(run, monkeypatch)
    assert splits == [] and backs == []
    assert np.max(np.abs(ref - new)) <= _KERNEL_TOL_K
    wide = dataclasses.replace(configs.integrator, bdf2_max_step_ratio=1.0e9)
    bdf2 = solve_transient(_rc(), sched, start, 3000.0, 15.0, wide).temps_k
    assert not np.array_equal(bdf2, new)


def test_kernel_step_tolerance_exit(configs: Configs, monkeypatch: pytest.MonkeyPatch) -> None:
    """With C / h near 1e14 and no iteration left, only the update test converges a step."""
    sched = LoadSchedule(
        np.array([0.0, 1000.0, 1000.001]), np.array([[0.0, 0.0], [0.0, 0.0], [1000.0, 0.0]]), None
    )
    start = np.array([300.0, 300.0])  # np.ndarray[float64, (N,)]
    net = _rc(1.0e15, 1.0, 300.0)
    zero = dataclasses.replace(configs.integrator, max_iterations_per_step=0)

    def run() -> FloatArray:
        """A 3000 s transient with a single residual evaluation per step."""
        return solve_transient(net, sched, start, 3000.0, 15.0, zero).temps_k

    ref, new, splits, backs = _both(run, monkeypatch)
    assert splits == [] and backs == []
    assert np.max(np.abs(ref - new)) <= _KERNEL_TOL_K
    assert new[-1, 0] > 300.0
    no_exit = dataclasses.replace(zero, step_tol_k=0.0)
    calls = _record_advance(monkeypatch)
    solve_transient(net, sched, start, 3000.0, 15.0, no_exit)
    assert _top_steps(calls)


def _python_fixed_states(
    cn: CompiledNetwork,
    sched: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    start: FloatArray,
    hist: solve._History,
    cfg: IntegratorConfig,
) -> FloatArray:
    """Reference: _advance on every step with the switch states held fixed."""
    out = np.empty((grid.size, cn.n))  # np.ndarray[float64, (S + 1, N)]
    out[0] = start
    temps = start.copy()
    for i in range(1, grid.size):
        temps = solve._advance(
            cn, sched, temps, hist, float(grid[i - 1]), float(grid[i]), loads[i], 0, cfg
        )
        out[i] = temps
    return out


def test_kernel_soft_power_limit_near_knee(configs: Configs) -> None:
    """Called directly with an ON switch, the kernel follows the soft limit through its knee."""
    _need_numba()
    sw = ThermalSwitch(3.0, 0.3, 277.0, 272.0, SwitchSense.COLDER_END, 60.0, True)
    net = Network(
        (_node("body", 4000.0, 280.0), _node("rad", 300.0, 262.0), _bound("space", T_SPACE_K)),
        (Conductor("pipe", "body", "rad", 0.0, sw),),
        (RadLink("body_sp", "body", "space", 0.03), RadLink("rad_sp", "rad", "space", 0.0546)),
    )
    cn = compile_network(net)
    q = np.array([[0.0, 0.0, 0.0], [120.0, 0.0, 0.0]])  # np.ndarray[float64, (M, N)]
    sched = LoadSchedule(np.array([0.0, 3000.0]), q, None)
    grid = solve._time_grid(sched, 20000.0, 15.0)
    loads = loads_at_times(sched, grid)
    start = np.array([280.0, 262.0, T_SPACE_K])  # np.ndarray[float64, (N,)]
    ref = _python_fixed_states(
        cn, sched, grid, loads, start, solve._History(None, 15.0, (True,)), configs.integrator
    )
    g, q_max = link_conductances(cn, (True,))
    out = np.empty((grid.size, cn.n))  # np.ndarray[float64, (S + 1, N)]
    out[0] = start
    hist = solve._History(None, 15.0, (True,))
    stop = solve._kernel_steps(cn, grid, loads, out, 1, hist, g, q_max, configs.integrator)
    assert stop == grid.size
    assert np.max(np.abs(ref - out)) <= _KERNEL_TOL_K
    ratio = 3.0 * np.abs(ref[:, 0] - ref[:, 1]) / 60.0
    assert ratio.min() < 0.95 and ratio.max() > 1.2
    assert hist.temps_prev is not None and np.array_equal(hist.temps_prev, out[-2])
    assert hist.h_prev == pytest.approx(float(grid[-1] - grid[-2]))


def test_warm_up_runs_the_kernel(
    kernel: str, configs: Configs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """warm_up integrates through the compiled kernel, and does nothing without it."""
    entered: list[int] = []
    real = solve._kernel_steps

    def counted(
        cn: CompiledNetwork,
        grid: FloatArray,
        loads: FloatArray,
        temps_out: FloatArray,
        first: int,
        hist: solve._History,
        g: FloatArray,
        q_max: FloatArray,
        cfg: IntegratorConfig,
    ) -> int:
        """Count and run the kernel."""
        entered.append(first)
        return int(real(cn, grid, loads, temps_out, first, hist, g, q_max, cfg))

    monkeypatch.setattr(solve, "_kernel_steps", counted)
    ran = solve.warm_up(configs.integrator)
    assert ran is (kernel == "compiled")
    assert bool(entered) is ran
