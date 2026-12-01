"""Tests of tcs.cases.assemble: networks, loads, absorption with the coating life."""

import math

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup, periodic_interp, periodic_mean
from tcs.cases.points import grid_points
from tcs.resolve.exchange import Life


def test_chain_network_and_loads(chain_setup: EnvSetup) -> None:
    """Nodes, conductors and the power schedule of the chain bench."""
    setup = chain_setup
    asm = Assembler(setup)
    point = grid_points(setup.env, setup.study, setup.env.cases[1])[0]
    prob = asm.problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    net = prob.network
    assert net.node_names() == ("a", "b", "sink", "space")
    assert [c.name for c in net.conductors] == ["ab", "mount"]
    assert net.rad_links == ()
    assert prob.mount_index == 1
    duty = prob.plan.duty_actual
    assert duty is not None and abs(duty - 0.3) < 1e-12
    assert abs(prob.mean_loads_w[0] - 3.0) < 1e-9
    assert prob.schedule is not None and prob.schedule.period_s == prob.plan.period_s
    assert prob.outputs == (0, 1)


def test_plate_absorbs_in_ratio_of_absorptances(plate_setup: EnvSetup) -> None:
    """A sunlit plate at bol and eol absorbs in the ratio of the absorptances."""
    setup = plate_setup
    asm = Assembler(setup)
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    coating = setup.study.coatings[0]
    bol = asm.problem(point.cond, coating, Life.BOL, False)
    eol = asm.problem(point.cond, coating, Life.EOL, False)
    ratio = coating.absorptance_eol / coating.absorptance_bol  # type: ignore[operator]
    assert abs(eol.mean_loads_w[0] / bol.mean_loads_w[0] - ratio) < 1e-12
    expected = coating.absorptance_bol * 1414.0 * 0.01  # type: ignore[operator]
    assert abs(bol.mean_loads_w[0] - expected) < 1e-9 * expected
    assert bol.network.rad_links == eol.network.rad_links
    assert bol.e3_error < 1e-12


def test_periodic_helpers() -> None:
    """Periodic interpolation wraps; the mean of a sawtooth is exact."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([[0.0], [1.0], [2.0], [3.0]])
    out = periodic_interp(t, v, 4.0, np.array([3.5, 4.5, -0.5]))
    assert np.allclose(out[:, 0], [1.5, 0.5, 1.5])
    assert math.isclose(float(periodic_mean(t, v, 4.0)[0]), 1.5)
