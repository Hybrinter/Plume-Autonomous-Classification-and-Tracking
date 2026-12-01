"""Tests of tcs.cases.energy on a hand-made network."""

import numpy as np
from tcs.cases.energy import (
    boundary_inflow,
    link_flows,
    max_rate,
    mount_stats,
    series_imbalance,
    steady_imbalance,
    time_mean,
)
from tcs.types import Conductor, Network, Node, RadLink

NET = Network(
    (Node("a", 100.0, False, 300.0), Node("s", 0.0, True, 250.0)),
    (Conductor("c", "a", "s", 2.0, None),),
    (RadLink("r", "a", "s", 0.1),),
)


def test_flows_and_balance() -> None:
    """Flows a to the boundary, the steady balance and an exact linear history."""
    temps = np.array([[300.0, 250.0], [310.0, 250.0]])
    q_c, q_r = link_flows(NET, temps, np.zeros((2, 0), dtype=bool))
    assert np.allclose(q_c[:, 0], [100.0, 120.0])
    assert np.allclose(boundary_inflow(NET, q_c, q_r), q_c[:, 0] + q_r[:, 0])
    load = float(q_c[0, 0] + q_r[0, 0])
    assert steady_imbalance(NET, temps[0], np.array([load, 0.0]), ()) < 1e-12
    t = np.array([0.0, 10.0])
    loads = np.array([[load, 0.0], [load, 0.0]])
    value = series_imbalance(NET, t, temps, loads, q_c, q_r)
    out = float(np.sum(q_c + q_r, axis=1).mean() * 10.0 + 100.0 * 10.0)
    expected = abs(load * 10.0 - out) / max(load * 10.0, out)
    assert np.isclose(value, expected)


def test_statistics() -> None:
    """Trapezoid mean over uneven steps, rate per minute, mount stats."""
    t = np.array([0.0, 1.0, 3.0])
    v = np.array([[0.0], [2.0], [2.0]])
    assert np.isclose(time_mean(t, v)[0], (1.0 + 4.0) / 3.0)
    assert np.isclose(max_rate(t, v)[0], 120.0)
    stats = mount_stats(t, np.array([[1.0], [3.0], [3.0]]), 0)
    assert stats is not None and np.isclose(stats[1], 3.0)
    assert mount_stats(t, np.zeros((3, 1)), None) is None
