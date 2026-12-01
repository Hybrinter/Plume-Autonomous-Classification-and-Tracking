"""Tests of tcs.cases.transient: the chain against the exact solution."""

import numpy as np
from scipy.linalg import expm
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.transient import transient_point
from tcs.resolve.exchange import Life


def _exact(t: float, start: np.ndarray) -> np.ndarray:
    """Exact temperatures of the chain (C 1 and 2 kJ/K, G 0.5 and 0.25, 10 W, 293.15 K)."""
    cap = np.diag([1000.0, 2000.0])
    g = np.array([[-0.5, 0.5], [0.5, -0.75]])
    a = np.linalg.solve(cap, g)
    q = np.linalg.solve(cap, np.array([10.0, 0.25 * 293.15]))
    steady = -np.linalg.solve(a, q)
    out: np.ndarray = steady + expm(a * t) @ (start - steady)
    return out


def test_chain_transient_matches_exact_and_ends_at_steady(chain_setup: EnvSetup) -> None:
    """A transient from 0 C follows the exact solution and ends at the steady value."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    start = np.full(4, 273.15)
    branches, series = transient_point(prob, start, 50.0 * 3600.0, 60.0)
    for t_check in (600.0, 3600.0, 4.0 * 3600.0):
        i = int(np.argmin(np.abs(series.t_s - t_check)))
        exact = _exact(float(series.t_s[i]), start[:2])
        assert np.max(np.abs(series.temps_k[i, :2] - exact)) < 0.05
    assert np.max(np.abs(series.temps_k[-1, :2] - branches[0].temps_k[:2])) < 1e-3
    assert series.imbalance < 1e-3
    assert series.cycle_error_k is None


def test_split_transient_equals_unsplit(chain_setup: EnvSetup) -> None:
    """Two halves chained through the end state equal one run (state files)."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    start = np.full(4, 273.15)
    _, whole = transient_point(prob, start, 7200.0, 60.0)
    _, first = transient_point(prob, start, 3600.0, 60.0)
    _, second = transient_point(prob, first.temps_k[-1].copy(), 3600.0, 60.0)
    assert np.max(np.abs(second.temps_k[-1, :2] - whole.temps_k[-1, :2])) < 1e-3
