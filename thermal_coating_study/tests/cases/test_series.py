"""Tests of tcs.cases.series: statistics of a solver result."""

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.series import make_series
from tcs.resolve.exchange import Life
from tcs.solve import solve_transient


def test_series_of_a_transient(chain_setup: EnvSetup) -> None:
    """Rate, mean and the mount flow of a short transient."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    assert prob.schedule is not None
    res = solve_transient(prob.network, prob.schedule, np.full(4, 293.15), 600.0, 60.0)
    series = make_series(prob, res, False)
    assert series.cycle_error_k is None and series.switch_on.shape == (len(res.t_s), 0)
    assert abs(series.rate_k_per_min[0] - 0.6) < 0.02
    assert series.q_mount_w is not None and series.q_mount_w[1] < 1.0
    assert series.imbalance < 1e-3
