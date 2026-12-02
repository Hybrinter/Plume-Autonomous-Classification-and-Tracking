"""Tests of tcs.cases.series: statistics of a solver result."""

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.series import make_series
from tcs.settings import Configs
from tcs.solve import solve_transient


def test_series_of_a_transient(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Rate, mean and the mount flow of a short transient."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["st_0"], True)
    assert prob.schedule is not None
    res = solve_transient(
        prob.network, prob.schedule, np.full(4, 293.15), 600.0, 60.0, configs.integrator
    )
    series = make_series(prob, res, False)
    assert series.cycle_error_k is None and series.switch_on.shape == (len(res.t_s), 0)
    assert abs(series.rate_k_per_min[0] - 0.6) < 0.02
    assert series.q_mount_w is not None and series.q_mount_w[1] < 1.0
    assert series.imbalance < 1e-3
