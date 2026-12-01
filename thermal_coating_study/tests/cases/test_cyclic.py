"""Tests of tcs.cases.cyclic: repeating orbits against steady states."""

from dataclasses import replace

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.cyclic import cyclic_point
from tcs.cases.points import grid_points
from tcs.resolve.exchange import Life


def test_conduction_orbit_mean_equals_steady(chain_setup: EnvSetup) -> None:
    """Conduction only: the time mean of the orbit is the steady state of the mean loads."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[1])[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    branches, series = cyclic_point(prob, setup.study.numerics)
    assert series.converged and series.cycle_error_k is not None
    tol = setup.study.numerics.cyclic_tol_k
    assert np.all(np.abs(series.t_mean_k[:2] - branches[0].temps_k[:2]) < tol)
    assert series.imbalance < 1e-3
    assert series.t_s[0] == 0.0 and abs(series.t_s[-1] - prob.plan.period_s) < 1e-9
    assert np.max(series.temps_k[:, 0]) - np.min(series.temps_k[:, 0]) > 5.0


def test_energy_balance_of_a_radiating_orbit(plate_setup: EnvSetup) -> None:
    """A radiating plate in a repeating orbit balances its energy (rule E1)."""
    setup = plate_setup
    case = setup.env.cases[0]
    point = grid_points(setup.env, setup.study, replace(case, beta_deg=(45.0,)))[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, True)
    branches, series = cyclic_point(prob, setup.study.numerics)
    assert series.converged
    assert series.imbalance < 1e-3
    assert series.t_mean_k[0] < branches[0].temps_k[0]
    assert np.max(series.temps_k[:, 0]) - np.min(series.temps_k[:, 0]) > 20.0
