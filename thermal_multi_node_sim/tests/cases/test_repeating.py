"""Tests of tcs.cases.repeating: repeating orbits against steady states."""

from collections.abc import Callable

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import repeating_orbit
from tcs.settings import Configs


def test_conduction_orbit_mean_equals_steady(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Conduction only: the time mean of the orbit is the steady state of the mean loads."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["orb_0"], True)
    rep = repeating_orbit(prob, configs)
    series = rep.series
    assert rep.converged and series.converged and series.cycle_error_k is not None
    assert rep.orbits == series.orbits >= 2
    tol = configs.orbit.tol_k
    assert np.all(np.abs(series.t_mean_k[:2] - rep.branches[0].temps_k[:2]) < tol)
    assert series.imbalance < 1e-3
    assert series.t_s[0] == 0.0 and abs(series.t_s[-1] - prob.plan.period_s) < 1e-9
    assert np.array_equal(rep.t_max_k, np.max(series.temps_k, axis=0))
    assert np.array_equal(rep.t_min_k, np.min(series.temps_k, axis=0))
    assert rep.t_max_k[0] - rep.t_min_k[0] > 5.0


def test_energy_balance_of_a_radiating_orbit(
    plate_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """A radiating plate in a repeating orbit balances its energy (rule E1)."""
    point = make_point(plate_setup, 45.0, "off")
    rep = repeating_orbit(Assembler(plate_setup, ViewStore()).problem(point, True), configs)
    assert rep.converged
    assert rep.series.imbalance < 1e-3
    assert rep.series.t_mean_k[0] < rep.branches[0].temps_k[0]
    assert rep.t_max_k[0] - rep.t_min_k[0] > 20.0
