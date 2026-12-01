"""Tests of tcs.cases.onepoint: one point and its flows."""

import pytest
from tcs.cases.assemble import EnvSetup
from tcs.cases.onepoint import point_conditions, solve_point_flows
from tcs.resolve.exchange import Life


def test_orbit_point_of_the_chain(chain_setup: EnvSetup) -> None:
    """The orbit case at beta 30: names, flows and temperatures over the orbit."""
    out = solve_point_flows(chain_setup, Life.EOL, "orb", "az93", None, 30.0, None)
    assert out.point.name == "beta+30" and out.solution.series is not None
    mean, low, high = out.temps_c["a"]
    assert low < mean < high and abs(mean - 38.0) < 0.05
    assert set(out.end_c) == {"a", "b"}
    assert any(r.id == "mount" for r in out.flows)


def test_transient_and_unknown_are_refused(chain_setup: EnvSetup) -> None:
    """Transients and unknown cases raise ValueError."""
    with pytest.raises(ValueError):
        solve_point_flows(chain_setup, Life.BOL, "tr", "az93", None, 0.0, None)
    with pytest.raises(ValueError):
        solve_point_flows(chain_setup, Life.BOL, "nope", "az93", None, 0.0, None)
    point = point_conditions(chain_setup.env, chain_setup.study, chain_setup.env.cases[2],
                             None, 10.0, None)  # fmt: skip
    assert point.cond.schedule == "on" and point.cond.pose == "p"
