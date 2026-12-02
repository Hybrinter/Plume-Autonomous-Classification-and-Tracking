"""Tests of tcs.cases.accumulate: running sums equal the statistics of the full history."""

import numpy as np
import pytest
from tcs.cases.accumulate import Accumulator
from tcs.cases.assemble import Assembler, EnvSetup, Problem
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.series import make_series
from tcs.settings import Configs
from tcs.solve import OrbitSegment, OrbitStepper
from tcs.types import TransientResult

REL = 1e-9


def _segments(prob: Problem, start: float, configs: Configs, part_s: float) -> list[OrbitSegment]:
    """Three whole orbits and a part orbit of a problem from a uniform start."""
    assert prob.schedule is not None
    n = len(prob.network.nodes)
    stepper = OrbitStepper(prob.network, prob.schedule, np.full(n, start), 30.0,
                           configs.integrator)  # fmt: skip
    out = [stepper.step() for _ in range(3)]
    out.append(stepper.step_to(part_s))
    return out


def _full(segments: list[OrbitSegment], period: float) -> TransientResult:
    """The concatenated history of segments that each start at orbit noon."""
    t = [segments[0].t_s] + [k * period + s.t_s[1:] for k, s in enumerate(segments) if k]
    temps = [segments[0].temps_k] + [s.temps_k[1:] for s in segments[1:]]
    sw = [segments[0].switch_on] + [s.switch_on[1:] for s in segments[1:]]
    return TransientResult(("x",), np.concatenate(t), np.concatenate(temps),
                           np.concatenate(sw), True, 0, 0.0)  # fmt: skip


@pytest.mark.parametrize("bench", ["chain", "corner"])
def test_totals_equal_series_of_full_history(
    bench: str,
    chain_setup: EnvSetup,
    chain_points: dict[str, Point],
    corner_setup: EnvSetup,
    corner_points: dict[str, Point],
    configs: Configs,
) -> None:
    """Imbalance, mean, rates and mount flow of the sums equal make_series of the history."""
    if bench == "chain":
        prob = Assembler(chain_setup, ViewStore()).problem(chain_points["orb_0"], True)
    else:
        prob = Assembler(corner_setup, ViewStore()).problem(corner_points["st_60"], True)
    period = prob.plan.period_s
    segments = _segments(prob, 260.0, configs, 0.4 * period)
    acc = Accumulator(prob)
    for s in segments:
        acc.add(s)
    got = acc.totals()
    full = _full(segments, period)
    want = make_series(prob, full, False)
    assert got.duration_s == pytest.approx(3.4 * period, rel=1e-12)
    assert got.imbalance == pytest.approx(want.imbalance, rel=REL, abs=1e-15)
    np.testing.assert_allclose(got.t_mean_k, want.t_mean_k, rtol=REL)
    np.testing.assert_allclose(got.rate_k_per_min, want.rate_k_per_min, rtol=REL)
    np.testing.assert_array_equal(got.t_max_k, np.max(full.temps_k, axis=0))
    np.testing.assert_array_equal(got.t_min_k, np.min(full.temps_k, axis=0))
    if bench == "chain":
        assert got.q_mount_w is not None and want.q_mount_w is not None
        np.testing.assert_allclose(got.q_mount_w, want.q_mount_w, rtol=REL)
    else:
        assert got.q_mount_w is None and want.q_mount_w is None
    assert got.imbalance < configs.checks.energy_imbalance_max


def test_orbit_boundary_step_counts_once(
    chain_setup: EnvSetup, chain_points: dict[str, Point]
) -> None:
    """Two hand-made segments: the jump across the boundary is one step, counted once."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["orb_0"], True)
    sw = np.zeros((2, 0), dtype=bool)
    flat = np.array([[300.0, 300.0, 293.15, 3.0], [300.0, 300.0, 293.15, 3.0]])
    jump = np.array([[300.0, 300.0, 293.15, 3.0], [360.0, 300.0, 293.15, 3.0]])
    t = np.array([0.0, 60.0])
    acc = Accumulator(prob)
    acc.add(OrbitSegment(t, flat, sw))
    acc.add(OrbitSegment(t, jump, sw))
    got = acc.totals()
    assert got.duration_s == 120.0
    assert got.t_mean_k[0] == pytest.approx((300.0 * 60.0 + 330.0 * 60.0) / 120.0)
    assert got.rate_k_per_min[0] == pytest.approx(60.0)
    assert got.rate_k_per_min[1] == 0.0
    assert got.t_max_k[0] == 360.0 and got.t_min_k[0] == 300.0
    with pytest.raises(ValueError):
        Accumulator(prob).totals()
