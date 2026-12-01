"""Tests of tcs.cases.schedule: noon window, clipping, mode and power samples."""

from pathlib import Path

import numpy as np
from tcs.cases.schedule import (
    mode_at,
    mode_plan,
    node_power,
    on_fraction,
    sample_times,
    sunlit_at,
)
from tcs.env import eclipse_fraction, orbit_period_s, sun_directions
from tcs.inputs.load import load_graph, load_study

ROOT = Path(__file__).resolve().parents[2]
STUDY = load_study(ROOT / "study.json").value
GRAPH = load_graph(ROOT / "graphs" / "baseline.json").value
PERIOD = orbit_period_s(410000.0)


def test_window_is_clipped_to_the_sunlit_arc() -> None:
    """Duty 1 at beta 0 images only in sunlight; at beta 75 (no eclipse) all orbit."""
    assert STUDY is not None
    plan = mode_plan(STUDY, "imaging", 1.0, 0.0, PERIOD)
    assert plan.duty_actual is not None
    assert abs(plan.duty_actual - (1.0 - eclipse_fraction(0.0, 410000.0))) < 1e-12
    assert mode_plan(STUDY, "imaging", 1.0, 75.0, PERIOD).always_on()
    assert mode_plan(STUDY, "imaging", 0.0, 0.0, PERIOD).always_off()
    assert mode_plan(STUDY, "idle", None, 0.0, PERIOD).duty_actual is None


def test_modes_and_power_follow_the_samples() -> None:
    """On inside the window, off outside; the mean power is the duty exactly."""
    assert STUDY is not None and GRAPH is not None
    plan = mode_plan(STUDY, "imaging", 0.5, 75.0, PERIOD)
    h = plan.half_window_s
    modes = mode_at(plan, np.array([0.0, h, h + 1.0, PERIOD / 2, PERIOD - h, PERIOD - h + 1.0]))
    assert modes == ("imaging", "imaging", "idle", "idle", "idle", "imaging")
    t = sample_times(np.linspace(0.0, PERIOD, 360, endpoint=False), plan)
    assert np.all(np.diff(t) > 0.0) and h in t and h + 1.0 in t
    share = on_fraction(plan, t)
    nxt = np.append(share[1:], share[0])
    mean = np.sum(0.5 * (share + nxt) * np.diff(np.append(t, PERIOD))) / PERIOD
    assert abs(mean - 0.5) < 1e-12
    names = tuple(n.id for n in GRAPH.nodes)
    assert abs(float(np.sum(node_power(GRAPH, "imaging", names))) - 50.0) < 1e-9


def test_sunlit_matches_the_kept_grid() -> None:
    """sunlit_at repeats the umbra test of env.sun_directions."""
    t, period, _, sunlit = sun_directions(10.0, 410000.0, 360)
    assert np.array_equal(sunlit_at(10.0, 410000.0, period, t), sunlit)
