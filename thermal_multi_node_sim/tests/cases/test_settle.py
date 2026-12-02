"""Tests of tcs.cases.settle: the transient run, its settle rule and its per-orbit values."""

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup, Problem
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import RepeatingOrbit, repeating_orbit
from tcs.cases.series import make_series
from tcs.cases.settle import (
    Duration,
    Stopped,
    TransientRun,
    UntilSettled,
    confirmed,
    run_transient,
    settle_orbits,
)
from tcs.settings import Configs
from tcs.types import TransientResult

REL = 1e-9


def _chain(setup: EnvSetup, points: dict[str, Point]) -> Problem:
    """The chain bench with the win schedule at beta 0."""
    return Assembler(setup, ViewStore()).problem(points["orb_0"], True)


def _uniform(prob: Problem, temp_k: float) -> np.ndarray:
    """A uniform start state."""
    return np.full(len(prob.network.nodes), temp_k)


def _settle(rep: RepeatingOrbit, max_orbits: int) -> UntilSettled:
    """The settle rule against the peaks of a repeating orbit."""
    return UntilSettled(rep.t_max_k, rep.t_min_k, max_orbits)


def test_settle_bookkeeping_takes_the_last_entry() -> None:
    """A node that leaves the tolerance and comes back settles at its last entry."""
    within = np.array(
        [[False, True, True, False], [True, True, False, False], [False, True, True, False],
         [True, True, True, False], [True, True, True, True]]
    )  # fmt: skip
    assert settle_orbits(within).tolist() == [4, 1, 3, 5]
    assert settle_orbits(within[:3]).tolist() == [0, 1, 3, 0]
    assert settle_orbits(np.zeros((0, 2), dtype=bool)).tolist() == [0, 0]
    assert not confirmed(within, 2)
    assert confirmed(within, 1)
    assert confirmed(within[:, 1:2], 5) and not confirmed(within[:, 1:2], 6)


def test_start_at_the_reference_end_settles_at_once(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """From the end state of its reference orbit every node is within from orbit 1.

    By the definition the settling orbit is then 1 and the run stops after
    settle_confirm_orbits orbits.
    """
    prob = _chain(chain_setup, chain_points)
    rep = repeating_orbit(prob, configs)
    run = run_transient(prob, rep.series.temps_k[-1], _settle(rep, 50), configs)
    confirm = configs.transient.settle_confirm_orbits
    assert run.stopped is Stopped.SETTLED
    assert run.settle_orbit_all == 1 and run.orbits_run == confirm
    assert run.settle_time_s == pytest.approx(prob.plan.period_s)
    assert run.within is not None and bool(np.all(run.within))
    assert run.d_max_k is not None and np.max(np.abs(run.d_max_k)) < 0.01


def test_uniform_start_settles_on_the_reference_peaks(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """From 0 C the run settles; its last-orbit peaks are within the tolerance."""
    prob = _chain(chain_setup, chain_points)
    rep = repeating_orbit(prob, configs)
    run = run_transient(prob, _uniform(prob, 273.15), _settle(rep, 200), configs)
    tol = configs.transient.settle_tol_k
    confirm = configs.transient.settle_confirm_orbits
    assert run.stopped is Stopped.SETTLED
    assert run.settle_orbit_all is not None and 1 < run.settle_orbit_all
    assert run.orbits_run >= run.settle_orbit_all + confirm - 1
    assert np.all(np.abs(run.orbit_max_k[-1] - rep.t_max_k) <= tol)
    assert np.all(np.abs(run.orbit_min_k[-1] - rep.t_min_k) <= tol)
    assert run.settle_orbit is not None and run.settle_orbit.tolist()[2:] == [1, 1]
    assert run.duration_s == pytest.approx(run.orbits_run * prob.plan.period_s)
    assert run.orbit_max_k.shape == (run.orbits_run, 4) and not run.last_is_partial
    assert run.history is None


def test_max_orbits_gives_distances_of_unsettled_nodes(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """At max_orbits the run is not settled; the distances show what remains."""
    prob = _chain(chain_setup, chain_points)
    rep = repeating_orbit(prob, configs)
    run = run_transient(prob, _uniform(prob, 273.15), _settle(rep, 2), configs)
    tol = configs.transient.settle_tol_k
    assert run.stopped is Stopped.MAX_ORBITS and run.orbits_run == 2
    assert run.settle_orbit_all == 0 and run.settle_time_s is None
    assert run.d_max_k is not None and run.d_min_k is not None and run.within is not None
    assert run.d_max_k.shape == (2, 4)
    outside = ~run.within[-1]
    assert outside[0] and outside[1]
    far = np.maximum(np.abs(run.d_max_k[-1]), np.abs(run.d_min_k[-1]))
    assert np.all(far[outside] > tol)
    assert np.all(run.d_max_k[-1, :2] < 0.0)


def test_boundary_nodes_are_not_tested(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Reference peaks of boundary nodes do not matter; they count as settled from orbit 1."""
    prob = _chain(chain_setup, chain_points)
    rep = repeating_orbit(prob, configs)
    ref_max = rep.t_max_k.copy()
    ref_min = rep.t_min_k.copy()
    ref_max[2:] = 1000.0
    ref_min[2:] = 1.0
    start = rep.series.temps_k[-1]
    run = run_transient(prob, start, UntilSettled(ref_max, ref_min, 10), configs)
    assert run.stopped is Stopped.SETTLED and run.settle_orbit_all == 1
    assert run.settle_orbit is not None and run.settle_orbit.tolist() == [1, 1, 1, 1]
    assert run.within is not None and bool(np.all(run.within[:, 2:]))


def test_environment_diffusion_node_is_tested(
    tray_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """The tray (environment diffusion node) is tested: a wrong tray reference never settles."""
    point = make_point(tray_setup, 0.0, "win")
    asm = Assembler(tray_setup, ViewStore())
    prob = asm.problem(point, True)
    tray = asm.index["tray"]
    assert not prob.network.nodes[tray].boundary
    rep = repeating_orbit(prob, configs)
    start = rep.series.temps_k[-1]
    good = run_transient(prob, start, _settle(rep, 10), configs)
    assert good.stopped is Stopped.SETTLED and good.settle_orbit_all == 1
    ref_max = rep.t_max_k.copy()
    ref_max[tray] += 1.0
    bad = run_transient(prob, start, UntilSettled(ref_max, rep.t_min_k, 3), configs)
    assert bad.stopped is Stopped.MAX_ORBITS and bad.settle_orbit_all == 0
    assert bad.settle_orbit is not None and bad.settle_orbit[tray] == 0
    assert bad.d_max_k is not None and bad.d_max_k[-1, tray] == pytest.approx(-1.0, abs=0.01)


def test_until_settled_orbits_are_bit_identical_to_the_repeating_orbit(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Same start, same dt_s and grid: the last orbit equals the repeating orbit bit for bit."""
    prob = _chain(chain_setup, chain_points)
    rep = repeating_orbit(prob, configs)
    never = UntilSettled(rep.t_max_k + 1000.0, rep.t_min_k, rep.orbits)
    run = run_transient(prob, rep.branches[0].temps_k, never, configs)
    assert run.orbits_run == rep.orbits
    assert np.array_equal(run.last_orbit.t_s, rep.series.t_s)
    assert np.array_equal(run.last_orbit.temps_k, rep.series.temps_k)
    assert np.array_equal(run.orbit_max_k[-1], rep.t_max_k)
    assert np.array_equal(run.final_k, rep.series.temps_k[-1])


def _series_of(prob: Problem, run: TransientRun) -> TransientResult:
    """The kept history of a run as a solver result."""
    h = run.history
    assert h is not None
    return TransientResult(run.node_names, h.t_s, h.temps_k, h.switch_on, True, 0, 0.0)


@pytest.mark.parametrize("orbits", [3.0, 2.37])
def test_totals_equal_the_full_history(
    orbits: float, chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Accumulated totals equal make_series of the kept history; keeping it changes nothing."""
    prob = _chain(chain_setup, chain_points)
    period = prob.plan.period_s
    stop = Duration(orbits * period)
    start = _uniform(prob, 273.15)
    kept = run_transient(prob, start, stop, configs, keep_history=True)
    lean = run_transient(prob, start, stop, configs)
    partial = orbits != 3.0
    assert kept.stopped is Stopped.DURATION and kept.last_is_partial is partial
    assert kept.orbits_run == int(orbits) and kept.orbit_max_k.shape[0] == 3
    assert kept.within is None and kept.settle_orbit_all is None
    assert kept.duration_s == pytest.approx(orbits * period, rel=1e-12)
    assert lean.history is None and kept.history is not None
    assert kept.history.t_s[-1] == pytest.approx(orbits * period, rel=1e-12)
    assert np.all(np.diff(kept.history.t_s) > 0.0)
    want = make_series(prob, _series_of(prob, kept), False)
    got = kept.totals
    assert got.imbalance == pytest.approx(want.imbalance, rel=REL, abs=1e-15)
    np.testing.assert_allclose(got.t_mean_k, want.t_mean_k, rtol=REL)
    np.testing.assert_allclose(got.rate_k_per_min, want.rate_k_per_min, rtol=REL)
    assert got.q_mount_w is not None and want.q_mount_w is not None
    np.testing.assert_allclose(got.q_mount_w, want.q_mount_w, rtol=REL)
    for a, b in ((got.t_mean_k, lean.totals.t_mean_k), (got.t_max_k, lean.totals.t_max_k),
                 (got.rate_k_per_min, lean.totals.rate_k_per_min)):  # fmt: skip
        assert np.array_equal(a, b)
    assert got.imbalance == lean.totals.imbalance and got.q_mount_w == lean.totals.q_mount_w
    assert np.array_equal(kept.final_k, kept.history.temps_k[-1])
    assert kept.last_orbit.t_s[-1] == pytest.approx(period)
    assert np.array_equal(kept.orbit_max_k, lean.orbit_max_k)


def test_short_duration_keeps_the_part_orbit(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """A run shorter than one orbit has one part-orbit row and keeps it as the last orbit."""
    prob = _chain(chain_setup, chain_points)
    run = run_transient(prob, _uniform(prob, 273.15), Duration(1000.0), configs)
    assert run.orbits_run == 0 and run.last_is_partial and run.orbit_max_k.shape == (1, 4)
    assert run.last_orbit.t_s[-1] == pytest.approx(1000.0)
    bad = dataclasses.replace(Duration(1.0), seconds=0.0)
    with pytest.raises(ValueError):
        run_transient(prob, _uniform(prob, 273.15), bad, configs)
