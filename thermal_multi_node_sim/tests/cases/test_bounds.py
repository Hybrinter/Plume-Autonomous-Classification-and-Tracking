"""Tests of tcs.cases.bounds: envelope, cold loads and the bracket of the repeating orbit."""

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.bounds import (
    bound_fluxes,
    cold_loads,
    envelope_samples,
    hot_envelope,
    solve_cold_bound,
    solve_hot_bound,
)
from tcs.cases.energy import steady_imbalance
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.repeating import repeating_orbit
from tcs.cases.schedule import power_at
from tcs.orbit import sun_directions, sunlit_fraction
from tcs.settings import Configs
from tcs.solve import solve_cyclic, solve_steady
from tcs.types import Conductor, Life, LoadSchedule, Network, Node, RadLink, Side

BETAS = (0.0, 30.0, 60.0)
EDGE_LIT_BETA = 0.0
EDGE_DARK_BETA = 7.0


def test_sunlit_samples_have_at_least_half_weight() -> None:
    """Wherever a sample is sunlit, its sunlit fraction is at least 0.5."""
    for n in (24, 97, 1440):
        for beta in np.arange(0.0, 76.0, 2.5):
            _, _, _, sunlit = sun_directions(float(beta), 410000.0, n)
            lit = sunlit_fraction(float(beta), 410000.0, n)
            assert np.all(lit[sunlit] >= 0.5)


def test_random_network_is_bracketed(configs: Configs) -> None:
    """Steady states of the per-node largest and smallest loads bracket the repeating orbit."""
    rng = np.random.default_rng(20261202)
    names = [f"n{i}" for i in range(6)]
    nodes = [Node(n, float(rng.uniform(200.0, 3000.0)), False, 290.0) for n in names]
    nodes += [Node("sink", 0.0, True, 270.0), Node("space", 0.0, True, 3.0)]
    conds = [Conductor(f"c{i}", names[i], names[i + 1], float(rng.uniform(0.05, 1.0)), None)
             for i in range(5)] + [Conductor("cs", names[2], "sink", 0.3, None)]  # fmt: skip
    rads = [RadLink(f"r{i}", n, "space", float(rng.uniform(0.002, 0.02))) for i, n in
            enumerate(names)] + [RadLink("r05", names[0], names[5], 0.01)]  # fmt: skip
    net = Network(tuple(nodes), tuple(conds), tuple(rads))
    period = 5400.0
    t = np.linspace(0.0, period, 37)[:-1]
    q = np.zeros((t.size, len(nodes)))
    q[:, :6] = rng.uniform(0.0, 20.0, size=(t.size, 6))
    schedule = LoadSchedule(t, q, period)
    orbit = configs.orbit
    res = solve_cyclic(net, schedule, orbit.dt_s, orbit.tol_k, orbit.max_orbits,
                       configs.steady, configs.integrator)  # fmt: skip
    assert res.converged
    hot = solve_steady(net, q.max(axis=0), configs.steady)
    cold = solve_steady(net, q.min(axis=0), configs.steady)
    assert hot.converged and cold.converged
    assert np.all(hot.temps_k[None, :6] >= res.temps_k[:, :6])
    assert np.all(cold.temps_k[None, :6] <= res.temps_k[:, :6])


def test_bench_bounds_bracket_the_repeating_orbit(
    corner_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """Hot and cold bounds of the corner bench bracket its repeating orbit at both lives."""
    asm = Assembler(corner_setup, ViewStore())
    point = make_point(corner_setup, 60.0, "win")
    hot = solve_hot_bound(asm, point, BETAS, "on", configs)
    cold = solve_cold_bound(asm, point, "off", configs)
    (hot_br,) = hot.branches
    (cold_br,) = cold.branches
    assert hot_br.converged and cold_br.converged
    for life in (Life.BOL, Life.EOL):
        rep = repeating_orbit(asm.problem(dataclasses.replace(point, life=life), True), configs)
        temps = rep.series.temps_k[:, :2]
        assert np.all(hot_br.temps_k[None, :2] >= temps)
        assert np.all(cold_br.temps_k[None, :2] <= temps)


def test_envelope_equals_the_largest_sample_load(
    corner_setup: EnvSetup, make_point: Callable[..., Point]
) -> None:
    """Envelope loads, their beta, sample and life, and the two totals from the bands."""
    asm = Assembler(corner_setup, ViewStore())
    point = make_point(corner_setup, 45.0, "win", "bench_low", Life.EOL)
    env = hot_envelope(asm, point, BETAS)
    altitude = corner_setup.study.orbit.altitude_m
    totals: dict[tuple[float, Life], np.ndarray] = {}
    for beta in BETAS:
        for life in (Life.BOL, Life.EOL):
            p = dataclasses.replace(point, beta_deg=beta, life=life)
            _, solar, albedo, earth_ir, _ = asm.flux_bands(p)
            sunlit = asm.incident(p).incident.sunlit
            lit = sunlit_fraction(beta, altitude, solar.shape[0])
            weight = np.where(sunlit, 1.0 / np.where(lit > 0.0, lit, 1.0), 1.0)
            totals[(beta, life)] = solar * weight[:, None] + albedo + earth_ir
    stack = np.stack(list(totals.values()))  # (B * L, T, N)
    np.testing.assert_allclose(env.loads_w, stack.max(axis=(0, 1)), rtol=1e-14)
    n_t = stack.shape[1]
    for j in range(2):
        k = int(env.sample[j])
        assert totals[(float(env.beta_deg[j]), env.life[j])][k, j] == env.loads_w[j]
        assert env.angle_deg[j] == pytest.approx(360.0 * k / n_t)
    assert env.envelope_total_w == pytest.approx(float(env.loads_w[:2].sum()), rel=1e-14)
    instant = max(float(np.max(v[:, :2].sum(axis=1))) for v in totals.values())
    assert env.instant_total_w == pytest.approx(instant, rel=1e-14)
    assert env.instant_total_w <= env.envelope_total_w
    assert env.flux == "bench_low" and env.e3_error < 1e-12


def test_eclipse_edge_weights(corner_setup: EnvSetup, make_point: Callable[..., Point]) -> None:
    """A sunlit edge sample takes weight 1; an eclipsed sample keeps its sunlit part."""
    asm = Assembler(corner_setup, ViewStore())
    altitude = corner_setup.study.orbit.altitude_m
    lit_point = make_point(corner_setup, EDGE_LIT_BETA, "win", "bench_low")
    _, solar, albedo, earth_ir, _ = asm.flux_bands(lit_point)
    sunlit = asm.incident(lit_point).incident.sunlit
    lit = sunlit_fraction(EDGE_LIT_BETA, altitude, solar.shape[0])
    (edge,) = np.flatnonzero(sunlit & (lit > 0.0) & (lit < 1.0))[:1]
    assert np.any(solar[edge] > 0.0)
    total = envelope_samples(solar, albedo, earth_ir, sunlit, lit)
    np.testing.assert_allclose(total[edge], solar[edge] / lit[edge] + albedo[edge] + earth_ir[edge])
    assert np.all(total[edge] >= solar[edge] + albedo[edge] + earth_ir[edge])
    env = hot_envelope(asm, lit_point, (EDGE_LIT_BETA,))
    assert np.all(env.loads_w >= total[edge])
    dark_point = make_point(corner_setup, EDGE_DARK_BETA, "win", "bench_low")
    _, solar, albedo, earth_ir, _ = asm.flux_bands(dark_point)
    sunlit = asm.incident(dark_point).incident.sunlit
    lit = sunlit_fraction(EDGE_DARK_BETA, altitude, solar.shape[0])
    (dark,) = np.flatnonzero(~sunlit & (lit > 0.0))[:1]
    assert np.any(solar[dark] > 0.0)
    total = envelope_samples(solar, albedo, earth_ir, sunlit, lit)
    np.testing.assert_array_equal(total[dark], solar[dark] + albedo[dark] + earth_ir[dark])


def test_envelope_is_never_below_the_integrator_loads(
    corner_setup: EnvSetup, make_point: Callable[..., Point]
) -> None:
    """At every schedule sample, beta and life the environment load is at most the envelope."""
    asm = Assembler(corner_setup, ViewStore())
    point = make_point(corner_setup, 0.0, "win", "bench_low")
    env = hot_envelope(asm, point, BETAS)
    for beta in BETAS:
        for life in (Life.BOL, Life.EOL):
            prob = asm.problem(dataclasses.replace(point, beta_deg=beta, life=life), True)
            assert prob.schedule is not None
            sched = prob.schedule
            power = power_at(prob.plan, corner_setup.graph, asm.names, sched.t_s)
            env_part = sched.q_w - power
            assert np.all(env.loads_w[None, :] >= env_part - 1e-12)


def test_cold_loads_are_earth_infrared_only(
    corner_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """Cold loads: the constant Earth infrared band; two low flux sets differ by OLR alone."""
    asm = Assembler(corner_setup, ViewStore())
    point = make_point(corner_setup, 30.0, "win", "bench_low", Life.EOL)
    cold = cold_loads(asm, point)
    assert np.all(cold.loads_w[:2] > 0.0)
    for beta in (0.0, 60.0):
        for life in (Life.BOL, Life.EOL):
            p = dataclasses.replace(point, beta_deg=beta, life=life)
            _, solar, albedo, earth_ir, _ = asm.flux_bands(p)
            assert np.max(np.ptp(earth_ir, axis=0)) <= 1e-12 * np.max(earth_ir)
            np.testing.assert_allclose(earth_ir[0], cold.loads_w, rtol=1e-12)
            assert np.max(solar + albedo) > 0.0
    solved = solve_cold_bound(asm, point, "off", configs)
    np.testing.assert_array_equal(solved.env_loads_w, cold.loads_w)
    np.testing.assert_array_equal(solved.problem.mean_loads_w, cold.loads_w)
    assert solved.envelope is None and solved.problem.schedule is None
    other = cold_loads(asm, dataclasses.replace(point, flux="low_albedo"))
    np.testing.assert_allclose(other.loads_w, cold.loads_w * 239.0 / 200.0, rtol=1e-12)


def test_bound_balance_uses_the_bound_loads(
    corner_setup: EnvSetup, make_point: Callable[..., Point], configs: Configs
) -> None:
    """E1 of a bound branch is small and computed with the bound loads and mode power."""
    asm = Assembler(corner_setup, ViewStore())
    point = make_point(corner_setup, 60.0, "win", "bench_low")
    for bound in (solve_hot_bound(asm, point, BETAS, "on", configs),
                  solve_cold_bound(asm, point, "on", configs)):  # fmt: skip
        (br,) = bound.branches
        assert br.imbalance < configs.checks.energy_imbalance_max
        net = bound.problem.network
        np.testing.assert_allclose(bound.problem.mean_loads_w[:2],
                                   bound.env_loads_w[:2] + np.array([2.0, 0.0]))  # fmt: skip
        assert br.imbalance == steady_imbalance(
            net, br.temps_k, bound.problem.mean_loads_w, br.switch_on
        )
        orbit_mean = asm.problem(point, False).mean_loads_w
        assert steady_imbalance(net, br.temps_k, orbit_mean, br.switch_on) > 0.01


def test_bound_fluxes_in_file_order(corner_setup: EnvSetup) -> None:
    """The flux sets of each side in the order of the study file."""
    study = corner_setup.study
    assert bound_fluxes(study, Side.HIGH) == ("high_albedo", "high_combined", "high_olr",
                                              "bench_high")  # fmt: skip
    assert bound_fluxes(study, Side.LOW) == ("low_albedo", "low_combined", "low_olr", "bench_low")
