"""Tests of tcs.cases.assemble: networks, loads, absorption per life, sides, constant power."""

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup, periodic_interp, periodic_mean
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.schedule import node_power
from tcs.types import Life

Bench = tuple[Path, Path, Path]


def test_chain_network_and_loads(chain_setup: EnvSetup, chain_points: dict[str, Point]) -> None:
    """Nodes, conductors and the power schedule of the chain bench."""
    asm = Assembler(chain_setup, ViewStore())
    prob = asm.problem(chain_points["orb_0"], True)
    net = prob.network
    assert net.node_names() == ("a", "b", "sink", "space")
    assert [c.name for c in net.conductors] == ["ab", "mount"]
    assert net.rad_links == ()
    assert prob.mount_index == 1
    duty = prob.plan.duty_actual
    assert duty is not None and abs(duty - 0.3) < 1e-12
    assert abs(prob.mean_loads_w[0] - 3.0) < 1e-9
    assert prob.schedule is not None and prob.schedule.period_s == prob.plan.period_s
    assert prob.outputs == (0, 1)


def test_boundary_temperature_follows_the_side(
    chain_setup: EnvSetup, chain_points: dict[str, Point]
) -> None:
    """The sink is at its high value for a high flux set and its low value for a low one."""
    asm = Assembler(chain_setup, ViewStore())
    high = chain_points["st_0"]
    low = dataclasses.replace(high, flux="bench_low")
    sink_high = asm.network(high).nodes[2]
    sink_low = asm.network(low).nodes[2]
    assert sink_high.boundary and sink_low.boundary
    assert sink_high.temp_k == pytest.approx(293.15, abs=1e-12)
    assert sink_low.temp_k == pytest.approx(273.15, abs=1e-12)
    installed_low = dataclasses.replace(high, flux="low_olr")
    assert asm.network(installed_low).nodes[2].temp_k == pytest.approx(273.15)


def test_plate_absorbs_in_ratio_of_absorptances(
    plate_setup: EnvSetup, plate_points: dict[str, Point]
) -> None:
    """A sunlit plate at bol and eol absorbs in the ratio of the absorptances."""
    asm = Assembler(plate_setup, ViewStore())
    point = plate_points["st_90"]
    bol = asm.problem(point, False)
    eol = asm.problem(dataclasses.replace(point, life=Life.EOL), False)
    assert abs(eol.mean_loads_w[0] / bol.mean_loads_w[0] - 0.16 / 0.15) < 1e-12
    expected = 0.15 * 1414.0 * 0.01
    assert abs(bol.mean_loads_w[0] - expected) < 1e-9 * expected
    assert bol.network.rad_links == eol.network.rad_links
    assert bol.e3_error < 1e-12


def test_absorptions_by_life(
    plate_setup: EnvSetup,
    plate_points: dict[str, Point],
    corner_setup: EnvSetup,
    corner_points: dict[str, Point],
) -> None:
    """A finish that ages absorbs differently at bol and eol; one that does not, equally."""
    asm = Assembler(plate_setup, ViewStore())
    point = plate_points["st_90"]
    sol_bol, ir_bol = asm.absorptions(point)
    sol_eol, ir_eol = asm.absorptions(dataclasses.replace(point, life=Life.EOL))
    assert not np.array_equal(sol_bol.to_nodes, sol_eol.to_nodes)
    assert np.array_equal(ir_bol.to_nodes, ir_eol.to_nodes)
    grey = Assembler(corner_setup, ViewStore())
    cpoint = corner_points["st_60"]
    a_bol = grey.absorptions(cpoint)[0]
    a_eol = grey.absorptions(dataclasses.replace(cpoint, life=Life.EOL))[0]
    assert np.array_equal(a_bol.to_nodes, a_eol.to_nodes)
    assert np.array_equal(a_bol.lost, a_eol.lost)


def test_flux_bands_need_no_schedule(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """flux_bands works without a schedule and equals the bands of the scheduled point."""
    asm = Assembler(corner_setup, ViewStore())
    point = corner_points["st_60"]
    bare = dataclasses.replace(point, schedule=None, duty=None)
    a = asm.flux_bands(point)
    b = asm.flux_bands(bare)
    for x, y in zip(a[:4], b[:4], strict=True):
        assert np.array_equal(x, y)
    with pytest.raises(ValueError):
        asm.problem(bare, False)


def test_steady_problem_adds_mode_power(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """steady_problem: environment loads plus the constant power of the mode, no schedule."""
    asm = Assembler(corner_setup, ViewStore())
    point = dataclasses.replace(corner_points["st_60"], schedule=None, duty=None)
    _, solar, albedo, earth_ir, e3 = asm.flux_bands(point)
    env_loads = np.max(solar + albedo + earth_ir, axis=0)
    on = asm.steady_problem(point, env_loads, "on", e3)
    off = asm.steady_problem(point, env_loads, "off", e3)
    power = node_power(corner_setup.graph, "on", asm.names)
    assert power[0] == 2.0
    np.testing.assert_allclose(on.mean_loads_w, env_loads + power, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(off.mean_loads_w, env_loads, rtol=0.0, atol=0.0)
    assert on.schedule is None and on.plan.on_mode == "on" and on.plan.duty_actual is None
    assert on.plan.always_on() and on.e3_error == e3
    assert on.network.node_names() == asm.network(corner_points["st_60"]).node_names()
    with pytest.raises(ValueError):
        asm.steady_problem(point, env_loads[:1], "on", e3)


def test_incident_cache_holds_a_hot_bound(
    corner_setup: EnvSetup, corner_points: dict[str, Point]
) -> None:
    """11 betas for 3 flux sets stay in the incident cache."""
    asm = Assembler(corner_setup, ViewStore())
    base = corner_points["st_60"]
    first = asm.incident(base)
    for flux in ("high_albedo", "high_combined", "high_olr"):
        for beta in np.linspace(-75.0, 75.0, 11):
            asm.incident(dataclasses.replace(base, flux=flux, beta_deg=float(beta)))
    assert asm.incident(base) is first


def test_periodic_helpers() -> None:
    """Periodic interpolation wraps; the mean of a sawtooth is exact."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([[0.0], [1.0], [2.0], [3.0]])
    out = periodic_interp(t, v, 4.0, np.array([3.5, 4.5, -0.5]))
    assert np.allclose(out[:, 0], [1.5, 0.5, 1.5])
    assert math.isclose(float(periodic_mean(t, v, 4.0)[0]), 1.5)


def test_bench_writer_round_trip(
    tmp_path: Path,
    bench_writer: Callable[[Path, dict[str, Any], dict[str, Any], dict[str, Any]], Bench],
    chain_dicts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    """The bench writer writes three files from the chain dictionaries."""
    paths = bench_writer(tmp_path / "w", *chain_dicts)
    assert all(p.exists() for p in paths)
