"""Regression of the assembled loads: the Assembler reproduces the per-sample and orbit-mean
loads that the code before the coating axis was removed gave for silver_teflon_10mil on
the installed baseline graph at three points (tests/data/regression_silver_teflon.json).

The study's flux sets are replaced by one flux set with the side and the explicit solar,
albedo and OLR of the stored point; the pose is traced with the stored reduced settings.
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.geometry.cache import GeometryResult, GeometrySettings
from tcs.geometry.place import PlacedGeometry, place
from tcs.inputs.env_schema import Environment
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import load_environment, load_graph, load_study
from tcs.inputs.study_schema import FluxSet, Study
from tcs.settings import Configs
from tcs.types import Attitude, Life, Side
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
DATA: dict[str, Any] = json.loads(
    (ROOT / "tests" / "data" / "regression_silver_teflon.json").read_text("utf-8")
)
POINTS: list[dict[str, Any]] = DATA["points"]
REL = 1e-12
ABS_W = 1e-12
FLUX_ID = "regression"

Traced = tuple[Graph, Environment, Study, tuple[PlacedGeometry, GeometryResult]]


def _settings() -> GeometrySettings:
    """The stored reduced trace settings."""
    g = DATA["geometry"]
    settings = GeometrySettings(
        g["rays_per_surface"],
        g["ray_seed"],
        g["visibility_directions"],
        g["visibility_points_per_surface"],
        g["chunk_rays"],
    )
    assert settings == GeometrySettings(20000, 20261125, 500, 144)
    return settings


@pytest.fixture(scope="module")
def traced() -> dict[tuple[str, str], Traced]:
    """Installed inputs and the traced geometry of every (environment, pose) of the points."""
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    study = load_study(ROOT / "study.json").value
    assert graph is not None and study is not None
    out: dict[tuple[str, str], Traced] = {}
    for p in POINTS:
        key = (p["environment"], p["pose"])
        if key in out:
            continue
        env = load_environment(ROOT / "environments" / f"{p['environment']}.json").value
        assert env is not None
        placed = place(graph, env, p["pose"])
        out[key] = (graph, env, study, (placed, geometry_of(placed.kernel(), _settings())))
    return out


def _study(study: Study, p: dict[str, Any]) -> Study:
    """The study with one flux set holding the explicit values of a stored point."""
    first = next(iter(study.flux_sets.values()))
    fs = FluxSet(
        FLUX_ID,
        Side[p["side"].upper()],
        p["albedo"],
        p["olr_w_per_m2"],
        p["solar_w_per_m2"],
        first.prov,
    )
    return dataclasses.replace(study, flux_sets={FLUX_ID: fs})


def _point(p: dict[str, Any]) -> Point:
    """The Point of a stored point."""
    attitude = None if p["attitude"] is None else Attitude[p["attitude"]]
    return Point(
        p["environment"],
        p["pose"],
        attitude,
        p["orientation_index"],
        float(p["beta_deg"]),
        FLUX_ID,
        p["schedule"],
        p["duty"],
        Life[p["life"].upper()],
    )


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    """Largest relative difference, nonzero reference values only."""
    nz = np.abs(want) > 0.0
    if not np.any(nz):
        return 0.0
    return float(np.max(np.abs(got[nz] - want[nz]) / np.abs(want[nz])))


@pytest.mark.parametrize("index", range(len(POINTS)))
def test_loads_equal_stored_loads(
    index: int, traced: dict[tuple[str, str], Traced], configs: Configs
) -> None:
    """Per-sample bands and orbit-mean loads equal the stored values to 1e-12."""
    p = POINTS[index]
    assert configs.loads.flux_steps_per_orbit == DATA["numerics"]["flux_steps_per_orbit"]
    graph, env, study, geometry = traced[(p["environment"], p["pose"])]
    assert study.orbit.albedo_sza_correction == DATA["albedo_sza_correction"]
    assert study.orbit.altitude_m == DATA["altitude_m"]
    setup = EnvSetup(graph, env, _study(study, p), configs, {p["pose"]: geometry})
    asm = Assembler(setup, ViewStore())
    order = [asm.index[name] for name in p["node_names"]]
    assert list(asm.names) == p["node_names"]
    point = _point(p)
    t_s, solar, albedo, earth_ir, _ = asm.flux_bands(point)
    stride = p["sample_stride"]
    np.testing.assert_allclose(t_s[::stride], p["sample_t_s"], rtol=REL, atol=1e-9)
    worst = 0.0
    for band, key in ((solar, "sample_solar_w"), (albedo, "sample_albedo_w"),
                      (earth_ir, "sample_earth_ir_w")):  # fmt: skip
        got = band[::stride][:, order]
        want = np.array(p[key])
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=REL, atol=ABS_W, err_msg=key)
        worst = max(worst, _rel(got, want))
    mean = asm.problem(point, True).mean_loads_w[order]
    want_mean = np.array(p["orbit_mean_loads_w"])
    np.testing.assert_allclose(mean, want_mean, rtol=REL, atol=ABS_W)
    worst = max(worst, _rel(mean, want_mean))
    print(f"point {index}: largest relative difference {worst:.3e}")
