"""Tests of tcs.resolve.build on the installed example: view factors against an independent
brute-force reference, back hits, the bookkeeping of rule E3, rule G8, frames of a free
environment, determinism.

The reference numbers come from a separate ray tracer (400,000 rays, unclosed, exact
directions for the sky regions). Here the example is traced with 40,000 rays and a map of
1000 directions; the Monte Carlo standard error of a factor near 0.24 is then
sqrt(0.24 x 0.76 / 40000) = 0.0021, so the acceptance tolerance of 0.01 is about 4.5
standard errors; the map split adds a few 0.001.
"""

import dataclasses
import functools
import json
from pathlib import Path

import numpy as np
import pytest
from tcs.cases import envload
from tcs.geometry.cache import GeometryResult, GeometrySettings
from tcs.geometry.place import PlacedGeometry, place
from tcs.inputs.env_schema import Environment
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import load_environment, load_graph, load_study
from tcs.inputs.load_config import DEFAULT_CONFIG_DIR, load_configs
from tcs.inputs.study_schema import Study
from tcs.resolve import build
from tcs.resolve.build import BuildResult, build_resolved, poses_used, reference_points
from tcs.resolve.refloads import flux_params, g8_findings
from tcs.resolve.resolved import resolved_json
from tcs.settings import Configs
from tcs.types import Severity
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
TOL = 0.01
REFERENCE = {
    "port_outer": {
        "pc_plate": 0.2401, "facility_underside": 0.0625, "elc_wall_port": 0.3749,
        "elc_deck_upper": 0.1941, "space": 0.1284, "station": 0.5690,
    },
    "stbd_outer": {
        "pc_plate": 0.2398, "facility_underside": 0.0071, "starboard_far": 0.2044,
        "space": 0.5488,
    },
    "backstop_outer": {
        "space": 0.4891, "facility_underside": 0.2191, "elc_wall_port": 0.0980,
        "elc_deck_upper": 0.0714, "starboard_far": 0.0592, "pc_plate": 0.0631,
    },
    "plate_floor": {
        "asm_back": 0.2785, "stbd_inner": 0.153, "port_inner": 0.151, "space": 0.1335,
        "backstop_inner": 0.1185,
    },
}  # fmt: skip


@functools.cache
def _inputs() -> tuple[Graph, Environment, Environment, Study]:
    """The installed example: graph, on_facility, transfer, study."""
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    on = load_environment(ROOT / "environments" / "on_facility.json").value
    tr = load_environment(ROOT / "environments" / "transfer.json").value
    study = load_study(ROOT / "study.json").value
    assert graph is not None and on is not None and tr is not None and study is not None
    return graph, on, tr, study


@functools.cache
def _configs() -> Configs:
    """The installed configuration."""
    configs = load_configs(DEFAULT_CONFIG_DIR).value
    assert configs is not None
    return configs


def _build(
    graph: Graph, env: Environment, study: Study, placed: PlacedGeometry, geo: GeometryResult
) -> BuildResult:
    """build_resolved with fixed hashes and the installed configuration."""
    cfg = _configs()
    hashes = ("g" * 64, "e" * 64)
    store = envload.ViewStore()
    return build_resolved(graph, env, study, placed, geo, hashes, cfg.geometry, cfg.loads, store)


@functools.cache
def _traced(
    env_name: str, pose: str, rays: int, dirs: int
) -> tuple[PlacedGeometry, GeometryResult]:
    """Placed and traced geometry of the example."""
    graph, on, tr, _ = _inputs()
    env = on if env_name == "on_facility" else tr
    placed = place(graph, env, pose)
    return placed, geometry_of(placed.kernel(), GeometrySettings(rays, 20261125, dirs))


@functools.cache
def _built(env_name: str, pose: str, rays: int, dirs: int) -> BuildResult:
    """Resolved example."""
    graph, on, tr, study = _inputs()
    env = on if env_name == "on_facility" else tr
    placed, geo = _traced(env_name, pose, rays, dirs)
    return _build(graph, env, study, placed, geo)


def test_reference_view_factors() -> None:
    """On-facility, operating: what four faces see, against the reference values.

    The outer-face rows are the full-accuracy trace of the Site 3 geometry. Closed forms
    check them: the lower half of the 60 deg port cap is 0.375 of the port face view and
    the starboard patch is 0.204 of the starboard face view.
    """
    data = json.loads(resolved_json(_built("on_facility", "operating", 40000, 1000).resolved))
    surfaces = {s["id"]: s for s in data["surfaces"]}
    worst = 0.0
    for sid, expected in REFERENCE.items():
        seen = {**surfaces[sid]["sees"], **surfaces[sid]["sky"]}
        for target, value in expected.items():
            worst = max(worst, abs(seen.get(target, 0.0) - value))
            assert seen.get(target, 0.0) == pytest.approx(value, abs=TOL), (sid, target)
    assert worst < TOL


def test_no_back_hits_in_either_pose() -> None:
    """No surface of the example strikes the back of another, operating or stowed."""
    for pose in ("operating", "stowed"):
        _, geo = _traced("on_facility", pose, 10000 if pose == "stowed" else 40000, 1000)
        assert float(np.max(geo.trace.back_hit)) == 0.0


def test_bookkeeping_and_no_findings() -> None:
    """Rule E3 holds to 1e-9 at the reference points; no G8 or E3 finding."""
    result = _built("on_facility", "operating", 40000, 1000)
    assert result.findings == ()
    assert result.resolved.checks.bookkeeping_error < 1e-9
    assert result.resolved.checks.row_sum_error < 1e-12


def test_reference_loads_shading_and_lives() -> None:
    """Incident never exceeds clear; eol absorbs at least bol; port face shaded at beta 75."""
    loads = _built("on_facility", "operating", 40000, 1000).resolved.reference_loads
    for row in loads:
        for got, clear in zip(
            (row.incident.solar, row.incident.albedo, row.incident.earth_ir),
            (row.incident_clear.solar, row.incident_clear.albedo, row.incident_clear.earth_ir),
            strict=True,
        ):
            assert got <= clear * (1.0 + 1e-9) + 1e-12
    port75 = next(r for r in loads if r.surface == "port_outer" and r.beta_deg == 75)
    assert port75.incident_clear.solar > 1.0
    assert port75.incident.solar == 0.0
    assert port75.absorbed["eol"] > port75.absorbed["bol"]
    assert len(loads) == 2 * 40


def test_flux_params_solar_value() -> None:
    """Explicit solar is kept; otherwise the window maximum (high) or minimum (low)."""
    _, _, _, study = _inputs()
    high = flux_params(study, "high_olr")
    assert high.solar_w_per_m2 == pytest.approx(1407.6502701568897, rel=1e-12)
    assert (high.name, high.albedo, high.olr_w_per_m2) == ("high_olr", 0.22, 274.0)
    low = flux_params(study, "low_albedo")
    assert low.solar_w_per_m2 == pytest.approx(1316.6315951590095, rel=1e-12)
    for fixed in (1414.0, 0.0):
        sets = dict(study.flux_sets)
        sets["low_albedo"] = dataclasses.replace(sets["low_albedo"], solar_w_per_m2=fixed)
        explicit = dataclasses.replace(study, flux_sets=sets)
        assert flux_params(explicit, "low_albedo").solar_w_per_m2 == fixed


def test_g8_rule() -> None:
    """An incident band above its clear value is G8; equal values are not."""
    inc = np.array([1.0, 2.0, 3.0])
    assert g8_findings("x", inc, inc.copy(), "here") == []
    found = g8_findings("x", np.array([1.0, 2.1, 3.0]), inc, "here")
    assert [f.rule for f in found] == ["G8"] and found[0].severity is Severity.ERROR
    assert "albedo" in found[0].message


def test_totals_and_earth_view() -> None:
    """Payload area; the clear Earth view of a side face is 0.294; finishes are ids."""
    r = _built("on_facility", "operating", 40000, 1000).resolved
    assert r.totals["area_m2"] == pytest.approx(0.0258475 + 0.230202, rel=1e-5)
    assert "area_swept_m2" not in r.totals and "area_fixed_m2" not in r.totals
    port = next(s for s in r.surfaces if s.id == "port_outer")
    assert port.earth_view_clear == pytest.approx(0.2939, abs=5e-4)
    assert port.finish == "silver_teflon_10mil" and port.origin == "payload"


def test_resolved_file_without_coating_keys() -> None:
    """Numbers for radiation, absorbed per life, temp_c per side, numerics from the config."""
    data = json.loads(resolved_json(_built("on_facility", "operating", 40000, 1000).resolved))
    assert data["schema"] == "tcs-resolved/2"
    geo = _configs().geometry
    assert data["numerics"]["rays_per_surface"] == geo.rays_per_surface
    assert data["numerics"]["ray_seed"] == geo.ray_seed
    assert data["numerics"]["visibility_directions"] == geo.visibility_directions
    assert data["numerics"]["visibility_points_per_surface"] == geo.visibility_points_per_surface
    for link in data["radiation"]:
        assert isinstance(link["ea_m2"], float) and isinstance(link["g300_w_per_k"], float)
    for row in data["reference_loads_w"]:
        assert set(row["absorbed"]) == {"bol", "eol"}
        assert isinstance(row["absorbed"]["bol"], float)
    facility = next(n for n in data["nodes"] if n["id"] == "facility")
    assert facility["temp_c"] == {"high": 45.0, "low": -35.0}
    assert all(s["finish"] != "swept" for s in data["surfaces"])


def test_poses_used() -> None:
    """The poses the environment declares, else every pose of the graph."""
    graph, on, tr, _ = _inputs()
    assert on.poses is None
    assert poses_used(graph, on) == ("operating", "stowed")
    assert poses_used(graph, tr) == ("stowed",)
    assert poses_used(graph, dataclasses.replace(tr, poses=None)) == ("operating", "stowed")


def test_free_environment_frame() -> None:
    """A free environment resolves at orientation 0, once when the reference names 0."""
    _, _, tr, _ = _inputs()
    points = reference_points(tr)
    assert len(points) == 1 and points[0].orientation == 0
    r = _built("transfer", "stowed", 4000, 300).resolved
    assert r.frame == {"orientation": 0}
    assert {row.orientation for row in r.reference_loads} == {0}


def test_same_inputs_same_bytes() -> None:
    """Two builds of the same traced geometry give identical text."""
    graph, _, tr, study = _inputs()
    placed, geo = _traced("transfer", "stowed", 4000, 300)
    a = resolved_json(_build(graph, tr, study, placed, geo).resolved)
    b = resolved_json(_build(graph, tr, study, placed, geo).resolved)
    assert a == b


@pytest.mark.parametrize("orientation", [0, 5])
def test_one_view_and_exchange_per_reference_frame(
    orientation: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """prepare_view and exchange_for run once per distinct reference frame."""
    graph, _, tr, study = _inputs()
    assert tr.reference_loads is not None
    ref = dataclasses.replace(tr.reference_loads, orientation=orientation)
    env = dataclasses.replace(tr, reference_loads=ref)
    placed, geo = _traced("transfer", "stowed", 4000, 300)
    calls: list[str] = []
    view, exchange = envload.prepare_view, build.exchange_for

    def counted_view(*args: object) -> object:
        """Count and build."""
        calls.append("view")
        return view(*args)  # type: ignore[arg-type]

    def counted_exchange(*args: object) -> object:
        """Count and build."""
        calls.append("exchange")
        return exchange(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(envload, "prepare_view", counted_view)
    monkeypatch.setattr(build, "exchange_for", counted_exchange)
    rows = _build(graph, env, study, placed, geo).resolved.reference_loads
    frames = len(reference_points(env))
    assert frames == (2 if orientation else 1)
    assert sorted(calls) == ["exchange"] * frames + ["view"] * frames
    assert {row.orientation for row in rows} == ({0, orientation} if orientation else {0})
