"""Tests of tcs.geometry.checks: one mutation per rule G1 to G7, K4, K5 that gives exactly
that finding. Static rules run on mutated copies of the example; the traced rules on the
example with few rays or on minimal synthetic geometries."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.checks import shape_g1, static_checks, traced_checks
from tcs.geometry.place import PlacedGeometry, PlacedSurface, SurfaceKind, place
from tcs.geometry.shapes import Surface, make_axis_rect
from tcs.inputs.env_schema import Environment
from tcs.inputs.fmt import format_json
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import environment_from_text, graph_from_text
from tcs.inputs.shape_schema import Direction, Disc
from tcs.types import Finding, Severity
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
RAW_GRAPH: dict[str, Any] = json.loads((ROOT / "graphs" / "baseline.json").read_text("utf-8"))
RAW_ENV: dict[str, Any] = json.loads(
    (ROOT / "environments" / "on_facility.json").read_text("utf-8")
)
POSES = ("operating", "stowed")


def _load(graph_raw: dict[str, Any], env_raw: dict[str, Any]) -> tuple[Graph, Environment]:
    """Load raw example JSON."""
    graph = graph_from_text(format_json(graph_raw), "baseline.json").value
    env = environment_from_text(format_json(env_raw), "on_facility.json").value
    assert graph is not None and env is not None
    return graph, env


def _surface(raw: dict[str, Any], node: str, sid: str) -> dict[str, Any]:
    """A surface record of a raw file."""
    n = next(x for x in raw["nodes"] if x["id"] == node)
    out: dict[str, Any] = next(s for s in n["surfaces"] if s["id"] == sid)
    return out


def _static(graph_raw: dict[str, Any], env_raw: dict[str, Any]) -> list[Finding]:
    """Static geometry findings of a raw example."""
    graph, env = _load(graph_raw, env_raw)
    return static_checks(graph, env, POSES)


def _rules(findings: list[Finding]) -> set[str]:
    """Rule ids of findings."""
    return {f.rule for f in findings}


def test_example_is_clean() -> None:
    """The installed example gives no static geometry finding."""
    assert _static(RAW_GRAPH, RAW_ENV) == []


def test_g1_unordered_span() -> None:
    """A span written high to low is G1."""
    g = copy.deepcopy(RAW_GRAPH)
    _surface(g, "kick_port_rest", "port_outer")["x_m"] = [0.1, -0.1]
    found = _static(g, RAW_ENV)
    assert _rules(found) == {"G1"} and len(found) == 1
    assert found[0].severity is Severity.ERROR and "port_outer" in found[0].obj


def test_g1_vector_not_unit() -> None:
    """A disc normal written as a non-unit vector is G1."""
    disc = Disc((0.0, 0.0, 0.0), Direction(None, (0.0, 0.0, 2.0)), 0.1)
    problem = shape_g1(disc)
    assert problem is not None and "unit" in problem


def test_g2_hole_out_of_plane() -> None:
    """Moving the Jetson face off the plate plane breaks the hole: G2."""
    g = copy.deepcopy(RAW_GRAPH)
    _surface(g, "jetson", "jetson_outer")["y_m"] = -0.08
    found = _static(g, RAW_ENV)
    assert _rules(found) == {"G2"}
    assert "port_outer" in found[0].obj and "operating, stowed" in found[0].message


def test_g2_only_in_the_pose_that_breaks_it() -> None:
    """A pose that moves the Jetson group alone gives G2 for that pose only."""
    g = copy.deepcopy(RAW_GRAPH)
    g["poses"]["tilt"] = {"group": "electronics", "axis": "x", "angle_deg": 10.0}
    graph, env = _load(g, RAW_ENV)
    found = static_checks(graph, env, ("operating", "tilt"))
    assert _rules(found) == {"G2"}
    assert all("(pose tilt)" in f.message for f in found)


def test_g2_holes_overlap() -> None:
    """Two holes of one surface that overlap are G2 (the second faces the other way, no G3)."""
    g = copy.deepcopy(RAW_GRAPH)
    jet = next(x for x in g["nodes"] if x["id"] == "jetson")
    jet["surfaces"].append(
        {"id": "jetson_back", "normal": "+y", "x_m": [0.0, 0.08], "y_m": -0.075,
         "z_m": [0.05, 0.1], "finish": "pcb_conformal", "tag": "ASSUMED"}
    )  # fmt: skip
    _surface(g, "kick_port_rest", "port_outer")["masked_by"] = ["jetson_outer", "jetson_back"]
    found = _static(g, RAW_ENV)
    assert _rules(found) == {"G2"}
    assert "overlap" in found[0].message


def test_g3_coplanar_overlap() -> None:
    """A second face in the plane of port_outer, facing the same way, not a hole: G3."""
    g = copy.deepcopy(RAW_GRAPH)
    node = next(x for x in g["nodes"] if x["id"] == "kick_port_rest")
    node["surfaces"].append(
        {"id": "port_patch", "normal": "-y", "x_m": [-0.09, -0.06], "y_m": -0.075,
         "z_m": [0.01, 0.02], "finish": "silver_teflon_10mil", "tag": "ASSUMED"}
    )  # fmt: skip
    found = _static(g, RAW_ENV)
    assert _rules(found) == {"G3"} and len(found) == 1
    assert "port_patch" in found[0].message or "port_patch" in found[0].obj


def test_g3_not_raised_for_a_shared_edge() -> None:
    """Two coplanar faces that only share an edge do not overlap."""
    g = copy.deepcopy(RAW_GRAPH)
    node = next(x for x in g["nodes"] if x["id"] == "kick_port_rest")
    node["surfaces"].append(
        {"id": "port_tab", "normal": "-y", "x_m": [0.1, 0.12], "y_m": -0.075,
         "z_m": [0.0, 0.15], "finish": "silver_teflon_10mil", "tag": "ASSUMED"}
    )  # fmt: skip
    assert _static(g, RAW_ENV) == []


def test_g4_far_coordinate_and_tiny_area() -> None:
    """A coordinate beyond 5 m and a sub-square-millimetre face are each G4 WARN."""
    g = copy.deepcopy(RAW_GRAPH)
    _surface(g, "cover", "cover_outer")["x_m"] = 6.0
    _surface(g, "cover", "cover_inner")["y_m"] = [-0.0005, 0.0005]
    _surface(g, "cover", "cover_inner")["z_m"] = [0.05, 0.0505]
    found = _static(g, RAW_ENV)
    assert _rules(found) == {"G4"} and len(found) == 2
    assert all(f.severity is Severity.WARN for f in found)


def test_k4_far_near_surface() -> None:
    """A near surface 6 m from the payload is K4."""
    e = copy.deepcopy(RAW_ENV)
    _surface(e, "neighbours", "facility_underside")["z_m"] = -6.0
    found = _static(RAW_GRAPH, e)
    assert _rules(found) == {"K4"} and found[0].severity is Severity.WARN


def _traced(placed: PlacedGeometry, rays: int, dirs: int, tol: float = 1.0) -> list[Finding]:
    """Trace a placed geometry and run the traced rules."""
    geo = geometry_of(placed.kernel(), GeometrySettings(rays, 5, dirs))
    _, env = _load(RAW_GRAPH, RAW_ENV)
    return traced_checks(env, [(placed, geo)], 0.001, tol, tol)


def test_g5_missing_inner_face() -> None:
    """Without port_inner, rays from the cavity hit the back of port_outer: G5."""
    g = copy.deepcopy(RAW_GRAPH)
    node = next(x for x in g["nodes"] if x["id"] == "kick_port_rest")
    node["surfaces"] = [s for s in node["surfaces"] if s["id"] != "port_inner"]
    graph, env = _load(g, RAW_ENV)
    found = _traced(place(graph, env, "operating"), 3000, 100)
    assert _rules(found) == {"G5"}
    assert any("port_outer" in f.message and "remove a contact face" in f.message for f in found)


def _ps(surface: Surface, kind: SurfaceKind) -> PlacedSurface:
    """A placed surface on a node named after it."""
    return PlacedSurface(surface, surface.id, kind, "grey", f"t.json:{surface.id}")


def test_g6_near_row_above_one() -> None:
    """Two overlapping payload plates under one near plate make its row exceed 1: G6 ERROR."""
    p1 = Surface("p1", make_axis_rect("+z", (0.0, 1.0), (0.0, 1.0), 0.0))
    p2 = Surface("p2", make_axis_rect("+z", (0.0, 1.0), (0.0, 1.0), 0.0))
    n = Surface("n", make_axis_rect("-z", (0.25, 0.75), (0.25, 0.75), 0.01), receive_only=True)
    placed = PlacedGeometry(
        "p", (_ps(p1, SurfaceKind.PAYLOAD), _ps(p2, SurfaceKind.PAYLOAD), _ps(n, SurfaceKind.NEAR))
    )
    found = _traced(placed, 4000, 200, tol=0.01)
    assert _rules(found) == {"G6"}
    assert any(f.severity is Severity.ERROR and f.obj.endswith(":n") for f in found)


def test_g7_coarse_map() -> None:
    """A map of 8 directions disagrees with the trace on a blocked face: G7."""
    a = Surface("a", make_axis_rect("+z", (0.0, 1.0), (0.0, 1.0), 0.0))
    b = Surface("b", make_axis_rect("+x", 0.0, (0.0, 1.0), (0.0, 1.0)))
    placed = PlacedGeometry("p", (_ps(a, SurfaceKind.PAYLOAD), _ps(b, SurfaceKind.PAYLOAD)))
    geo = geometry_of(placed.kernel(), GeometrySettings(20000, 5, 8))
    _, env = _load(RAW_GRAPH, RAW_ENV)
    found = traced_checks(env, [(placed, geo)], 0.001, 1.0, 0.01)
    assert _rules(found) == {"G7"}


def test_k5_unseen_near_surface() -> None:
    """A near plate behind the payload plate, facing away, is K5."""
    a = Surface("a", make_axis_rect("+z", (0.0, 1.0), (0.0, 1.0), 0.0))
    n = Surface("n", make_axis_rect("-z", (0.0, 1.0), (0.0, 1.0), -1.0), receive_only=True)
    placed = PlacedGeometry("p", (_ps(a, SurfaceKind.PAYLOAD), _ps(n, SurfaceKind.NEAR)))
    found = _traced(placed, 4000, 200, tol=0.01)
    assert _rules(found) == {"K5"} and found[0].severity is Severity.INFO


def test_example_traced_rules_clean_with_few_rays() -> None:
    """The example traced with few rays gives no traced finding at a 0.03 tolerance."""
    graph, env = _load(RAW_GRAPH, RAW_ENV)
    placed = place(graph, env, "operating")
    geo = geometry_of(placed.kernel(), GeometrySettings(5000, 3, 500))
    found = traced_checks(env, [(placed, geo)], 0.001, 0.03, 0.03)
    assert found == []
    assert float(np.max(geo.trace.back_hit)) == 0.0
