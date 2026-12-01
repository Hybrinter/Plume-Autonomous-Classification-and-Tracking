"""Graph reader: the four surface forms, poses and conductor parts."""

from typing import Any

from tcs.inputs.load_graph import read_graph, read_surface
from tcs.inputs.load_reader import Sink
from tcs.inputs.shape_schema import AlignedRect, Cylinder, CylinderSide, Disc, ShapeKind, TiltedRect
from tcs.types import SwitchSense


def test_surface_forms() -> None:
    """Each written form maps onto its shape class."""
    sink = Sink("g.json")
    rect = read_surface(sink, {"id": "a", "normal": "-y", "x_m": [0, 1], "y_m": 0.5,
                               "z_m": [0, 2], "tag": "GIVEN"}, "s")  # fmt: skip
    tilted = read_surface(sink, {"id": "b", "shape": "rect", "corner_m": [0, 0, 0],
                                 "edge_u_m": [1, 0, 0], "edge_v_m": [0, 1, 0]}, "s")  # fmt: skip
    disc = read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0],
                               "normal": [0, 0, 1], "radius_m": 0.1}, "s")  # fmt: skip
    cyl = read_surface(sink, {"id": "d", "shape": "cylinder", "center_m": [0, 0, 0],
                              "axis": "+x", "radius_m": 0.1, "length_m": 0.2,
                              "side": "in"}, "s")  # fmt: skip
    assert sink.findings == []
    assert isinstance(rect.shape, AlignedRect) and rect.shape.y_m == 0.5
    assert rect.shape.x_m == (0.0, 1.0) and rect.shape.normal.axis == "-y"
    assert isinstance(tilted.shape, TiltedRect) and tilted.shape.kind is ShapeKind.TILTED_RECT
    assert isinstance(disc.shape, Disc) and disc.shape.normal.axis is None
    assert isinstance(cyl.shape, Cylinder) and cyl.shape.side is CylinderSide.IN


def test_shape_keys_follow_form() -> None:
    """A disc does not take rectangle keys."""
    sink = Sink("g.json")
    read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0], "normal": "+z",
                        "radius_m": 0.1, "x_m": [0, 1]}, "s")  # fmt: skip
    assert [f.obj for f in sink.findings] == ["g.json:s.x_m"]


def test_poses_and_parts(example: dict[str, Any]) -> None:
    """A single-rotation pose is one move; bar parts keep their fields; count defaults."""
    example["graph"]["conductors"][0]["parts"] = []
    example["graph"]["conductors"][0]["switch"] = {
        "g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
        "sense": "a", "q_max_w": None, "starts_on": False, "tag": "ASSUMED"}  # fmt: skip
    sink = Sink("baseline.json")
    graph = read_graph(sink, example["graph"])
    assert sink.findings == []
    assert graph.poses["operating"].moves == ()
    stowed = graph.poses["stowed"].moves
    assert len(stowed) == 1 and stowed[0].group == "imaging" and stowed[0].angle_deg == 90.0
    switch = graph.conductors[0].switch
    assert switch is not None and switch.sense is SwitchSense.NODE_A
    assert switch.to_thermal_switch().q_max_w == float("inf")
    bar = [c for c in graph.conductors if c.id == "backstop_port"][0].parts[1]
    assert bar.material == "al6061" and bar.section_m == (0.0125, 0.15) and bar.count == 1


def test_part_needs_one_form() -> None:
    """A part with neither g nor a bar is S2."""
    sink = Sink("g.json")
    raw = {"id": "c", "a": "x", "b": "y", "parts": [{"what": "nothing", "tag": "GIVEN"}]}
    read_graph(sink, {"schema": "tcs-graph/1", "name": "g", "description": "", "frame": "",
                      "materials": {}, "nodes": [], "conductors": [raw]})  # fmt: skip
    assert {f.rule for f in sink.findings} == {"S2"}
    assert sink.failed
