"""Graph reader: the four surface forms, finishes, poses and conductor parts."""

from typing import Any

import pytest
from tcs.inputs.load_graph import read_finishes, read_graph, read_surface
from tcs.inputs.load_reader import Fields, Sink
from tcs.inputs.shape_schema import AlignedRect, Cylinder, CylinderSide, Disc, ShapeKind, TiltedRect
from tcs.types import SwitchSense


def test_surface_forms() -> None:
    """Each written form maps onto its shape class."""
    sink = Sink("g.json")
    rect = read_surface(sink, {"id": "a", "normal": "-y", "x_m": [0, 1], "y_m": 0.5,
                               "z_m": [0, 2], "finish": "f", "tag": "GIVEN"}, "s")  # fmt: skip
    tilted = read_surface(sink, {"id": "b", "shape": "rect", "corner_m": [0, 0, 0],
                                 "edge_u_m": [1, 0, 0], "edge_v_m": [0, 1, 0],
                                 "finish": "f"}, "s")  # fmt: skip
    disc = read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0],
                               "normal": [0, 0, 1], "radius_m": 0.1,
                               "finish": "f"}, "s")  # fmt: skip
    cyl = read_surface(sink, {"id": "d", "shape": "cylinder", "center_m": [0, 0, 0],
                              "axis": "+x", "radius_m": 0.1, "length_m": 0.2,
                              "side": "in", "finish": "f"}, "s")  # fmt: skip
    assert sink.findings == []
    assert isinstance(rect.shape, AlignedRect) and rect.shape.y_m == 0.5
    assert rect.shape.x_m == (0.0, 1.0) and rect.shape.normal.axis == "-y"
    assert isinstance(tilted.shape, TiltedRect) and tilted.shape.kind is ShapeKind.TILTED_RECT
    assert isinstance(disc.shape, Disc) and disc.shape.normal.axis is None
    assert isinstance(cyl.shape, Cylinder) and cyl.shape.side is CylinderSide.IN
    assert rect.finish == "f"


def test_shape_keys_follow_form() -> None:
    """A disc does not take rectangle keys."""
    sink = Sink("g.json")
    read_surface(sink, {"id": "c", "shape": "disc", "center_m": [0, 0, 0], "normal": "+z",
                        "radius_m": 0.1, "x_m": [0, 1], "finish": "f"}, "s")  # fmt: skip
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


def test_surface_needs_finish() -> None:
    """A surface without finish is S2."""
    sink = Sink("g.json")
    read_surface(sink, {"id": "a", "normal": "-y", "x_m": [0, 1], "y_m": 0.5,
                        "z_m": [0, 2]}, "s")  # fmt: skip
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "g.json:s.finish")]
    assert sink.failed


def _finishes(raw: dict[str, Any]) -> tuple[Sink, dict[str, Any]]:
    """Read a finishes map from a raw object holding it."""
    sink = Sink("g.json")
    f = Fields(sink, {"finishes": raw}, "")
    found: dict[str, Any] = dict(read_finishes(f))
    return sink, found


def test_absorptance_number_and_map() -> None:
    """A number gives two equal lives; a map gives bol and eol; min_temp_c is kelvin."""
    sink, found = _finishes({
        "glass": {"absorptance": 0.9, "emittance": 0.84, "tag": "GIVEN"},
        "tape": {"absorptance": {"bol": 0.08, "eol": 0.1}, "emittance": 0.81,
                 "min_temp_c": -40.0, "tag": "GIVEN"},
    })  # fmt: skip
    assert sink.findings == []
    glass, tape = found["glass"], found["tape"]
    assert glass.absorptance_bol == glass.absorptance_eol == 0.9 and glass.min_temp_k is None
    assert (tape.absorptance_bol, tape.absorptance_eol) == (0.08, 0.1)
    assert tape.min_temp_k == pytest.approx(233.15)


def test_absorptance_map_with_one_life_is_s5() -> None:
    """A map without eol is S5 and does not stop the load."""
    sink, _found = _finishes({"tape": {"absorptance": {"bol": 0.08}, "emittance": 0.81}})
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S5", "g.json:finishes.tape.absorptance.eol")
    ]
    assert not sink.failed


def test_absorptance_map_with_unknown_key_is_s2() -> None:
    """A map key other than bol and eol is S2."""
    sink, _found = _finishes(
        {"tape": {"absorptance": {"bol": 0.08, "eol": 0.1, "mid": 0.09}, "emittance": 0.81}}
    )
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S2", "g.json:finishes.tape.absorptance.mid")
    ]
