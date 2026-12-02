"""Tests of ``diff`` step 2: resolved graphs."""

import copy
import dataclasses
import time
from pathlib import Path

from tcs.cases.envload import ViewStore
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.place import place
from tcs.inputs.load import load_inputs
from tcs.inputs.load_json import Json, parse_json
from tcs.resolve.build import build_resolved
from tcs.resolve.diff import NOT_LISTED, ChangeKind, Group
from tcs.resolve.diff_resolved import compare_resolved, numerics_note
from tcs.resolve.resolved import resolved_json
from tcs.settings import Configs
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]


def _resolved() -> dict[str, Json]:
    """A small resolved graph (schema tcs-resolved/2) as parsed JSON."""
    return {
        "numerics": {
            "rays_per_surface": 1000,
            "ray_seed": 1,
            "visibility_directions": 100,
            "visibility_points_per_surface": 36,
            "geometry_key": "k1",
        },
        "totals": {
            "mass_kg": 1.0,
            "c_j_per_k": 900.0,
            "area_m2": 0.01,
            "power_w": {"imaging": 5.0},
        },
        "nodes": [
            {"id": "box", "kind": "diffusion", "mass_kg": 1.0, "c_j_per_k": 900.0, "area_m2": 0.01},
            {"id": "lid", "kind": "diffusion", "mass_kg": 0.0, "c_j_per_k": 0.0, "area_m2": 0.0},
            {
                "id": "deck",
                "kind": "boundary",
                "area_m2": 0.0,
                "temp_c": {"high": 60.0, "low": -40.0},
            },
        ],
        "conductors": [{"id": "c1", "a": "box", "b": "lid", "g_w_per_k": 1.0}],
        "surfaces": [
            {
                "id": "top",
                "node": "box",
                "area_m2": 0.01,
                "holes_m2": 0.0,
                "finish": "silver_teflon_10mil",
                "sees": {"space": 0.9, "lid_in": 0.0015},
                "earth_view": 0.5,
            }
        ],
        "sky": [{"id": "deck", "node": "station", "share_of_sphere": 0.2}],
        "radiation": [
            {"id": "rad:box:space", "a": "box", "b": "space", "ea_m2": 0.008, "g300_w_per_k": 0.05}
        ],
        "reference_loads_w": [
            {
                "flux": "high_combined",
                "attitude": "XVV_POS",
                "beta_deg": 0.0,
                "surface": "top",
                "incident": {"solar": 10.0, "albedo": 1.0, "earth_ir": 2.0},
                "absorbed": {"bol": 2.0, "eol": 2.4},
            }
        ],
    }


def _items(groups: tuple[Group, ...]) -> dict[str, dict[str, list[str]]]:
    """Group title -> item -> changed field names, for non-empty groups."""
    return {
        g.title: {i.item: [f.name for f in i.fields] for i in g.items} for g in groups if g.items
    }


def _set(rec: dict[str, Json], path: list[str | int], value: Json) -> None:
    """Set a nested value."""
    target: Json = rec
    for step in path[:-1]:
        if isinstance(target, dict) and isinstance(step, str):
            target = target[step]
        elif isinstance(target, list) and isinstance(step, int):
            target = target[step]
    last = path[-1]
    if isinstance(target, dict) and isinstance(last, str):
        target[last] = value
    elif isinstance(target, list) and isinstance(last, int):
        target[last] = value


def test_same_graph_gives_no_change() -> None:
    """Identical resolved graphs: every group empty, in the stated order."""
    groups = compare_resolved(_resolved(), _resolved())
    assert [g.title for g in groups] == [
        "totals",
        "nodes",
        "conductors",
        "surfaces",
        "sky",
        "radiation",
        "reference loads",
    ]
    assert _items(groups) == {}


def test_two_percent_rule_on_nodes() -> None:
    """Heat capacity +3 % is reported, mass +1 % is not; text fields always."""
    b = _resolved()
    _set(b, ["nodes", 0, "c_j_per_k"], 927.0)
    _set(b, ["nodes", 0, "mass_kg"], 1.01)
    _set(b, ["conductors", 0, "b"], "box")
    assert _items(compare_resolved(_resolved(), b)) == {
        "nodes": {"box": ["c_j_per_k"]},
        "conductors": {"c1": ["b"]},
    }


def test_floor_near_zero() -> None:
    """From 0, a value is reported only above its floor."""
    b = _resolved()
    _set(b, ["nodes", 1, "c_j_per_k"], 0.005)
    assert _items(compare_resolved(_resolved(), b)) == {}
    _set(b, ["nodes", 1, "c_j_per_k"], 0.02)
    assert _items(compare_resolved(_resolved(), b)) == {"nodes": {"lid": ["c_j_per_k"]}}


def test_sees_target_not_listed_counts_as_zero() -> None:
    """A sees target dropped below the listing threshold is not reported; a new big one is."""
    b = _resolved()
    _set(b, ["surfaces", 0, "sees"], {"space": 0.9, "rim": 0.01})
    groups = compare_resolved(_resolved(), b)
    assert _items(groups) == {"surfaces": {"top": ["sees.rim"]}}
    field = groups[3].items[0].fields[0]
    assert field.a == NOT_LISTED and field.b == "0.01"


def test_radiation_link_one_sided_is_a_change() -> None:
    """A link missing on one side counts as 0 and shows as CHANGED."""
    b = _resolved()
    b["radiation"] = [
        {"id": "rad:box:space", "a": "box", "b": "space", "ea_m2": 0.008, "g300_w_per_k": 0.05},
        {"id": "rad:box:lid", "a": "box", "b": "lid", "ea_m2": 0.002, "g300_w_per_k": 0.01},
    ]
    groups = compare_resolved(_resolved(), b)
    item = groups[5].items[0]
    assert item.kind is ChangeKind.CHANGED and item.item == "rad:box:lid"
    assert [f.name for f in item.fields] == ["ea_m2", "g300_w_per_k"]
    assert item.fields[1].a == NOT_LISTED and item.fields[1].b == "0.01 W/K"


def test_radiation_numbers_compared() -> None:
    """ea_m2 and g300_w_per_k are single numbers; a 1 % move is silent, 10 % is reported."""
    b = _resolved()
    _set(b, ["radiation", 0, "ea_m2"], 0.00808)
    _set(b, ["radiation", 0, "g300_w_per_k"], 0.055)
    groups = compare_resolved(_resolved(), b)
    assert _items(groups) == {"radiation": {"rad:box:space": ["g300_w_per_k"]}}
    field = groups[5].items[0].fields[0]
    assert (field.a, field.b) == ("0.05 W/K", "0.055 W/K")


def test_absorbed_per_life_and_total_area() -> None:
    """absorbed.bol and absorbed.eol are compared apart; totals compare area_m2."""
    b = _resolved()
    _set(b, ["reference_loads_w", 0, "absorbed", "eol"], 2.9)
    _set(b, ["totals", "area_m2"], 0.012)
    assert _items(compare_resolved(_resolved(), b)) == {
        "totals": {"totals": ["area_m2"]},
        "reference loads": {"high_combined/XVV_POS/beta_deg=0.0/top": ["absorbed.eol"]},
    }


def test_boundary_temperature_on_floor_only() -> None:
    """A boundary temp_c.high move is reported above 0.01 K, with no percentage."""
    b = _resolved()
    _set(b, ["nodes", 2, "temp_c", "high"], 60.005)
    assert _items(compare_resolved(_resolved(), b)) == {}
    _set(b, ["nodes", 2, "temp_c", "high"], 60.5)
    groups = compare_resolved(_resolved(), b)
    assert _items(groups) == {"nodes": {"deck": ["temp_c.high"]}}
    field = groups[1].items[0].fields[0]
    assert (field.a, field.b, field.delta) == ("60 C", "60.5 C", "+0.5 C")
    c = _resolved()
    _set(c, ["nodes", 2, "temp_c", "low"], -40.2)
    assert _items(compare_resolved(_resolved(), c)) == {"nodes": {"deck": ["temp_c.low"]}}


def test_added_node_and_reference_load_names() -> None:
    """An added node is ADDED; reference loads are named by flux, attitude, beta, surface."""
    b = _resolved()
    nodes = b["nodes"]
    assert isinstance(nodes, list)
    nodes.append({"id": "new", "kind": "diffusion", "mass_kg": 0.1})
    _set(b, ["reference_loads_w", 0, "absorbed", "bol"], 2.5)
    groups = compare_resolved(_resolved(), b)
    assert groups[1].items[0].kind is ChangeKind.ADDED
    assert _items(groups)["reference loads"] == {
        "high_combined/XVV_POS/beta_deg=0.0/top": ["absorbed.bol"]
    }


def test_numerics_note() -> None:
    """Different ray counts give a note; the same give none."""
    b = copy.deepcopy(_resolved())
    assert numerics_note(_resolved(), b) is None
    _set(b, ["numerics", "geometry_key"], "k2")
    assert numerics_note(_resolved(), b) is None
    _set(b, ["numerics", "rays_per_surface"], 2000)
    note = numerics_note(_resolved(), b)
    assert note is not None and "rays_per_surface 1000" in note and "ray_seed 1" in note
    c = _resolved()
    _set(c, ["numerics", "visibility_points_per_surface"], 144)
    assert numerics_note(_resolved(), c) is not None


def _resolve(graph_path: Path, configs: Configs) -> Json:
    """Resolve on_facility / operating with few rays; return the parsed resolved graph."""
    inputs = load_inputs(
        graph_path, [ROOT / "environments" / "on_facility.json"], ROOT / "study.json"
    )
    graph, study = inputs.graph, inputs.study
    assert graph is not None and study is not None
    geometry = dataclasses.replace(
        configs.geometry, rays_per_surface=4000, visibility_directions=200
    )
    env = inputs.environments[0]
    placed = place(graph, env, "operating")
    settings = GeometrySettings(4000, geometry.ray_seed, 200)
    geo = geometry_of(placed.kernel(), settings)
    hashes = ("a" * 64, "b" * 64)
    result = build_resolved(
        graph, env, study, placed, geo, hashes, geometry, configs.loads, ViewStore()
    )
    value, error = parse_json(resolved_json(result.resolved))
    assert error is None
    return value


def test_baseline_edited_copy_resolved(edited_graph: Path, configs: Configs) -> None:
    """End to end with few rays: the edited mass, part and surface show, no other node or
    conductor."""
    start = time.perf_counter()
    groups = compare_resolved(
        _resolve(ROOT / "graphs" / "baseline.json", configs), _resolve(edited_graph, configs)
    )
    found = _items(groups)
    assert found["nodes"] == {"vis_camera": ["mass_kg", "c_j_per_k", "area_m2"]}
    assert found["conductors"] == {"eps_plate": ["g_w_per_k"]}
    assert "area_m2" in found["surfaces"]["vis_cam_xp"]
    assert "totals" not in found and "sky" not in found
    assert all(i.kind is ChangeKind.CHANGED for g in groups for i in g.items)
    assert time.perf_counter() - start < 30.0
