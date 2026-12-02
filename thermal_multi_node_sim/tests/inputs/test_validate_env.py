"""One mutation of the example per environment rule; each must give exactly that rule."""

from collections.abc import Callable
from typing import Any

import numpy as np
from tcs.inputs.env_schema import SkyCap
from tcs.inputs.shape_schema import Direction
from tcs.inputs.validate_env import directions, inside
from tcs.types import Finding, Severity

Mutate = Callable[[Any], list[Finding]]
Node = Callable[[dict[str, Any], str], dict[str, Any]]
Item = Callable[[list[dict[str, Any]], str], dict[str, Any]]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s4_temp_with_old_keys(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """temp_c keyed hot and cold (the old flux set names) is S4."""
    get_node(example["envs"]["worksite"], "station")["temp_c"] = {
        "hot": 50.0, "cold": -50.0, "tag": "ASSUMED",
    }  # fmt: skip
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert sorted(f.obj for f in found) == [
        "worksite.json:nodes[station].temp_c",
        "worksite.json:nodes[station].temp_c",
        "worksite.json:nodes[station].temp_c.cold",
        "worksite.json:nodes[station].temp_c.hot",
    ]


def test_s4_temp_with_one_side(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """temp_c with only the high side is S4."""
    del get_node(example["envs"]["worksite"], "station")["temp_c"]["low"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", "worksite.json:nodes[station].temp_c")]
    assert "'low'" in found[0].message


def test_s5_empty_poses(example: dict[str, Any], new_findings: Mutate) -> None:
    """An empty poses list is S5."""
    example["envs"]["transfer"]["poses"] = []
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "transfer.json:poses")]


def test_s5_repeated_pose(example: dict[str, Any], new_findings: Mutate) -> None:
    """A pose named twice in poses is S5."""
    example["envs"]["worksite"]["poses"] = ["stowed", "stowed"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "worksite.json:poses")]


def test_s4_mount_to(example: dict[str, Any], new_findings: Mutate) -> None:
    """A mount to no node is S4."""
    example["envs"]["on_facility"]["mount"]["to"] = "carrier"
    assert rules(new_findings(example)) == {"S4"}


def test_s4_reference_attitude(example: dict[str, Any], new_findings: Mutate) -> None:
    """A free environment that names a station attitude for its reference loads is S4."""
    example["envs"]["transfer"]["reference_loads"]["attitude"] = "XVV_POS"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", "transfer.json:reference_loads.attitude")]


def test_s5_reference_beta(example: dict[str, Any], new_findings: Mutate) -> None:
    """A reference beta angle beyond 90 deg is S5."""
    example["envs"]["transfer"]["reference_loads"]["beta_deg"] = [-75, 95]
    assert rules(new_findings(example)) == {"S5"}


def test_t1_orphan(example: dict[str, Any], new_findings: Mutate) -> None:
    """A node with no conductor, surface or region is T1."""
    loose = {"id": "loose", "kind": "boundary",
             "temp_c": {"high": 0.0, "low": 0.0, "tag": "ASSUMED"}}  # fmt: skip
    example["envs"]["on_facility"]["nodes"].append(loose)
    assert rules(new_findings(example)) == {"T1"}


def test_k1_patch_range(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """An elevation range written high to low is K1."""
    get_item(example["envs"]["on_facility"]["sky"], "elc_deck_upper")["el_deg"] = [90.0, 0.0]
    assert rules(new_findings(example)) == {"K1"}


def test_k2_region_node(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A region tied to a diffusion node is K2."""
    get_item(example["envs"]["worksite"]["sky"], "truss_side")["node"] = "tray"
    assert rules(new_findings(example)) == {"K2"}


def test_k3_overlap(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """Regions that overlap more are K3 INFO."""
    get_item(example["envs"]["worksite"]["sky"], "truss_side")["toward"] = "+y"
    found = new_findings(example)
    assert rules(found) == {"K3"}
    assert found[0].severity is Severity.INFO


def test_s2_near_surface_without_finish(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """A near surface without a finish is an S2 ERROR."""
    surface = get_node(example["envs"]["transfer"], "tray")["surfaces"][1]
    del surface["finish"]
    found = new_findings(example)
    obj = f"transfer.json:nodes[tray].surfaces[{surface['id']}].finish"
    assert ("S2", Severity.ERROR, obj) in [(f.rule, f.severity, f.obj) for f in found]


def test_s4_near_surface_finish(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """A near surface naming a finish the file does not have is S4."""
    get_node(example["envs"]["transfer"], "tray")["surfaces"][1]["finish"] = "chrome"
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert found[0].obj.endswith(".finish")


def test_cap_share_matches_closed_form() -> None:
    """A 60 deg cap holds (1 - cos 60) / 2 of the sphere."""
    dirs = directions(20000)
    cap = SkyCap(Direction("+y", (0.0, 1.0, 0.0)), 60.0)
    share = float(np.count_nonzero(inside(cap, dirs))) / len(dirs)
    assert abs(share - 0.25) < 2e-3
