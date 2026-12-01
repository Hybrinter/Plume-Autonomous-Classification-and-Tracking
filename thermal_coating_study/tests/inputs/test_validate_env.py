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


def test_s3_duplicate_case(example: dict[str, Any], new_findings: Mutate) -> None:
    """Two cases with one id are S3."""
    cases = example["envs"]["transfer"]["cases"]
    cases.append(dict(cases[0]))
    assert rules(new_findings(example)) == {"S3"}


def test_s4_at_case(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """An 'at' naming no case is S4."""
    get_item(example["envs"]["transfer"]["cases"], "cooldown")["at"]["case"] = "steady_colder"
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert found[0].obj == "transfer.json:cases[cooldown].at[0].case"


def test_s4_mount_to(example: dict[str, Any], new_findings: Mutate) -> None:
    """A mount to no node is S4."""
    example["envs"]["on_facility"]["mount"]["to"] = "carrier"
    assert rules(new_findings(example)) == {"S4"}


def test_s4_missing_attitude(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A station case with no attitude to state or inherit is S4."""
    del get_item(example["envs"]["on_facility"]["cases"], "cold")["attitude"]
    assert rules(new_findings(example)) == {"S4"}


def test_s5_beta(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A beta angle beyond 90 deg is S5."""
    get_item(example["envs"]["transfer"]["cases"], "steady_hot")["beta_deg"] = [-75, 95]
    assert rules(new_findings(example)) == {"S5"}


def test_t1_orphan(example: dict[str, Any], new_findings: Mutate) -> None:
    """A node with no conductor, surface or region is T1."""
    loose = {"id": "loose", "kind": "boundary",
             "temp_c": {"hot": 0.0, "cold": 0.0, "tag": "ASSUMED"}}  # fmt: skip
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


def test_o2_near_surface_finish(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """A near surface without a finish is O2."""
    del get_node(example["envs"]["transfer"], "tray")["surfaces"][1]["finish"]
    assert rules(new_findings(example)) == {"O2"}


def test_cap_share_matches_closed_form() -> None:
    """A 60 deg cap holds (1 - cos 60) / 2 of the sphere."""
    dirs = directions(20000)
    cap = SkyCap(Direction("+y", (0.0, 1.0, 0.0)), 60.0)
    share = float(np.count_nonzero(inside(cap, dirs))) / len(dirs)
    assert abs(share - 0.25) < 2e-3
