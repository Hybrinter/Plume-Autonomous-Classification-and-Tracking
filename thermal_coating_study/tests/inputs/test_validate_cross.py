"""Mutations that break a rule between files; each must give exactly that rule."""

from collections.abc import Callable
from typing import Any

from tcs.types import Finding

Mutate = Callable[[Any], list[Finding]]
Node = Callable[[dict[str, Any], str], dict[str, Any]]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s3_id_clash(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A near surface named like a payload node is S3."""
    get_node(example["envs"]["transfer"], "tray")["surfaces"][1]["id"] = "plate"
    found = new_findings(example)
    assert rules(found) == {"S3"}
    assert found[0].obj == "transfer.json:nodes[tray].surfaces[plate]"


def test_s4_unknown_pose(example: dict[str, Any], new_findings: Mutate) -> None:
    """An environment pose the graph does not have is S4."""
    example["envs"]["transfer"]["poses"] = ["stowed", "folded"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", "transfer.json:poses")]
    assert "folded" in found[0].message


def test_s4_reference_flux(example: dict[str, Any], new_findings: Mutate) -> None:
    """Reference loads naming a flux set the study does not have (an old name) are S4."""
    example["envs"]["on_facility"]["reference_loads"]["flux"] = "hot"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S4", "on_facility.json:reference_loads.flux")]


def test_s4_footprint(example: dict[str, Any], new_findings: Mutate) -> None:
    """A mount_footprint hole without a graph footprint is S4."""
    del example["graph"]["mount"]["footprint"]
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert len(found) == 3


def test_t3_island(example: dict[str, Any], new_findings: Mutate) -> None:
    """Two linked nodes without surfaces and without a path to a sink are T3 (and T4 INFO)."""
    for name in ("block_a", "block_b"):
        mass = [{"material": "al6061", "mass_kg": 0.001, "tag": "ASSUMED"}]
        example["graph"]["nodes"].append({"id": name, "mass": mass})
    link = {"id": "block_link", "a": "block_a", "b": "block_b",
            "parts": [{"g_w_per_k": 1.0, "tag": "ASSUMED"}]}  # fmt: skip
    example["graph"]["conductors"].append(link)
    found = new_findings(example)
    errors = [f for f in found if f.rule != "T4"]
    assert rules(errors) == {"T3"}
    assert len(errors) == 6
