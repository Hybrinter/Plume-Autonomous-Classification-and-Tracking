"""One mutation of the example per graph rule; each must give exactly that rule."""

from collections.abc import Callable
from typing import Any

from tcs.types import Finding, Severity

Mutate = Callable[[Any], list[Finding]]
Node = Callable[[dict[str, Any], str], dict[str, Any]]
Item = Callable[[list[dict[str, Any]], str], dict[str, Any]]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s3_bad_surface_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """An id that breaks the pattern is S3."""
    surface = get_node(example["graph"], "kick_stbd")["surfaces"][1]
    surface["id"] = "Stbd_Inner"
    found = new_findings(example)
    assert rules(found) == {"S3"}
    assert found[0].obj.endswith("surfaces[Stbd_Inner]")


def test_s3_reserved_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A reserved name is S3."""
    get_node(example["graph"], "kick_stbd")["surfaces"][1]["id"] = "space"
    assert rules(new_findings(example)) == {"S3"}


def test_s3_duplicate_id(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A surface named like a node is S3 (one namespace)."""
    get_node(example["graph"], "kick_stbd")["surfaces"][1]["id"] = "plate"
    assert rules(new_findings(example)) == {"S3"}


def test_s4_conductor_end(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A conductor end that is no node is S4."""
    get_item(example["graph"]["conductors"], "cover_plate")["b"] = "nowhere"
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert found[0].obj == "baseline.json:conductors[cover_plate].b"


def test_s4_material(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A mass item naming an unknown material is S4."""
    get_node(example["graph"], "eps")["mass"][0]["material"] = "unobtainium"
    assert rules(new_findings(example)) == {"S4"}


def test_s4_masked_by(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A hole that is no payload surface is S4."""
    get_node(example["graph"], "kick_stbd")["surfaces"][0]["masked_by"] = ["motor_outr"]
    assert rules(new_findings(example)) == {"S4"}


def test_s5_finish_range(example: dict[str, Any], new_findings: Mutate) -> None:
    """An emittance above 1 is S5."""
    example["graph"]["finishes"]["motor_housing"]["emittance"] = 1.2
    assert rules(new_findings(example)) == {"S5"}


def test_s5_absorptance_range(example: dict[str, Any], new_findings: Mutate) -> None:
    """An end-of-life absorptance above 1 is S5 on that life."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["eol"] = 1.1
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S5", "baseline.json:finishes.silver_teflon_10mil.absorptance.eol")
    ]


def test_s5_absorptance_map_one_life(example: dict[str, Any], new_findings: Mutate) -> None:
    """An absorptance map with only bol is S5."""
    del example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["eol"]
    found = new_findings(example)
    assert [(f.rule, f.severity, f.obj) for f in found] == [
        ("S5", Severity.ERROR, "baseline.json:finishes.silver_teflon_10mil.absorptance.eol")
    ]


def test_s2_absorptance_map_unknown_key(example: dict[str, Any], new_findings: Mutate) -> None:
    """An absorptance map with a key other than bol and eol is S2."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["absorptance"]["mid"] = 0.09
    found = new_findings(example)
    assert ("S2", "baseline.json:finishes.silver_teflon_10mil.absorptance.mid") in [
        (f.rule, f.obj) for f in found
    ]
    assert rules(found) == {"S2"}


def test_s5_min_temp(example: dict[str, Any], new_findings: Mutate) -> None:
    """A minimum temperature at or below absolute zero is S5."""
    example["graph"]["finishes"]["silver_teflon_10mil"]["min_temp_c"] = -300.0
    assert rules(new_findings(example)) == {"S5"}


def test_s2_payload_surface_without_finish(
    example: dict[str, Any], new_findings: Mutate, get_node: Node
) -> None:
    """A payload surface without a finish is an S2 ERROR."""
    del get_node(example["graph"], "kick_stbd")["surfaces"][0]["finish"]
    found = new_findings(example)
    assert ("S2", Severity.ERROR, "baseline.json:nodes[kick_stbd].surfaces[stbd_outer].finish") in [
        (f.rule, f.severity, f.obj) for f in found
    ]


def test_s4_unknown_finish(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A payload surface naming a finish the graph does not have is S4."""
    get_node(example["graph"], "kick_stbd")["surfaces"][0]["finish"] = "az93"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [
        ("S4", "baseline.json:nodes[kick_stbd].surfaces[stbd_outer].finish")
    ]


def test_s5_limits_order(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """Limits out of order are S5."""
    get_node(example["graph"], "vis_camera")["limits"]["cold_operating_c"] = 50.0
    assert rules(new_findings(example)) == {"S5"}


def test_s6_missing_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A material without a tag is S6."""
    del example["graph"]["materials"]["motor"]["tag"]
    found = new_findings(example)
    assert rules(found) == {"S6"}
    assert found[0].severity is Severity.ERROR


def test_s6_bad_tag(example: dict[str, Any], new_findings: Mutate, get_item: Item) -> None:
    """A tag outside the list is S6."""
    get_item(example["graph"]["conductors"], "pad_vis")["parts"][0]["tag"] = "MAYBE"
    assert rules(new_findings(example)) == {"S6"}


def test_s7_large_conductance(
    example: dict[str, Any], new_findings: Mutate, get_item: Item
) -> None:
    """A conductance above 100 W/K is S7."""
    get_item(example["graph"]["conductors"], "eps_plate")["parts"][0]["g_w_per_k"] = 500.0
    found = new_findings(example)
    assert rules(found) == {"S7"}
    assert found[0].severity is Severity.WARN


def test_s7_parallel_pair(example: dict[str, Any], new_findings: Mutate) -> None:
    """Two conductors between one pair of nodes are S7."""
    extra = {"id": "eps_plate_2", "a": "plate", "b": "eps",
             "parts": [{"g_w_per_k": 1.0, "tag": "ASSUMED"}]}  # fmt: skip
    example["graph"]["conductors"].append(extra)
    assert rules(new_findings(example)) == {"S7"}


def test_t2_no_mass(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A node without mass items is T2."""
    get_node(example["graph"], "swir_camera")["mass"] = []
    assert rules(new_findings(example)) == {"T2"}


def test_t4_no_surface(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A node without surfaces is T4 INFO."""
    get_node(example["graph"], "vis_lens_barrel")["surfaces"] = []
    found = new_findings(example)
    assert rules(found) == {"T4"}
    assert found[0].severity is Severity.INFO


def test_t4_radiation_only(example: dict[str, Any], new_findings: Mutate) -> None:
    """A node tied by radiation only is T4 INFO."""
    conductors = example["graph"]["conductors"]
    example["graph"]["conductors"] = [c for c in conductors if c["id"] != "swir_cmount"]
    assert rules(new_findings(example)) == {"T4"}


def test_m1_mass_total(example: dict[str, Any], new_findings: Mutate) -> None:
    """Masses that miss the stated total are M1."""
    example["graph"]["totals"]["mass_kg"] = 7.0
    assert rules(new_findings(example)) == {"M1"}


def test_m2_power_total(example: dict[str, Any], new_findings: Mutate) -> None:
    """Power rows that miss the stated total are M2."""
    example["graph"]["totals"]["power_w"]["imaging"] = 60.0
    assert rules(new_findings(example)) == {"M2"}


def test_m3_plate_size(example: dict[str, Any], new_findings: Mutate, get_node: Node) -> None:
    """A resized plate whose surfaces were not resized is M3."""
    get_node(example["graph"], "kick_stbd")["mass"][0]["size_m"] = [0.3, 0.15, 0.0125]
    example["graph"]["totals"]["mass_kg"] = 6.1 + 0.1 * 0.15 * 0.0125 * 2700.0
    assert rules(new_findings(example)) == {"M3"}


def test_o3_unused_finish(example: dict[str, Any], new_findings: Mutate) -> None:
    """A finish that no surface uses is O3 INFO."""
    black = {"absorptance": 0.95, "emittance": 0.9, "tag": "ASSUMED"}
    example["graph"]["finishes"]["black_paint"] = black
    assert rules(new_findings(example)) == {"O3"}
