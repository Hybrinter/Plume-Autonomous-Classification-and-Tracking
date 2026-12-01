"""One mutation of the example per study rule; each must give exactly that rule."""

from collections.abc import Callable
from typing import Any

from tcs.types import Finding

Mutate = Callable[[Any], list[Finding]]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s5_missing_eol(example: dict[str, Any], new_findings: Mutate) -> None:
    """A coating without an eol absorptance is S5."""
    del example["study"]["coatings"][0]["absorptance"]["eol"]
    found = new_findings(example)
    assert rules(found) == {"S5"}
    assert found[0].obj == "study.json:coatings[az93].absorptance"


def test_s5_albedo(example: dict[str, Any], new_findings: Mutate) -> None:
    """An albedo above 1 is S5."""
    example["study"]["flux_sets"]["hot"]["albedo"] = 1.3
    assert rules(new_findings(example)) == {"S5"}


def test_s5_zero_flux_allowed(example: dict[str, Any], new_findings: Mutate) -> None:
    """A solar constant and an Earth infrared flux of exactly zero give no finding."""
    example["study"]["flux_sets"]["cold"]["solar_w_per_m2"] = 0.0
    example["study"]["flux_sets"]["cold"]["olr_w_per_m2"] = 0.0
    assert rules(new_findings(example)) == set()


def test_s5_negative_flux(example: dict[str, Any], new_findings: Mutate) -> None:
    """A negative solar constant or Earth infrared flux is S5."""
    example["study"]["flux_sets"]["cold"]["solar_w_per_m2"] = -1.0
    example["study"]["flux_sets"]["cold"]["olr_w_per_m2"] = -1.0
    found = new_findings(example)
    assert rules(found) == {"S5"}
    assert len(found) == 2


def test_s6_flux_set_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A flux set without a tag is S6."""
    del example["study"]["flux_sets"]["cold"]["tag"]
    assert rules(new_findings(example)) == {"S6"}


def test_s3_schedule_id(example: dict[str, Any], new_findings: Mutate) -> None:
    """A schedule id with capitals is S3."""
    example["study"]["schedules"]["Night"] = {"kind": "constant", "mode": "idle"}
    assert rules(new_findings(example)) == {"S3"}


def test_s4_schedule_mode(example: dict[str, Any], new_findings: Mutate) -> None:
    """A schedule naming a mode that no power row has is S4."""
    example["study"]["schedules"]["idle"]["mode"] = "standby"
    found = new_findings(example)
    assert rules(found) == {"S4"}
    assert found[0].obj == "study.json:schedules.idle"


def test_s5_visibility_points_allowed(example: dict[str, Any], new_findings: Mutate) -> None:
    """36 and 144 visibility points per surface give no finding."""
    for points in (36, 144):
        example["study"]["numerics"]["visibility_points_per_surface"] = points
        assert rules(new_findings(example)) == set()


def test_s5_visibility_points_not_36_k2(example: dict[str, Any], new_findings: Mutate) -> None:
    """100 and 0 visibility points per surface are S5 naming the allowed values."""
    for points, near in ((100, "36 and 144."), (0, ": 36.")):
        example["study"]["numerics"]["visibility_points_per_surface"] = points
        found = new_findings(example)
        assert [(f.rule, f.obj) for f in found] == [
            ("S5", "study.json:numerics.visibility_points_per_surface")
        ]
        assert "36 k^2" in found[0].message and found[0].message.endswith(near)
