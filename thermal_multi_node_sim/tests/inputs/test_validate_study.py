"""One mutation of the example per study rule; each must give exactly that rule."""

from collections.abc import Callable
from typing import Any

from tcs.types import Finding

Mutate = Callable[[Any], list[Finding]]


def rules(findings: list[Finding]) -> set[str]:
    """Rule ids of a list of findings."""
    return {f.rule for f in findings}


def test_s5_albedo(example: dict[str, Any], new_findings: Mutate) -> None:
    """An albedo above 1 is S5."""
    example["study"]["flux_sets"]["high_albedo"]["albedo"] = 1.3
    assert rules(new_findings(example)) == {"S5"}


def test_s5_zero_flux_allowed(example: dict[str, Any], new_findings: Mutate) -> None:
    """An explicit solar flux and an Earth infrared flux of exactly zero give no finding."""
    example["study"]["flux_sets"]["low_olr"]["solar_w_per_m2"] = 0.0
    example["study"]["flux_sets"]["low_olr"]["olr_w_per_m2"] = 0.0
    assert rules(new_findings(example)) == set()


def test_s5_negative_flux(example: dict[str, Any], new_findings: Mutate) -> None:
    """A negative explicit solar flux or Earth infrared flux is S5."""
    example["study"]["flux_sets"]["low_olr"]["solar_w_per_m2"] = -1.0
    example["study"]["flux_sets"]["low_olr"]["olr_w_per_m2"] = -1.0
    found = new_findings(example)
    assert rules(found) == {"S5"}
    assert sorted(f.obj for f in found) == [
        "study.json:flux_sets.low_olr.olr_w_per_m2",
        "study.json:flux_sets.low_olr.solar_w_per_m2",
    ]


def test_s5_solar_constant(example: dict[str, Any], new_findings: Mutate) -> None:
    """A solar constant of 0 or less is S5."""
    for value in (0.0, -1361.0):
        example["study"]["solar_constant_w_per_m2"] = value
        found = new_findings(example)
        assert [(f.rule, f.obj) for f in found] == [("S5", "study.json:solar_constant_w_per_m2")]


def test_s5_end_before_start(example: dict[str, Any], new_findings: Mutate) -> None:
    """A mission window that ends before it starts is S5; a one-day window is allowed."""
    window = example["study"]["mission_window"]
    window["end"] = "2027-12-31"
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S5", "study.json:mission_window.end")]
    window["end"] = window["start"]
    assert rules(new_findings(example)) == set()


def test_no_side_needs_a_set(example: dict[str, Any], new_findings: Mutate) -> None:
    """A study with flux sets of one side only gives no finding."""
    for fid in ("low_albedo", "low_combined", "low_olr"):
        del example["study"]["flux_sets"][fid]
    for env in example["envs"].values():
        env["reference_loads"]["flux"] = "high_combined"
    assert rules(new_findings(example)) == set()


def test_s6_flux_set_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A flux set without a tag is S6."""
    del example["study"]["flux_sets"]["low_olr"]["tag"]
    assert rules(new_findings(example)) == {"S6"}


def test_s6_mission_window_tag(example: dict[str, Any], new_findings: Mutate) -> None:
    """A mission window without a tag is S6."""
    del example["study"]["mission_window"]["tag"]
    found = new_findings(example)
    assert [(f.rule, f.obj) for f in found] == [("S6", "study.json:mission_window")]


def test_s3_flux_set_id(example: dict[str, Any], new_findings: Mutate) -> None:
    """A flux set id with capitals is S3."""
    flux_sets = example["study"]["flux_sets"]
    flux_sets["High"] = dict(flux_sets["high_olr"])
    assert rules(new_findings(example)) == {"S3"}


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
