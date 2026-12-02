"""One mutation of the installed case file per case rule; each must give exactly that rule."""

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
from tcs.inputs.fmt import format_json
from tcs.inputs.load import Inputs, Loaded, cases_from_text, read_inputs_sections
from tcs.inputs.load_json import Json
from tcs.inputs.validate import validate_all, validate_with_cases
from tcs.settings import Configs
from tcs.types import Finding, Severity

CaseCheck = Callable[..., list[Finding]]


def _case(raw: dict[str, Any], case_id: str) -> dict[str, Any]:
    """The raw case with this id."""
    found: dict[str, Any] = next(c for c in raw["cases"] if c["id"] == case_id)
    return found


def _found(findings: list[Finding]) -> list[tuple[str, str]]:
    """(rule, object) of each finding, sorted."""
    return sorted((f.rule, f.obj.removeprefix("baseline.json:")) for f in findings)


def test_installed_file_is_clean(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """The installed case file gives no finding."""
    assert check_cases(cases_raw) == []


def test_every_orbit_beta_is_a_hot_bound_beta(cases_raw: dict[str, Any]) -> None:
    """Each orbit beta is among the betas of the hot bound of its environment and pose."""
    bounds = {
        (c["environment"], c["pose"]): set(c["beta_search_deg"])
        for c in cases_raw["cases"]
        if c["kind"] == "bound_hot"
    }
    for case in cases_raw["cases"]:
        if case["kind"] == "orbit":
            assert case["beta_deg"] in bounds[(case["environment"], case["pose"])]


def test_validate_with_cases(
    installed: Inputs, configs: Configs, cases_raw: dict[str, Any]
) -> None:
    """The combined entry point adds the case findings after those of validate_all."""
    _case(cases_raw, "of_idle_cold")["flux"] = "cold"
    loaded = cases_from_text(format_json(cases_raw), "baseline.json")
    report = validate_with_cases(installed, read_inputs_sections(), loaded, configs)
    errors = [f for f in report.findings if f.severity is Severity.ERROR]
    assert [(f.rule, f.obj) for f in errors] == [("S4", "baseline.json:cases[of_idle_cold].flux")]
    failed = validate_with_cases(installed, None, Loaded(None, ()), configs)
    assert failed.findings == validate_all(installed, None).findings


def test_s3_bad_id(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A case id outside the id pattern is S3."""
    _case(cases_raw, "of_hot_bound")["id"] = "Hot-Bound"
    assert _found(check_cases(cases_raw)) == [("S3", "cases[Hot-Bound]")]


def test_s3_duplicate_id(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A case id used twice is S3."""
    _case(cases_raw, "of_hot_bound_off")["id"] = "of_hot_bound"
    assert _found(check_cases(cases_raw)) == [("S3", "cases[of_hot_bound]")]


def test_s4_unknown_environment(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """An environment that is not loaded is S4."""
    _case(cases_raw, "of_cold_bound_idle")["environment"] = "moon"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_cold_bound_idle].environment")]


def test_s4_pose_not_in_graph(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A pose that the graph does not have is S4."""
    _case(cases_raw, "of_idle_cold")["pose"] = "folded"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_idle_cold].pose")]


def test_s4_pose_outside_env_poses(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A graph pose that the environment does not declare is S4."""
    _case(cases_raw, "tr_off_cold")["pose"] = "operating"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[tr_off_cold].pose")]


def test_s4_transient_pose_outside_env_poses(
    cases_raw: dict[str, Any], check_cases: CaseCheck
) -> None:
    """A pose written on a set-duration transient is checked in its like environment."""
    case = _case(cases_raw, "tr_cooldown")
    del case["until_settled"]
    case["duration_h"] = 24.0
    case["pose"] = "operating"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[tr_cooldown].pose")]


def test_s4_attitude_in_free_env(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A station attitude in a free environment is S4."""
    _case(cases_raw, "ws_off_hot")["attitude"] = "XVV_POS"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[ws_off_hot].attitude")]


def test_s4_orientation_in_station_env(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """An orientation in a station environment is S4."""
    _case(cases_raw, "of_off_cold")["orientation"] = {"x": "ram", "z": "nadir"}
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_off_cold].orientation")]


def test_s4_missing_attitude(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A station environment needs an attitude."""
    del _case(cases_raw, "of_off_cold")["attitude"]
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_off_cold]")]


def test_s4_missing_orientation(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A free environment needs an orientation."""
    del _case(cases_raw, "tr_hot_bound")["orientation"]
    assert _found(check_cases(cases_raw)) == [("S4", "cases[tr_hot_bound]")]


def test_s5_orientation_not_perpendicular(
    cases_raw: dict[str, Any], check_cases: CaseCheck
) -> None:
    """Two directions along one axis are S5."""
    _case(cases_raw, "tr_hot_bound")["orientation"] = {"x": "ram", "z": "wake"}
    assert _found(check_cases(cases_raw)) == [("S5", "cases[tr_hot_bound].orientation")]


@pytest.mark.parametrize(
    ("case_id", "key", "value"),
    [
        ("of_cold_bound_idle", "mode", "sleep"),
        ("of_idle_cold", "flux", "cold"),
        ("of_idle_cold", "schedule", "standby"),
    ],
)
def test_s4_unknown_names(
    cases_raw: dict[str, Any], check_cases: CaseCheck, case_id: str, key: str, value: str
) -> None:
    """An unknown mode, flux set or schedule is S4."""
    _case(cases_raw, case_id)[key] = value
    assert _found(check_cases(cases_raw)) == [("S4", f"cases[{case_id}].{key}")]


def test_off_mode_is_allowed(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """The mode off needs no power row."""
    _case(cases_raw, "of_cold_bound_idle")["mode"] = "off"
    assert check_cases(cases_raw) == []


def test_s4_like_missing(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """like to a case that does not exist is S4."""
    _case(cases_raw, "of_power_loss")["like"] = "of_nothing"
    found = _found(check_cases(cases_raw))
    assert ("S4", "cases[of_power_loss].like") in found
    assert {rule for rule, _ in found} == {"S4"}


@pytest.mark.parametrize("target", ["of_imaging_settle", "of_hot_bound", "of_cold_bound_off"])
def test_s4_like_not_an_orbit(
    cases_raw: dict[str, Any], check_cases: CaseCheck, target: str
) -> None:
    """like to a transient or a bound is S4."""
    _case(cases_raw, "of_power_loss")["like"] = target
    found = _found(check_cases(cases_raw))
    assert ("S4", "cases[of_power_loss].like") in found
    assert {rule for rule, _ in found} == {"S4"}


def test_s4_end_of_other_environment(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """end_of a case of another environment is S4."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "tr_off_cold"}
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss].start.end_of")]


def test_s4_end_of_bound(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """end_of a bound is S4."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_cold_bound_idle"}
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss].start.end_of")]


def test_s4_end_of_missing(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """end_of a case that does not exist is S4."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_nothing"}
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss].start.end_of")]


def test_end_of_transient_is_allowed(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """end_of a transient of the same environment is allowed."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_imaging_settle"}
    assert check_cases(cases_raw) == []


def test_s4_settle_reference_other_point(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """until_settled on an orbit case with another point is S4."""
    _case(cases_raw, "of_imaging_settle")["until_settled"] = {"reference": "of_idle_cold"}
    assert _found(check_cases(cases_raw)) == [
        ("S4", "cases[of_imaging_settle].until_settled.reference")
    ]


@pytest.mark.parametrize("target", ["of_hot_bound", "of_power_loss", "of_nothing"])
def test_s4_settle_reference_not_an_orbit(
    cases_raw: dict[str, Any], check_cases: CaseCheck, target: str
) -> None:
    """until_settled on a bound, a transient or a missing case is S4."""
    _case(cases_raw, "of_imaging_settle")["until_settled"] = {"reference": target}
    assert _found(check_cases(cases_raw)) == [
        ("S4", "cases[of_imaging_settle].until_settled.reference")
    ]


def test_s4_settle_writes_point_field(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """An until_settled transient that writes a point field is S4."""
    _case(cases_raw, "of_imaging_settle")["life"] = "eol"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_imaging_settle]")]


def test_s4_like_with_environment(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A set-duration transient with like does not write the environment."""
    _case(cases_raw, "of_power_loss")["environment"] = "on_facility"
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss].environment")]


def test_s4_transient_without_like(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A transient without like writes every point field; with all of them it is clean."""
    case = _case(cases_raw, "of_power_loss")
    del case["like"]
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss]")]
    case.update(
        environment="on_facility", pose="operating", attitude="XVV_POS", beta_deg=0.0,
        flux="low_olr", life="bol",
    )  # fmt: skip
    assert check_cases(cases_raw) == []


def test_s4_reference_cycle(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """Two transients that start at each other's end form one cycle, reported once."""
    cases_raw["cases"].append(
        {
            "id": "of_power_back", "title": "Power comes back.", "kind": "transient",
            "like": "of_idle_cold", "start": {"end_of": "of_power_loss"}, "duration_h": 1.0,
        }
    )  # fmt: skip
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_power_back"}
    found = check_cases(cases_raw)
    assert _found(found) == [("S4", "cases[of_power_back]")]
    assert "of_power_back, of_power_loss" in found[0].message


def test_s4_self_reference(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A transient that starts at its own end is a cycle."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_power_loss"}
    assert _found(check_cases(cases_raw)) == [("S4", "cases[of_power_loss]")]


def test_s4_no_flux_set_of_the_side(
    cases_raw: dict[str, Any], check_cases: CaseCheck, installed: Inputs
) -> None:
    """A bound whose side has no flux set in the study is S4."""
    study = installed.study
    assert study is not None
    high_only = {k: f for k, f in study.flux_sets.items() if k.startswith("high")}
    found = check_cases(cases_raw, dataclasses.replace(study, flux_sets=high_only))
    cold = sorted(c["id"] for c in cases_raw["cases"] if c["kind"] == "bound_cold")
    low_cases = [c["id"] for c in cases_raw["cases"] if c.get("flux", "").startswith("low")]
    expected = [("S4", f"cases[{cid}]") for cid in cold]
    expected += [("S4", f"cases[{cid}].flux") for cid in low_cases]
    assert _found(found) == sorted(expected)


def test_s5_duty_with_constant_schedule(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A duty with a constant schedule is S5."""
    _case(cases_raw, "of_idle_cold")["duty"] = 0.5
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_idle_cold].duty")]


def test_s5_duty_range(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A duty above 1 is S5."""
    _case(cases_raw, "of_imaging_hot")["duty"] = 1.5
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_imaging_hot].duty")]


def test_s5_beta_range(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """beta 95 is S5; beta 90 is allowed."""
    case = _case(cases_raw, "of_idle_cold")
    case["beta_deg"] = 95.0
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_idle_cold].beta_deg")]
    case["beta_deg"] = -90.0
    assert check_cases(cases_raw) == []


def test_s5_beta_search(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A repeated, out-of-range or empty beta search is S5."""
    case = _case(cases_raw, "of_hot_bound")
    case["beta_search_deg"] = [0, 15, 15]
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_hot_bound].beta_search_deg")]
    case["beta_search_deg"] = [0, 95]
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_hot_bound].beta_search_deg")]
    case["beta_search_deg"] = []
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_hot_bound].beta_search_deg")]


@pytest.mark.parametrize(
    ("case_id", "key", "value", "where"),
    [
        ("of_power_loss", "duration_h", 0.0, "duration_h"),
        ("of_imaging_settle", "until_settled", {"reference": "of_imaging_hot", "max_orbits": 0},
         "until_settled.max_orbits"),
        ("of_imaging_settle", "until_settled", {"reference": "of_imaging_hot", "max_orbits": 1},
         "until_settled.max_orbits"),
        ("of_imaging_settle", "start", {"uniform_c": -300.0}, "start.uniform_c"),
        ("of_power_loss", "start", {"state_file": "s.json", "default_c": -274.0},
         "start.default_c"),
    ],
)  # fmt: skip
def test_s5_ranges(
    cases_raw: dict[str, Any],
    check_cases: CaseCheck,
    case_id: str,
    key: str,
    value: Json,
    where: str,
) -> None:
    """Durations, max_orbits and start temperatures out of range are S5."""
    _case(cases_raw, case_id)[key] = value
    assert _found(check_cases(cases_raw)) == [("S5", f"cases[{case_id}].{where}")]


def test_s5_duration_orbits(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """duration_orbits 0 is S5."""
    case = _case(cases_raw, "of_power_loss")
    del case["duration_h"]
    case["duration_orbits"] = 0
    assert _found(check_cases(cases_raw)) == [("S5", "cases[of_power_loss].duration_orbits")]


def test_s6_bad_tag(cases_raw: dict[str, Any], check_cases: CaseCheck) -> None:
    """A tag that is not valid is S6; a case needs no tag."""
    _case(cases_raw, "of_idle_cold")["tag"] = "GUESSED"
    assert _found(check_cases(cases_raw)) == [("S6", "cases[of_idle_cold].tag")]
    _case(cases_raw, "of_idle_cold")["tag"] = "ASSUMED"
    assert check_cases(cases_raw) == []
