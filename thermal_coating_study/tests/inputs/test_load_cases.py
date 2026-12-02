"""Case file loader: the installed file and one failing input per structural rule."""

import json
from pathlib import Path
from typing import Any

import pytest
from tcs.inputs.case_schema import CaseKind, LvlhDirection, Orientation, StartKind
from tcs.inputs.fmt import format_json
from tcs.inputs.load import cases_from_text, load_cases
from tcs.inputs.load_json import Json
from tcs.types import Attitude, Finding, Life, Severity, c_to_k

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "cases" / "baseline.json"


def _load(raw: dict[str, Any], file_name: str = "baseline.json") -> list[Finding]:
    """Loader findings of a raw case file written canonically."""
    return list(cases_from_text(format_json(raw), file_name).findings)


def _case(raw: dict[str, Any], case_id: str) -> dict[str, Any]:
    """The raw case with this id."""
    found: dict[str, Any] = next(c for c in raw["cases"] if c["id"] == case_id)
    return found


def _errors(findings: list[Finding]) -> list[tuple[str, str]]:
    """(rule, object) of each ERROR."""
    return [(f.rule, f.obj) for f in findings if f.severity is Severity.ERROR]


def test_installed_file_loads() -> None:
    """The installed case file loads without findings."""
    loaded = load_cases(BASELINE)
    assert loaded.findings == ()
    case_file = loaded.value
    assert case_file is not None
    assert case_file.name == "baseline" and case_file.source == BASELINE
    assert 15 <= len(case_file.cases) <= 19
    by_id = {c.id: c for c in case_file.cases}
    hot = by_id["of_hot_bound"]
    assert hot.kind is CaseKind.BOUND_HOT and hot.attitude is Attitude.XVV_POS
    assert hot.mode == "imaging" and hot.beta_deg is None
    assert hot.beta_search_deg == tuple(float(b) for b in range(-75, 76, 15))
    orbit = by_id["of_imaging_hot"]
    assert orbit.duty == 0.5 and orbit.life is Life.EOL and orbit.mode is None
    settle = by_id["of_imaging_settle"]
    assert settle.start is not None and settle.start.kind is StartKind.UNIFORM
    assert settle.start.uniform_k == c_to_k(20.0)
    assert settle.until_settled is not None and settle.until_settled.max_orbits is None
    assert settle.environment is None and settle.like == "of_imaging_hot"
    loss = by_id["of_power_loss"]
    assert loss.duration_s == 72.0 * 3600.0 and loss.duration_orbits is None
    assert loss.start is not None and loss.start.end_of == "of_idle_cold"
    free = by_id["tr_hot_bound"]
    assert free.orientation == Orientation(LvlhDirection.RAM, LvlhDirection.NADIR)
    assert free.attitude is None and free.prov.note is not None


def test_from_text_keeps_the_name(cases_raw: dict[str, Any]) -> None:
    """cases_from_text keeps the file name as the source."""
    loaded = cases_from_text(format_json(cases_raw), "baseline.json")
    assert loaded.value is not None and loaded.value.source == Path("baseline.json")


def test_missing_file() -> None:
    """A file that cannot be read is S1."""
    loaded = load_cases(ROOT / "cases" / "no_such_file.json")
    assert loaded.value is None and [f.rule for f in loaded.findings] == ["S1"]


def test_not_json() -> None:
    """Text that is not JSON is S1."""
    loaded = cases_from_text("{", "baseline.json")
    assert loaded.value is None and [f.rule for f in loaded.findings] == ["S1"]


def test_not_canonical_is_s8(cases_raw: dict[str, Any]) -> None:
    """A file not in canonical layout is an S8 WARN; it still loads."""
    loaded = cases_from_text(json.dumps(cases_raw), "baseline.json")
    assert loaded.value is not None
    assert [(f.rule, f.severity) for f in loaded.findings] == [("S8", Severity.WARN)]


def test_name_unlike_stem(cases_raw: dict[str, Any]) -> None:
    """name unlike the file stem is S9."""
    assert _errors(_load(cases_raw, "other.json")) == [("S9", "other.json:name")]


def test_wrong_schema(cases_raw: dict[str, Any]) -> None:
    """Another schema is S2."""
    cases_raw["schema"] = "tcs-env/1"
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:schema")]


def test_unknown_key(cases_raw: dict[str, Any]) -> None:
    """A key that no kind takes is S2."""
    _case(cases_raw, "of_idle_cold")["at"] = "x"
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_idle_cold].at")]


@pytest.mark.parametrize(
    ("case_id", "key", "value"),
    [
        ("of_idle_cold", "mode", "idle"),
        ("of_idle_cold", "like", "of_imaging_hot"),
        ("of_idle_cold", "history", True),
        ("of_cold_bound_idle", "beta_deg", 0.0),
        ("of_cold_bound_idle", "flux", "low_olr"),
        ("of_hot_bound", "life", "eol"),
        ("of_power_loss", "heatflow", True),
        ("of_power_loss", "mode", "off"),
    ],
)
def test_key_of_another_kind(
    cases_raw: dict[str, Any], case_id: str, key: str, value: Json
) -> None:
    """A key that the kind does not take is S2 with its own message."""
    _case(cases_raw, case_id)[key] = value
    findings = _load(cases_raw)
    assert _errors(findings) == [("S2", f"baseline.json:cases[{case_id}].{key}")]
    assert "does not take" in findings[0].message


def test_bad_kind(cases_raw: dict[str, Any]) -> None:
    """A kind outside the four is S2."""
    _case(cases_raw, "of_idle_cold")["kind"] = "cyclic_sweep"
    assert ("S2", "baseline.json:cases[of_idle_cold].kind") in _errors(_load(cases_raw))


def test_transient_without_start(cases_raw: dict[str, Any]) -> None:
    """A transient needs a start."""
    del _case(cases_raw, "of_power_loss")["start"]
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_power_loss].start")]


def test_start_with_two_forms(cases_raw: dict[str, Any]) -> None:
    """A start with two forms is S2."""
    _case(cases_raw, "of_power_loss")["start"] = {"end_of": "of_idle_cold", "uniform_c": 0.0}
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_power_loss].start")]


def test_start_without_form(cases_raw: dict[str, Any]) -> None:
    """A start with no form is S2."""
    _case(cases_raw, "of_power_loss")["start"] = {}
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_power_loss].start")]


def test_state_file_needs_default(cases_raw: dict[str, Any]) -> None:
    """A state_file start needs default_c; with it, it loads."""
    case = _case(cases_raw, "of_power_loss")
    case["start"] = {"state_file": "end.json"}
    assert _errors(_load(cases_raw)) == [
        ("S2", "baseline.json:cases[of_power_loss].start.default_c")
    ]
    case["start"] = {"state_file": "end.json", "default_c": -10.0}
    loaded = cases_from_text(format_json(cases_raw), "baseline.json")
    assert loaded.value is not None
    start = next(c for c in loaded.value.cases if c.id == "of_power_loss").start
    assert start is not None and start.kind is StartKind.STATE_FILE
    assert start.state_file == "end.json" and start.default_k == c_to_k(-10.0)


def test_default_with_uniform_start(cases_raw: dict[str, Any]) -> None:
    """default_c belongs to a state_file start only."""
    _case(cases_raw, "of_power_loss")["start"] = {"uniform_c": 0.0, "default_c": 0.0}
    assert _errors(_load(cases_raw)) == [
        ("S2", "baseline.json:cases[of_power_loss].start.default_c")
    ]


def test_two_stop_forms(cases_raw: dict[str, Any]) -> None:
    """A transient with two stop forms is S2."""
    _case(cases_raw, "of_power_loss")["duration_orbits"] = 4
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_power_loss]")]


def test_no_stop_form(cases_raw: dict[str, Any]) -> None:
    """A transient without a stop form is S2."""
    del _case(cases_raw, "of_power_loss")["duration_h"]
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_power_loss]")]


def test_hot_bound_with_both_betas(cases_raw: dict[str, Any]) -> None:
    """A hot bound with both beta_search_deg and beta_deg is S2."""
    _case(cases_raw, "of_hot_bound")["beta_deg"] = 0.0
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_hot_bound]")]


def test_hot_bound_without_beta(cases_raw: dict[str, Any]) -> None:
    """A hot bound without a beta is S2; a single beta_deg loads."""
    case = _case(cases_raw, "of_hot_bound")
    del case["beta_search_deg"]
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_hot_bound]")]
    case["beta_deg"] = 15.0
    assert _errors(_load(cases_raw)) == []


def test_beta_search_must_be_a_list(cases_raw: dict[str, Any]) -> None:
    """beta_search_deg written as one number is S2."""
    _case(cases_raw, "of_hot_bound")["beta_search_deg"] = 15.0
    assert _errors(_load(cases_raw)) == [
        ("S2", "baseline.json:cases[of_hot_bound].beta_search_deg")
    ]


@pytest.mark.parametrize("key", ["environment", "pose", "beta_deg", "flux", "schedule", "life"])
def test_orbit_needs_its_point(cases_raw: dict[str, Any], key: str) -> None:
    """An orbit case needs every point field but duty."""
    del _case(cases_raw, "of_imaging_hot")[key]
    assert _errors(_load(cases_raw)) == [("S2", f"baseline.json:cases[of_imaging_hot].{key}")]


def test_bound_needs_mode(cases_raw: dict[str, Any]) -> None:
    """A bound needs a mode."""
    del _case(cases_raw, "of_cold_bound_idle")["mode"]
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[of_cold_bound_idle].mode")]


def test_bad_words(cases_raw: dict[str, Any]) -> None:
    """life, attitude and orientation words outside their sets are S2."""
    _case(cases_raw, "of_idle_cold")["life"] = "mol"
    _case(cases_raw, "of_off_cold")["attitude"] = "XVV"
    _case(cases_raw, "tr_off_cold")["orientation"] = {"x": "up", "z": "nadir"}
    assert sorted(_errors(_load(cases_raw))) == [
        ("S2", "baseline.json:cases[of_idle_cold].life"),
        ("S2", "baseline.json:cases[of_off_cold].attitude"),
        ("S2", "baseline.json:cases[tr_off_cold].orientation.x"),
    ]


def test_orientation_unknown_key(cases_raw: dict[str, Any]) -> None:
    """An orientation key other than x and z is S2."""
    _case(cases_raw, "tr_off_cold")["orientation"]["y"] = "port"
    assert _errors(_load(cases_raw)) == [("S2", "baseline.json:cases[tr_off_cold].orientation.y")]


def test_settle_needs_reference(cases_raw: dict[str, Any]) -> None:
    """until_settled needs a reference; max_orbits is a whole number."""
    case = _case(cases_raw, "of_imaging_settle")
    case["until_settled"] = {"max_orbits": 1.5}
    assert sorted(_errors(_load(cases_raw))) == [
        ("S2", "baseline.json:cases[of_imaging_settle].until_settled.max_orbits"),
        ("S2", "baseline.json:cases[of_imaging_settle].until_settled.reference"),
    ]
