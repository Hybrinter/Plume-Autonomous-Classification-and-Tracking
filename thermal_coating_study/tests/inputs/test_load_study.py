"""Study reader: flux sets, mission window, schedules and removed keys."""

import datetime
from typing import Any

from tcs.inputs.load_reader import Sink
from tcs.inputs.load_study import read_study
from tcs.inputs.study_schema import ScheduleKind
from tcs.types import Severity, Side


def _read(raw: dict[str, Any]) -> list[tuple[str, str]]:
    """Rule and object of every finding of the study reader."""
    sink = Sink("study.json")
    read_study(sink, raw)
    return [(f.rule, f.obj) for f in sink.findings]


def test_study(example: dict[str, Any]) -> None:
    """The example study reads with six flux sets, the window and schedules."""
    sink = Sink("study.json")
    study = read_study(sink, example["study"])
    assert sink.findings == []
    assert study.solar_constant_w_per_m2 == 1361.0
    assert study.mission_window.start == datetime.date(2028, 1, 1)
    assert study.mission_window.end == datetime.date(2028, 7, 31)
    assert list(study.flux_sets) == [
        "high_albedo", "high_combined", "high_olr", "low_albedo", "low_combined", "low_olr",
    ]  # fmt: skip
    assert [f.side for f in study.flux_sets.values()] == [Side.HIGH] * 3 + [Side.LOW] * 3
    assert all(f.solar_w_per_m2 is None for f in study.flux_sets.values())
    low_olr = study.flux_sets["low_olr"]
    assert low_olr.albedo == 0.3 and low_olr.olr_w_per_m2 == 200.0
    assert low_olr.prov.note is not None and "clean copy" in low_olr.prov.note
    imaging = study.schedules["imaging"]
    assert imaging.kind is ScheduleKind.NOON_WINDOW and imaging.duty == 0.5
    assert imaging.modes() == ("imaging", "idle")
    assert study.schedules["off"].modes() == ("off",)


def test_explicit_solar_value(example: dict[str, Any]) -> None:
    """An explicit solar value is kept; 0 is allowed."""
    example["study"]["flux_sets"]["high_olr"]["solar_w_per_m2"] = 1414.0
    example["study"]["flux_sets"]["low_olr"]["solar_w_per_m2"] = 0
    sink = Sink("study.json")
    study = read_study(sink, example["study"])
    assert sink.findings == []
    assert study.flux_sets["high_olr"].solar_w_per_m2 == 1414.0
    assert study.flux_sets["low_olr"].solar_w_per_m2 == 0.0


def test_off_mode_default(example: dict[str, Any]) -> None:
    """A noon window without off_mode is off outside the window."""
    del example["study"]["schedules"]["imaging"]["off_mode"]
    sink = Sink("study.json")
    study = read_study(sink, example["study"])
    assert sink.findings == []
    assert study.schedules["imaging"].off_mode == "off"


def test_bad_side_is_s2(example: dict[str, Any]) -> None:
    """A side other than high or low is S2."""
    example["study"]["flux_sets"]["high_olr"]["side"] = "hot"
    assert _read(example["study"]) == [("S2", "study.json:flux_sets.high_olr.side")]


def test_missing_side_is_s2(example: dict[str, Any]) -> None:
    """A flux set without a side is S2."""
    del example["study"]["flux_sets"]["low_olr"]["side"]
    assert _read(example["study"]) == [("S2", "study.json:flux_sets.low_olr.side")]


def test_bad_date_is_s2(example: dict[str, Any]) -> None:
    """A date that is not YYYY-MM-DD, or a day that does not exist, is S2."""
    example["study"]["mission_window"]["start"] = "2028/01/01"
    example["study"]["mission_window"]["end"] = "2028-02-30"
    assert _read(example["study"]) == [
        ("S2", "study.json:mission_window.start"),
        ("S2", "study.json:mission_window.end"),
    ]


def test_old_coatings_key_is_unknown(example: dict[str, Any]) -> None:
    """A study that still holds coatings gets the unknown-key S2."""
    example["study"]["coatings"] = []
    sink = Sink("study.json")
    read_study(sink, example["study"])
    assert [(f.rule, f.severity, f.obj) for f in sink.findings] == [
        ("S2", Severity.ERROR, "study.json:coatings")
    ]
    assert "unknown key 'coatings'" in sink.findings[0].message


def test_old_numerics_key_is_unknown(example: dict[str, Any]) -> None:
    """A study that still holds numerics gets the unknown-key S2."""
    example["study"]["numerics"] = {"rays_per_surface": 800000}
    assert _read(example["study"]) == [("S2", "study.json:numerics")]
