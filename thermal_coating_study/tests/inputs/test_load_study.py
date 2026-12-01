"""Study reader: coatings, schedules and numerics."""

from typing import Any

import pytest
from tcs.inputs.load_reader import Sink
from tcs.inputs.load_study import read_study
from tcs.inputs.study_schema import ScheduleKind


def test_study(example: dict[str, Any]) -> None:
    """The example study reads with lives, schedules and numerics."""
    sink = Sink("study.json")
    study = read_study(sink, example["study"])
    assert sink.findings == []
    assert [c.id for c in study.coatings][0] == "az93"
    assert study.coatings[2].min_temp_k == pytest.approx(233.15)
    imaging = study.schedules["imaging"]
    assert imaging.kind is ScheduleKind.NOON_WINDOW and imaging.duty == 0.5
    assert imaging.modes() == ("imaging", "idle")
    assert study.schedules["off"].modes() == ("off",)
    assert study.numerics.rays_per_surface == 800000
    assert study.flux_sets["cold"].olr_w_per_m2 == 200.0


def test_off_mode_default(example: dict[str, Any]) -> None:
    """A noon window without off_mode is off outside the window."""
    del example["study"]["schedules"]["imaging"]["off_mode"]
    sink = Sink("study.json")
    study = read_study(sink, example["study"])
    assert sink.findings == []
    assert study.schedules["imaging"].off_mode == "off"


def test_numerics_need_integers(example: dict[str, Any]) -> None:
    """A ray count written as a float is S2."""
    example["study"]["numerics"]["rays_per_surface"] = 2.0e5
    sink = Sink("study.json")
    read_study(sink, example["study"])
    assert [f.obj for f in sink.findings] == ["study.json:numerics.rays_per_surface"]


def test_removed_steady_tol_is_unknown_key(example: dict[str, Any]) -> None:
    """A study that still has numerics.steady_tol_k gets exactly one S2 unknown-key finding."""
    example["study"]["numerics"]["steady_tol_k"] = 0.001
    sink = Sink("study.json")
    read_study(sink, example["study"])
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "study.json:numerics.steady_tol_k")]
    assert "unknown key 'steady_tol_k'" in sink.findings[0].message


def test_removed_visibility_points_is_unknown_key(example: dict[str, Any]) -> None:
    """A study that still has numerics.visibility_points_per_surface gets one S2 finding."""
    example["study"]["numerics"]["visibility_points_per_surface"] = 36
    sink = Sink("study.json")
    read_study(sink, example["study"])
    assert [f.rule for f in sink.findings] == ["S2"]
    assert "unknown key 'visibility_points_per_surface'" in sink.findings[0].message
