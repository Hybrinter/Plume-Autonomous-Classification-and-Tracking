"""Tests of the result tables: fixed headers, round trips, empty cells, paths, file order."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from tcs.inputs.case_schema import CaseKind
from tcs.report.limits import Regime
from tcs.report.tables import (
    FloatKind,
    FlowKind,
    FlowRow,
    History,
    HistoryRow,
    MarginRow,
    PeakRow,
    SummaryRow,
    case_charts_dir,
    case_dir,
    case_kind_word,
    flows_path,
    fmt_float,
    heatflow_page_path,
    history_path,
    input_dir,
    margins_path,
    parse_case_kind,
    peaks_path,
    read_flows,
    read_history,
    read_margins,
    read_peaks,
    read_summary,
    run_charts_dir,
    sorted_summary,
    state_path,
    summary_path,
    write_flows,
    write_history,
    write_margins,
    write_peaks,
    write_summary,
)

SUMMARY_HEADER = (
    "environment,case,kind,regime,flux,life,pose,attitude,orientation,orientation_index,"
    "beta_deg,schedule,duty,mode,node,t_max_c,t_min_c,t_mean_c,t_orbit_mean_c,"
    "max_rate_c_per_min,limit_cold_c,limit_hot_c,margin_cold_k,margin_hot_k,converged,"
    "orbits,settle_orbit,settle_time_h,energy_imbalance,q_mount_mean_w,q_mount_max_w,"
    "envelope_load_w,envelope_beta_deg,envelope_angle_deg"
)
MARGINS_HEADER = (
    "environment,regime,node,bound_hot_c,bound_cold_c,peak_max_c,peak_max_case,peak_min_c,"
    "peak_min_case,limit_cold_c,limit_hot_c,margin_cold_k,margin_hot_k"
)
PEAKS_HEADER = "orbit,node,t_max_c,t_min_c,d_max_k,d_min_k,settled"
FLOWS_HEADER = "kind,id,a,b,mean_w,min_w,max_w"


def _header(path: Path) -> str:
    """First line of a written table."""
    return path.read_text(encoding="utf-8").splitlines()[0]


def _orbit_row(case: str, node: str) -> SummaryRow:
    """A full orbit row of a free environment."""
    return SummaryRow(
        "transfer", case, CaseKind.ORBIT, Regime.SURVIVAL, "low_olr", "bol", "stowed", None,
        "x=ram z=nadir", 0, 0.0, "off", None, None, node, -10.25, -30.5, -20.125, -20.0,
        0.375, -25.0, 60.0, -5.5, 70.25, True, 12, None, None, 1.5e-09, 0.25, 0.75, None,
        None, None,
    )  # fmt: skip


def _bound_row(flux: str, node: str) -> SummaryRow:
    """A hot bound row of a station environment."""
    return SummaryRow(
        "on_facility", "of_hot_bound", CaseKind.BOUND_HOT, Regime.OPERATING, flux, None,
        "operating", "XVV_POS", None, None, None, None, None, "imaging", node, 55.5, 55.5,
        None, None, None, -5.0, 45.0, 60.5, -10.5, True, None, None, None, 2.5e-07, 1.0,
        1.0, 3.125, -75.0, 182.5,
    )  # fmt: skip


def test_summary_round_trip(tmp_path: Path) -> None:
    """Summary rows of every kind round trip; empty cells read back as None."""
    settle = replace(
        _orbit_row("tr_cooldown", "jetson"), kind=CaseKind.TRANSIENT, t_orbit_mean_c=None,
        settle_orbit=7, settle_time_h=10.811111, duty=0.5,
    )  # fmt: skip
    cold = replace(
        _bound_row("low_olr", "tray"), kind=CaseKind.BOUND_COLD, regime=Regime.SURVIVAL,
        mode="off", limit_cold_c=None, limit_hot_c=None, margin_cold_k=None,
        margin_hot_k=None, envelope_load_w=None, envelope_beta_deg=None,
        envelope_angle_deg=None,
    )  # fmt: skip
    rows = [_bound_row("high_olr", "jetson"), cold, _orbit_row("tr_off_cold", "jetson"), settle]
    path = summary_path(tmp_path)
    write_summary(path, rows)
    assert read_summary(path) == rows
    text = path.read_bytes().decode("utf-8")
    assert _header(path) == SUMMARY_HEADER
    assert "\r" not in text and text.endswith("\n")
    bound = text.splitlines()[1].split(",")
    columns = SUMMARY_HEADER.split(",")
    assert bound[columns.index("kind")] == "bound_hot"
    assert bound[columns.index("regime")] == "operating"
    assert bound[columns.index("life")] == ""
    assert bound[columns.index("t_mean_c")] == ""
    orbit = text.splitlines()[3].split(",")
    assert orbit[columns.index("orientation")] == "x=ram z=nadir"
    assert orbit[columns.index("attitude")] == ""
    assert orbit[columns.index("orientation_index")] == "0"


def test_margins_round_trip(tmp_path: Path) -> None:
    """Margin rows round trip; empty cells read back as None."""
    rows = [
        MarginRow("on_facility", Regime.OPERATING, "jetson", 60.0, None, 46.0, "of_imaging_hot",
                  34.0, "of_imaging_hot", -20.0, 90.0, 54.0, 44.0),
        MarginRow("on_facility", Regime.SURVIVAL, "tray", None, -48.0, None, None, None, None,
                  None, None, None, None),
    ]  # fmt: skip
    path = margins_path(tmp_path)
    write_margins(path, rows)
    assert read_margins(path) == rows
    assert _header(path) == MARGINS_HEADER
    assert path.read_text(encoding="utf-8").splitlines()[2].startswith("on_facility,survival,")


def test_history_round_trip(tmp_path: Path) -> None:
    """History tables keep their node columns and rows; no coating column."""
    history = History(
        ("jetson", "tray"),
        (
            HistoryRow(0.0, True, "imaging", (20.5, -3.25)),
            HistoryRow(92.667, False, "idle", (19.875, -3.5)),
        ),
    )
    path = history_path(case_dir(tmp_path, "of_imaging_hot"))
    write_history(path, history)
    assert read_history(path) == history
    assert _header(path) == "t_s,sunlit,mode,jetson,tray"


def test_peaks_round_trip(tmp_path: Path) -> None:
    """Peak rows round trip; a set-duration run has empty distances."""
    rows = [
        PeakRow(1, "jetson", 30.5, 14.25, -15.5, -19.75, False),
        PeakRow(8, "jetson", 45.95, 33.975, -0.05, -0.025, True),
        PeakRow(1, "tray", 2.5, -1.0, None, None, None),
    ]
    path = peaks_path(case_dir(tmp_path, "of_imaging_settle"))
    write_peaks(path, rows)
    assert read_peaks(path) == rows
    assert _header(path) == PEAKS_HEADER
    assert path.read_text(encoding="utf-8").splitlines()[3] == "1,tray,2.500,-1.000,,,"


def test_flows_round_trip(tmp_path: Path) -> None:
    """Flow tables round trip; a missing end is an empty cell."""
    rows = [
        FlowRow(FlowKind.CONDUCTOR, "strap_1", "jetson", "plate", 1.5, -0.25, 3.0),
        FlowRow(FlowKind.ENV_EARTH_IR, "jetson", "jetson", None, 0.5, 0.5, 0.5),
    ]
    path = flows_path(case_dir(tmp_path, "of_hot_bound"), "high_olr")
    write_flows(path, rows)
    assert read_flows(path) == rows
    assert _header(path) == FLOWS_HEADER
    assert "env_earth_ir,jetson,jetson,," in path.read_text(encoding="utf-8")


def test_paths() -> None:
    """Paths follow the run folder layout."""
    run = Path("runs/baseline/baseline")
    case = case_dir(run, "of_hot_bound")
    assert summary_path(run) == run / "summary.csv"
    assert margins_path(run) == run / "margins.csv"
    assert input_dir(run) == run / "input"
    assert run_charts_dir(run) == run / "charts"
    assert case == run / "cases" / "of_hot_bound"
    assert history_path(case) == case / "history.csv"
    assert peaks_path(case) == case / "peaks.csv"
    assert state_path(case) == case / "state.json"
    assert flows_path(case, None) == case / "flows.csv"
    assert flows_path(case, "high_olr") == case / "flows_high_olr.csv"
    assert heatflow_page_path(case, None) == case / "heatflow.html"
    assert heatflow_page_path(case, "low_olr") == case / "heatflow_low_olr.html"
    assert case_charts_dir(case) == case / "charts"


@pytest.mark.parametrize(
    "reader", [read_summary, read_margins, read_peaks, read_flows, read_history]
)
def test_wrong_header_raises(tmp_path: Path, reader: Callable[[Path], object]) -> None:
    """A table with other columns is refused."""
    path = tmp_path / "x.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        reader(path)


def test_old_summary_refused(tmp_path: Path) -> None:
    """A summary with the old coating columns is refused."""
    path = tmp_path / "summary.csv"
    path.write_text("environment,life,case,coating,node\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        read_summary(path)


def test_comma_in_text_raises(tmp_path: Path) -> None:
    """A text cell with a comma is refused."""
    with pytest.raises(ValueError):
        write_summary(tmp_path / "x.csv", [_orbit_row("a,b", "jetson")])


def test_case_kind_words() -> None:
    """Case kind words round trip; an unknown word is refused."""
    assert [case_kind_word(k) for k in CaseKind] == [
        "bound_hot",
        "bound_cold",
        "orbit",
        "transient",
    ]
    for kind in CaseKind:
        assert parse_case_kind(case_kind_word(kind)) is kind
    with pytest.raises(ValueError):
        parse_case_kind("cyclic_sweep")


def test_sorted_summary() -> None:
    """Summary rows sort by case-file order, flux set order and node order."""
    rows = [
        _bound_row("high_olr", "tray"),
        _orbit_row("tr_off_cold", "jetson"),
        _bound_row("high_olr", "jetson"),
        _bound_row("high_albedo", "tray"),
    ]
    cases = ["of_hot_bound", "tr_off_cold"]
    fluxes = ["high_albedo", "high_olr", "low_olr"]
    out = sorted_summary(rows, cases, fluxes, ["jetson", "tray"])
    assert [(r.case, r.flux, r.node) for r in out] == [
        ("of_hot_bound", "high_albedo", "tray"),
        ("of_hot_bound", "high_olr", "jetson"),
        ("of_hot_bound", "high_olr", "tray"),
        ("tr_off_cold", "low_olr", "jetson"),
    ]
    with pytest.raises(ValueError, match="node"):
        sorted_summary(rows, cases, fluxes, ["jetson"])


def test_fmt_float() -> None:
    """The formatting helper writes no negative zero and keeps the precision per kind."""
    assert fmt_float(None, FloatKind.TEMP) == ""
    assert fmt_float(-12.34567, FloatKind.TEMP) == "-12.346"
    assert fmt_float(-0.0001, FloatKind.TEMP) == "0.000"
    assert fmt_float(1.23456789, FloatKind.POWER) == "1.234568"
    assert fmt_float(0.5, FloatKind.SHARE) == "0.500000"
    assert fmt_float(10.8111111, FloatKind.HOURS) == "10.811111"
    assert fmt_float(0.123456789, FloatKind.CONDUCTANCE) == "0.123457"
    assert fmt_float(1234567.0, FloatKind.CONDUCTANCE) == "1.23457e+06"
    assert fmt_float(-45.0, FloatKind.ANGLE) == "-45"
    assert fmt_float(float("inf"), FloatKind.TEMP) == "inf"
