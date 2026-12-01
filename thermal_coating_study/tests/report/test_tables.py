"""Tests of the result tables: round trips, formatting, empty cells, point names, summary."""

from dataclasses import replace
from pathlib import Path

import pytest
from tcs.inputs.env_schema import CaseKind
from tcs.report.tables import (
    CASE_COLUMNS,
    CaseRow,
    FloatKind,
    FlowKind,
    FlowRow,
    History,
    HistoryRow,
    PointKey,
    SummaryRow,
    case_table_path,
    flows_path,
    fmt_float,
    history_path,
    history_points,
    parse_point_name,
    point_name,
    read_case_table,
    read_flows,
    read_history,
    read_summary,
    summary_path,
    summary_rows,
    write_case_table,
    write_flows,
    write_history,
    write_summary,
)


def _row(point: str, node: str, t_min: float, t_max: float) -> CaseRow:
    """A cyclic row with the given extremes."""
    row = CaseRow(
        "on_facility", "eol", "hot", CaseKind.CYCLIC_SWEEP, "imaging", "az93", point, None,
        0.0, None, 0.5, 0, node, t_min, t_max, 20.0, 21.5, 0.75, -5.0, 45.0, t_min + 5.0,
        45.0 - t_max, True, 0.002, 1.5e-9, 1.25, 2.5,
    )  # fmt: skip
    return row


def test_case_table_round_trip(tmp_path: Path) -> None:
    """Case rows written and read back are equal, empty cells included."""
    rows = [
        _row("beta+0", "jetson", 10.0, 30.25),
        replace(_row("beta+0", "swir_lens", -3.5, 12.125), limit_cold_c=None, margin_cold_k=None),
        replace(
            _row("att07_beta-45", "tray", -20.0, -20.0), kind=CaseKind.STEADY_SWEEP,
            orientation=7, beta_deg=-45.0, max_rate_c_per_min=None, converged=None,
            q_mount_mean_w=None, q_mount_max_w=None, t_steady_c=None,
        ),
    ]  # fmt: skip
    path = case_table_path(tmp_path, "hot")
    write_case_table(path, rows)
    assert read_case_table(path) == rows
    text = path.read_bytes().decode("utf-8")
    assert text.splitlines()[0] == ",".join(CASE_COLUMNS)
    assert "\r" not in text and text.endswith("\n")
    tray = text.splitlines()[3].split(",")
    assert tray[CASE_COLUMNS.index("max_rate_c_per_min")] == ""
    assert tray[CASE_COLUMNS.index("kind")] == "steady_sweep"


def test_summary_round_trip(tmp_path: Path) -> None:
    """Summary rows written and read back are equal."""
    rows = [
        SummaryRow("transfer", "bol", "steady_cold", "az93", "jetson", 1.5, "att07_beta-45",
                   -30.25, "att00_beta+0", 1.5, -30.25, None, None, None, None, None, None, None),
    ]  # fmt: skip
    write_summary(summary_path(tmp_path), rows)
    assert read_summary(summary_path(tmp_path)) == rows


def test_history_round_trip(tmp_path: Path) -> None:
    """History tables keep their node columns and rows."""
    history = History(
        ("jetson", "tray"),
        (
            HistoryRow("az93", 0.0, True, "imaging", (20.5, -3.25)),
            HistoryRow("az93", 60.0, False, "idle", (19.875, -3.5)),
        ),
    )
    path = history_path(tmp_path, "hot", "beta+0")
    write_history(path, history)
    assert path.name == "hot__beta+0_history.csv"
    assert read_history(path) == history
    assert path.read_text(encoding="utf-8").splitlines()[0] == "coating,t_s,sunlit,mode,jetson,tray"


def test_flows_round_trip(tmp_path: Path) -> None:
    """Flow tables round trip; a missing end is an empty cell."""
    rows = [
        FlowRow("az93", FlowKind.CONDUCTOR, "strap_1", "jetson", "plate", 1.5, -0.25, 3.0),
        FlowRow("az93", FlowKind.ENV_EARTH_IR, "jetson", "jetson", None, 0.5, 0.5, 0.5),
    ]
    path = flows_path(tmp_path, "hot", "beta+0")
    write_flows(path, rows)
    assert path.name == "flows_hot__beta+0.csv"
    assert read_flows(path) == rows
    assert "env_earth_ir,jetson,jetson,," in path.read_text(encoding="utf-8")


def test_wrong_header_raises(tmp_path: Path) -> None:
    """A table with other columns is refused."""
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        read_case_table(path)


def test_comma_in_text_raises(tmp_path: Path) -> None:
    """A text cell with a comma is refused."""
    with pytest.raises(ValueError):
        write_case_table(tmp_path / "x.csv", [_row("beta+0", "a,b", 1.0, 2.0)])


def test_fmt_float() -> None:
    """The formatting helper follows notes R18 and writes no negative zero."""
    assert fmt_float(None, FloatKind.TEMP) == ""
    assert fmt_float(-12.34567, FloatKind.TEMP) == "-12.346"
    assert fmt_float(-0.0001, FloatKind.TEMP) == "0.000"
    assert fmt_float(1.23456789, FloatKind.POWER) == "1.234568"
    assert fmt_float(0.5, FloatKind.SHARE) == "0.500000"
    assert fmt_float(0.123456789, FloatKind.CONDUCTANCE) == "0.123457"
    assert fmt_float(1234567.0, FloatKind.CONDUCTANCE) == "1.23457e+06"
    assert fmt_float(-45.0, FloatKind.ANGLE) == "-45"
    assert fmt_float(float("inf"), FloatKind.TEMP) == "inf"


@pytest.mark.parametrize(
    ("parts", "name"),
    [
        ((None, 0.0, None), "beta+0"),
        ((None, -0.0, None), "beta+0"),
        ((None, 75.0, None), "beta+75"),
        ((None, -75.0, 1.0), "beta-75_duty100"),
        ((7, -45.0, None), "att07_beta-45"),
        ((None, 37.5, 0.5), "beta+37p5_duty050"),
        ((None, None, 0.29), "duty029"),
        ((None, None, 0.125), "duty012p5"),
        ((12, None, 0.0), "att12_duty000"),
        ((None, None, None), "run"),
    ],
)
def test_point_names(parts: tuple[int | None, float | None, float | None], name: str) -> None:
    """Point names follow notes R23 and parse back to the same values."""
    assert point_name(*parts) == name
    key = parse_point_name(name)
    assert key == PointKey(*parts)
    assert point_name(key.orientation, key.beta_deg, key.duty) == name


@pytest.mark.parametrize("name", ["beta0", "beta+1.5", "duty50_beta+0", "att07_att08", "x"])
def test_bad_point_names(name: str) -> None:
    """Names that are not point names are refused."""
    with pytest.raises(ValueError):
        parse_point_name(name)


def test_history_points(tmp_path: Path) -> None:
    """History points of a case ignore files of a case with a longer id."""
    history = History(("a",), (HistoryRow("az93", 0.0, True, "off", (1.0,)),))
    write_history(history_path(tmp_path, "power_loss", "run"), history)
    write_history(history_path(tmp_path, "power_loss_hot", "run"), history)
    write_history(history_path(tmp_path, "hot", "beta+45"), history)
    write_history(history_path(tmp_path, "hot", "beta+0"), history)
    assert history_points(tmp_path, "power_loss") == ["run"]
    assert history_points(tmp_path, "hot") == ["beta+0", "beta+45"]
    assert history_points(tmp_path, "cold") == []


def test_summary_rows() -> None:
    """Summary: highest maximum, lowest minimum and where; margins of the extremes."""
    rows = [
        replace(_row("beta-75", "jetson", 5.0, 30.0), t_steady_c=18.0, q_mount_max_w=1.0),
        replace(_row("beta+0", "jetson", -2.0, 41.0), t_steady_c=25.0, max_rate_c_per_min=1.5),
        replace(_row("beta+75", "jetson", -2.0, 41.0), t_steady_c=24.0, q_mount_max_w=4.0),
        replace(_row("beta+0", "swir_lens", 1.0, 2.0), limit_hot_c=None),
        replace(_row("beta+0", "jetson", 0.0, 0.0), coating="azw_la2"),
    ]
    out = summary_rows(rows)
    assert [(r.coating, r.node) for r in out] == [
        ("az93", "jetson"),
        ("az93", "swir_lens"),
        ("azw_la2", "jetson"),
    ]
    first = out[0]
    assert (first.t_max_c, first.at_max, first.t_min_c, first.at_min) == (
        41.0,
        "beta+0",
        -2.0,
        "beta+0",
    )
    assert (first.t_steady_max_c, first.t_steady_min_c) == (25.0, 18.0)
    assert first.max_rate_c_per_min == 1.5
    assert first.q_mount_max_w == 4.0
    assert first.margin_hot_k == pytest.approx(45.0 - 41.0)
    assert first.margin_cold_k == pytest.approx(-2.0 - (-5.0))
    assert out[1].limit_hot_c is None and out[1].margin_hot_k is None
