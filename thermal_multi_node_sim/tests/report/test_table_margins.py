"""Tests of the margins table derived from the summary rows."""

from dataclasses import replace

import pytest
from tcs.inputs.case_schema import CaseKind
from tcs.report.limits import Regime
from tcs.report.tables import MarginRow, SummaryRow, margin_rows

OP = Regime.OPERATING
SV = Regime.SURVIVAL
LIMITS: dict[tuple[Regime, str], tuple[float | None, float | None]] = {
    (OP, "cam"): (-5.0, 45.0),
    (SV, "cam"): (-25.0, 60.0),
    (OP, "jet"): (-20.0, 90.0),
    (SV, "jet"): (None, None),
}


def _row(
    case: str, kind: CaseKind, regime: Regime, node: str, t_max: float, t_min: float,
    flux: str = "high_combined", environment: str = "on_facility",
) -> SummaryRow:  # fmt: skip
    """A summary row with the limits of the node in the regime."""
    cold, hot = LIMITS[(regime, node)]
    return SummaryRow(
        environment, case, kind, regime, flux, None, "operating", "XVV_POS", None, None, None,
        None, None, None, node, t_max, t_min, None, None, None, cold, hot, None, None, True,
        None, None, None, None, None, None, None, None, None,
    )  # fmt: skip


def _bound(case: str, kind: CaseKind, regime: Regime, node: str, t: float, flux: str) -> SummaryRow:
    """A bound row: both peaks hold the bound temperature."""
    return _row(case, kind, regime, node, t, t, flux)


def _orbit(case: str, regime: Regime, node: str, t_max: float, t_min: float) -> SummaryRow:
    """An orbit row."""
    return _row(case, CaseKind.ORBIT, regime, node, t_max, t_min)


HOT = CaseKind.BOUND_HOT
COLD = CaseKind.BOUND_COLD


def test_highest_hot_and_lowest_cold_bound() -> None:
    """Bounds take the extreme over three flux sets and two bound cases."""
    rows = [
        _bound("hot_a", HOT, OP, "cam", 50.0, "high_albedo"),
        _bound("hot_a", HOT, OP, "cam", 52.5, "high_combined"),
        _bound("hot_a", HOT, OP, "cam", 51.0, "high_olr"),
        _bound("hot_b", HOT, OP, "cam", 49.0, "high_albedo"),
        _bound("hot_b", HOT, OP, "cam", 53.25, "high_olr"),
        _bound("hot_b", HOT, OP, "cam", 48.0, "high_combined"),
        _bound("cold_a", COLD, OP, "cam", -30.0, "low_albedo"),
        _bound("cold_a", COLD, OP, "cam", -31.5, "low_combined"),
        _bound("cold_a", COLD, OP, "cam", -30.5, "low_olr"),
        _orbit("orb", OP, "cam", 40.0, 2.0),
    ]
    (row,) = margin_rows(rows)
    assert row.bound_hot_c == 53.25
    assert row.bound_cold_c == -31.5


def test_peaks_and_their_cases() -> None:
    """The highest and lowest orbit peaks name the case that sets each."""
    rows = [
        _orbit("warm", OP, "cam", 41.0, 5.0),
        _orbit("cool", OP, "cam", 30.0, -1.0),
        _orbit("mid", OP, "cam", 35.0, 0.0),
    ]
    (row,) = margin_rows(rows)
    assert (row.peak_max_c, row.peak_max_case) == (41.0, "warm")
    assert (row.peak_min_c, row.peak_min_case) == (-1.0, "cool")


def test_transients_ignored() -> None:
    """Transient rows do not enter the peaks and give no group of their own."""
    rows = [
        _orbit("orb", OP, "cam", 40.0, 2.0),
        _row("settle", CaseKind.TRANSIENT, OP, "cam", 44.0, -3.0),
        _row("cooldown", CaseKind.TRANSIENT, SV, "cam", 20.0, -24.0),
    ]
    (row,) = margin_rows(rows)
    assert (row.regime, row.peak_max_c, row.peak_min_c) == (OP, 40.0, 2.0)


def test_regimes_kept_apart() -> None:
    """A node with different operating and survival limits gives one row per regime."""
    rows = [
        _orbit("off_orbit", SV, "cam", 10.0, -20.0),
        _orbit("imaging", OP, "cam", 40.0, 2.0),
        _bound("hot_off", HOT, SV, "cam", 15.0, "high_olr"),
        _bound("hot_imaging", HOT, OP, "cam", 50.0, "high_olr"),
    ]
    out = margin_rows(rows)
    assert [(r.regime, r.node) for r in out] == [(OP, "cam"), (SV, "cam")]
    operating, survival = out
    assert (operating.limit_cold_c, operating.limit_hot_c) == (-5.0, 45.0)
    assert (survival.limit_cold_c, survival.limit_hot_c) == (-25.0, 60.0)
    assert (operating.bound_hot_c, survival.bound_hot_c) == (50.0, 15.0)
    assert (operating.peak_max_case, survival.peak_max_case) == ("imaging", "off_orbit")
    assert survival.margin_cold_k == pytest.approx(-20.0 - (-25.0))


def test_bounds_without_orbit() -> None:
    """A group with bounds but no orbit has empty peaks and margins."""
    rows = [_bound("cold_off", COLD, SV, "cam", -40.0, "low_olr")]
    assert margin_rows(rows) == [
        MarginRow("on_facility", SV, "cam", None, -40.0, None, None, None, None, -25.0, 60.0,
                  None, None),
    ]  # fmt: skip


def test_margins_arithmetic() -> None:
    """Hot margin is limit minus peak; cold margin is peak minus limit; no limit, no margin."""
    rows = [
        _orbit("orb", OP, "cam", 47.5, -2.0),
        _orbit("orb", SV, "jet", 70.0, -10.0),
    ]
    cam, jet = margin_rows(rows)
    assert cam.margin_hot_k == pytest.approx(45.0 - 47.5)
    assert cam.margin_cold_k == pytest.approx(-2.0 - (-5.0))
    assert (jet.limit_cold_c, jet.limit_hot_c) == (None, None)
    assert (jet.margin_cold_k, jet.margin_hot_k) == (None, None)


def test_row_order() -> None:
    """Rows: environment as first seen, operating before survival, nodes as first seen."""
    rows = [
        _orbit("a", SV, "jet", 1.0, 0.0),
        _orbit("b", OP, "cam", 1.0, 0.0),
        _orbit("c", OP, "jet", 1.0, 0.0),
        replace(_orbit("d", OP, "cam", 1.0, 0.0), environment="transfer"),
    ]
    out = margin_rows(rows)
    assert [(r.environment, r.regime, r.node) for r in out] == [
        ("on_facility", OP, "jet"),
        ("on_facility", OP, "cam"),
        ("on_facility", SV, "jet"),
        ("transfer", OP, "cam"),
    ]
