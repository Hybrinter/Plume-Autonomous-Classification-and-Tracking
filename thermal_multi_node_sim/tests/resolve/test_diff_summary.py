"""Tests of ``diff`` step 3: summaries of two runs of one case file."""

import dataclasses

from tcs.inputs.case_schema import CaseKind
from tcs.report.limits import Regime
from tcs.report.tables import SummaryRow
from tcs.resolve.diff import ChangeKind
from tcs.resolve.diff_summary import compare_summaries


def _row(case: str, flux: str, node: str, t_max: float = 40.0) -> SummaryRow:
    """A summary row of an orbit case with fixed values."""
    return SummaryRow(
        "on_facility", case, CaseKind.ORBIT, Regime.OPERATING, flux, "eol", "operating",
        "XVV_POS", None, None, 75.0, "imaging_half", 0.5, None, node, t_max, -10.0, 15.0,
        14.0, 0.5, -20.0, 70.0, 10.0, 30.0, True, 6, None, None, 1e-4, 0.1, 0.3, None, None,
        None,
    )  # fmt: skip


def test_no_change_below_floor() -> None:
    """A move under 0.1 K is not reported; the group is present and empty."""
    groups = compare_summaries(
        [_row("hot", "high_combined", "box")], [_row("hot", "high_combined", "box", 40.05)]
    )
    assert len(groups) == 1 and groups[0].title == "on_facility / hot / high_combined"
    assert groups[0].items == ()


def test_changes_of_temperatures_margins_and_settling() -> None:
    """Moved temperatures and margins, a value gone, and the settle orbit are reported."""
    a = dataclasses.replace(_row("hot", "high_combined", "box"), settle_orbit=4, settle_time_h=6.2)
    b = dataclasses.replace(
        _row("hot", "high_combined", "box", 41.0),
        t_orbit_mean_c=None,
        t_mean_c=15.08,
        margin_hot_k=29.0,
        settle_orbit=5,
        settle_time_h=7.75,
    )
    groups = compare_summaries([a], [b])
    item = groups[0].items[0]
    assert item.item == "box" and item.kind is ChangeKind.CHANGED
    fields = {f.name: f for f in item.fields}
    assert list(fields) == [
        "t_max_c",
        "t_orbit_mean_c",
        "margin_hot_k",
        "settle_orbit",
        "settle_time_h",
    ]
    assert (fields["t_max_c"].a, fields["t_max_c"].b) == ("40.000 C", "41.000 C")
    assert fields["t_max_c"].delta == "+1.000 K"
    assert fields["t_orbit_mean_c"].b == "(absent)"
    assert fields["margin_hot_k"].delta == "-1.000 K"
    assert (fields["settle_orbit"].a, fields["settle_orbit"].b) == ("4", "5")
    assert fields["settle_time_h"].delta == "+1.550 h"


def test_flux_sets_of_a_bound_are_separate_rows() -> None:
    """Two flux sets of one bound case are matched apart, each its own group."""
    hot = dataclasses.replace(
        _row("of_hot_bound", "high_combined", "box"), kind=CaseKind.BOUND_HOT, life=None
    )
    solar = dataclasses.replace(hot, flux="high_solar", t_max_c=38.0)
    moved = dataclasses.replace(solar, t_max_c=39.0)
    groups = compare_summaries([hot, solar], [hot, moved])
    assert [g.title for g in groups] == [
        "on_facility / of_hot_bound / high_combined",
        "on_facility / of_hot_bound / high_solar",
    ]
    assert groups[0].items == ()
    assert [f.name for f in groups[1].items[0].fields] == ["t_max_c"]


def test_added_removed_rows_and_group_order() -> None:
    """Rows on one side only; groups in the order of a, then new groups of b."""
    a = [_row("hot", "high_combined", "box"), _row("hot", "high_combined", "lid")]
    b = [
        _row("cold", "low_combined", "box"),
        _row("hot", "high_combined", "box"),
        _row("hot", "high_combined", "cam"),
    ]
    groups = compare_summaries(a, b)
    assert [g.title for g in groups] == [
        "on_facility / hot / high_combined",
        "on_facility / cold / low_combined",
    ]
    kinds = {(i.item, i.kind) for i in groups[0].items}
    assert kinds == {("lid", ChangeKind.REMOVED), ("cam", ChangeKind.ADDED)}
    added = groups[1].items[0]
    assert added.kind is ChangeKind.ADDED and added.detail == "t_max_c 40.000 C, t_min_c -10.000 C"
