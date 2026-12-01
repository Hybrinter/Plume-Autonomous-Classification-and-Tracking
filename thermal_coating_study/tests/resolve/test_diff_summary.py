"""Tests of ``diff`` step 3: summaries of two runs."""

import dataclasses

from tcs.report.tables import SummaryRow
from tcs.resolve.diff import ChangeKind
from tcs.resolve.diff_summary import compare_summaries


def _row(case: str, node: str, t_max: float = 40.0) -> SummaryRow:
    """A summary row with fixed values."""
    return SummaryRow(
        "on_facility", "eol", case, "az93", node, t_max, "beta+0", -10.0, "beta-75",
        30.0, 0.0, 1.0, -20.0, 70.0, 10.0, 30.0, 0.5, 1.0,
    )  # fmt: skip


def test_no_change_below_floor() -> None:
    """A move under 0.1 K is not reported; the group is present and empty."""
    groups = compare_summaries([_row("hot", "box")], [_row("hot", "box", 40.05)])
    assert len(groups) == 1 and groups[0].title == "on_facility / eol / hot"
    assert groups[0].items == ()


def test_changes_with_points_and_margins() -> None:
    """Maximum with its point, steady value and margins; the minimum unchanged."""
    b = dataclasses.replace(
        _row("hot", "box", 41.0), at_max="beta+75", t_steady_max_c=None, margin_hot_k=29.0
    )
    groups = compare_summaries([_row("hot", "box")], [b])
    item = groups[0].items[0]
    assert item.item == "az93 / box" and item.kind is ChangeKind.CHANGED
    fields = {f.name: f for f in item.fields}
    assert set(fields) == {"t_max_c", "t_steady_max_c", "margin_hot_k"}
    assert fields["t_max_c"].a == "40.000 C at beta+0"
    assert fields["t_max_c"].b == "41.000 C at beta+75"
    assert fields["t_max_c"].delta == "+1.000 K"
    assert fields["t_steady_max_c"].b == "(absent)"
    assert fields["margin_hot_k"].delta == "-1.000 K"


def test_added_removed_rows_and_group_order() -> None:
    """Rows on one side only; groups in the order of a, then new groups of b."""
    a = [_row("hot", "box"), _row("hot", "lid")]
    b = [_row("cold", "box"), _row("hot", "box"), _row("hot", "cam")]
    groups = compare_summaries(a, b)
    assert [g.title for g in groups] == ["on_facility / eol / hot", "on_facility / eol / cold"]
    kinds = {(i.item, i.kind) for i in groups[0].items}
    assert kinds == {("az93 / lid", ChangeKind.REMOVED), ("az93 / cam", ChangeKind.ADDED)}
    assert groups[1].items[0].kind is ChangeKind.ADDED
