"""Tests of the margins block that run prints."""

from tcs.report.limits import Regime
from tcs.report.margins_text import HEADER, MAX_LINES, group_margins, margin_block
from tcs.report.tables import MarginRow


def _row(
    env: str, regime: Regime, node: str, hot: float | None, cold: float | None,
    hot_case: str = "h", cold_case: str = "c",
) -> MarginRow:  # fmt: skip
    """A margins row with the given margins (other cells filled to match)."""
    return MarginRow(
        env, regime, node, None, None, 30.0, hot_case, 0.0, cold_case, -10.0, 40.0,
        cold, hot,
    )  # fmt: skip


def test_block_in_table_order() -> None:
    """One line per environment and regime, smallest margins, cell text, first on a tie."""
    rows = [
        _row("e1", Regime.OPERATING, "a", 5.0, 2.0, "h1", "c1"),
        _row("e1", Regime.OPERATING, "b", 3.0004, 2.0, "h2", "c2"),
        _row("e1", Regime.OPERATING, "c", 9.0, -1.25, "h3", "c3"),
        _row("e1", Regime.SURVIVAL, "a", None, None),
        _row("e2", Regime.OPERATING, "a", -0.0001, None, "h9"),
    ]
    assert margin_block(rows) == [
        HEADER,
        "  e1 operating: hot 3.000 at b (h2), cold -1.250 at c (c3)",
        "  e1 survival: hot none, cold none",
        "  e2 operating: hot 0.000 at a (h9), cold none",
    ]
    tie = [_row("e", Regime.OPERATING, "a", 1.0, 1.0, "x", "y"),
           _row("e", Regime.OPERATING, "b", 1.0, 1.0, "z", "w")]  # fmt: skip
    group = group_margins(tie)[0]
    assert group.hot is tie[0] and group.cold is tie[0]


def test_block_that_does_not_fit() -> None:
    """More groups than lines: tightest first, a last line with the count left out."""
    rows = [_row(f"e{i:02d}", Regime.OPERATING, "a", float(20 - i), 50.0) for i in range(15)]
    rows.append(_row("none", Regime.SURVIVAL, "a", None, None))
    block = margin_block(rows)
    assert len(block) == MAX_LINES and block[0] == HEADER
    assert [line.split()[0] for line in block[1:-1]] == [f"e{i:02d}" for i in range(14, 4, -1)]
    assert block[-1] == "  ... 6 more environment and regime groups in margins.csv"
    assert margin_block([]) == ["margins: margins.csv has no rows"]
