"""The margins block that ``run`` prints: the smallest margins of ``margins.csv`` per
environment and regime (speed-up spec 6).

A pure function of the rows of ``margins.csv`` (``margin_rows``), so the printed values
and the table cannot disagree: every number, node and case is the text of the table
cell (``MarginRow.cells``).

Non-obvious behaviour:
    - One line per (environment, regime) in table order, after a header line; at most
      ``MAX_LINES`` lines in all.
    - Per group, ``hot`` is the smallest ``margin_hot_k`` with its node and
      ``peak_max_case``; ``cold`` the smallest ``margin_cold_k`` with its node and
      ``peak_min_case``. On a tie the first row in table order is shown. A group with no
      margin of a side shows ``none`` for it.
    - When the groups do not fit, the tightest are shown first (by the smaller of the
      two margins; a group with no margin last) and a last line says how many more are
      in ``margins.csv``.
    - No rows at all gives one line that says so.

Classes: GroupMargins. Functions: group_margins, margin_block.

Satisfies: speed-up spec 6 item 1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .table_rows import MarginRow

MAX_LINES = 12
HEADER = "margins, K (smallest per environment and regime, from margins.csv):"
_NODE, _MAX_CASE, _MIN_CASE, _COLD, _HOT = 2, 6, 8, 11, 12


@dataclass(frozen=True, slots=True)
class GroupMargins:
    """The smallest margins of one environment and regime.

    Inputs (fields): environment, regime (str): table words; hot, cold (MarginRow |
        None): the row with the smallest hot (cold) margin, None when no row has one.
    """

    environment: str
    regime: str
    hot: MarginRow | None
    cold: MarginRow | None


def _smaller(best: MarginRow | None, row: MarginRow, value: float | None, hot: bool) -> bool:
    """True when ``row`` with margin ``value`` replaces ``best`` (strictly smaller).

    Inputs: best (MarginRow | None); row (MarginRow); value (float | None): its margin;
        hot (bool): which margin. Outputs: bool.
    """
    if value is None:
        return False
    if best is None:
        return True
    current = best.margin_hot_k if hot else best.margin_cold_k
    return current is not None and value < current


def group_margins(rows: Sequence[MarginRow]) -> list[GroupMargins]:
    """The smallest margins per environment and regime, in table order.

    Inputs: rows (Sequence[MarginRow]): the rows of ``margins.csv``.
    Outputs: list[GroupMargins].
    """
    order: list[tuple[str, str]] = []
    hot: dict[tuple[str, str], MarginRow | None] = {}
    cold: dict[tuple[str, str], MarginRow | None] = {}
    for row in rows:
        cells = row.cells()
        key = (cells[0], cells[1])
        if key not in hot:
            order.append(key)
            hot[key] = None
            cold[key] = None
        if _smaller(hot[key], row, row.margin_hot_k, True):
            hot[key] = row
        if _smaller(cold[key], row, row.margin_cold_k, False):
            cold[key] = row
    return [GroupMargins(key[0], key[1], hot[key], cold[key]) for key in order]


def _side(word: str, row: MarginRow | None, hot: bool) -> str:
    """``<word> <margin> at <node> (<case>)`` or ``<word> none``.

    Inputs: word (str); row (MarginRow | None); hot (bool): which margin. Outputs: str.
    """
    if row is None:
        return f"{word} none"
    cells = row.cells()
    value, case = (cells[_HOT], cells[_MAX_CASE]) if hot else (cells[_COLD], cells[_MIN_CASE])
    return f"{word} {value} at {cells[_NODE]} ({case})"


def _tightness(group: GroupMargins) -> float:
    """The smaller of the two margins of a group; +inf when it has none.

    Inputs: group (GroupMargins). Outputs: float, K.
    """
    values = [
        v
        for v in (
            None if group.hot is None else group.hot.margin_hot_k,
            None if group.cold is None else group.cold.margin_cold_k,
        )
        if v is not None and not math.isnan(v)
    ]
    return min(values) if values else math.inf


def margin_block(rows: Sequence[MarginRow], max_lines: int = MAX_LINES) -> list[str]:
    """The lines ``run`` prints (module notes).

    Inputs: rows (Sequence[MarginRow]): the rows of ``margins.csv``; max_lines (int): at
        least 3; ``run`` relies on the default ``MAX_LINES``.
    Outputs: list[str]: at most ``max_lines`` lines, without line ends.
    """
    groups = group_margins(rows)
    if not groups:
        return ["margins: margins.csv has no rows"]
    shown = groups
    more = 0
    if 1 + len(groups) > max_lines:
        keep = max_lines - 2
        shown = sorted(groups, key=_tightness)[:keep]
        more = len(groups) - keep
    lines = [HEADER]
    for g in shown:
        sides = f"{_side('hot', g.hot, True)}, {_side('cold', g.cold, False)}"
        lines.append(f"  {g.environment} {g.regime}: {sides}")
    if more:
        lines.append(f"  ... {more} more environment and regime groups in margins.csv")
    return lines
