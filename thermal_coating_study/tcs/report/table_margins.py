"""Rows of ``margins.csv`` derived from the rows of ``summary.csv`` (spec 3.4, 6).

A pure function of the summary rows: the run writes the summary, then derives the
margins table from it, so the two tables never disagree.

Non-obvious behaviour:
    - One row per (environment, regime, node). Rows are ordered by environment (first
      seen), then regime (``operating`` before ``survival``), then node (first seen in the
      summary).
    - ``bound_hot_c`` is the highest ``t_max_c`` over every ``bound_hot`` row of the group
      (every hot bound case and its three flux sets); ``bound_cold_c`` the lowest
      ``t_min_c`` over the ``bound_cold`` rows.
    - The peaks and the cases that set them come from the ``orbit`` rows only: the
      criterion is the repeating orbit. ``transient`` rows do not enter. On a tie the
      first row in summary order keeps the peak.
    - The limits are taken from the first bound or orbit row of the group; they are the
      same on every row of one environment, regime and node.
    - ``margin_hot_k = limit_hot_c - peak_max_c`` and ``margin_cold_k = peak_min_c -
      limit_cold_c``; None when a part is missing (no orbit row, or no limit).
    - A group with only transient rows gives no row.

Functions: margin_rows.

Satisfies: spec 3.4, 6 ``margins.csv`` (thermal tool redesign).
"""

from collections.abc import Sequence

from ..inputs.case_schema import CaseKind
from .limits import Regime
from .table_rows import MarginRow, SummaryRow

GroupKey = tuple[str, Regime, str]


def _margin_row(key: GroupKey, group: Sequence[SummaryRow]) -> MarginRow:
    """One margins row from the bound and orbit rows of one group.

    Inputs: key (GroupKey): environment, regime, node; group (Sequence[SummaryRow]):
        non-empty, bound and orbit rows only, in summary order.
    Outputs: MarginRow.
    """
    hot = [row.t_max_c for row in group if row.kind is CaseKind.BOUND_HOT]
    cold = [row.t_min_c for row in group if row.kind is CaseKind.BOUND_COLD]
    orbits = [row for row in group if row.kind is CaseKind.ORBIT]
    peak_max: SummaryRow | None = None
    peak_min: SummaryRow | None = None
    for row in orbits:
        if peak_max is None or row.t_max_c > peak_max.t_max_c:
            peak_max = row
        if peak_min is None or row.t_min_c < peak_min.t_min_c:
            peak_min = row
    limit_cold = group[0].limit_cold_c
    limit_hot = group[0].limit_hot_c
    margin_hot = None
    if limit_hot is not None and peak_max is not None:
        margin_hot = limit_hot - peak_max.t_max_c
    margin_cold = None
    if limit_cold is not None and peak_min is not None:
        margin_cold = peak_min.t_min_c - limit_cold
    return MarginRow(
        environment=key[0],
        regime=key[1],
        node=key[2],
        bound_hot_c=max(hot) if hot else None,
        bound_cold_c=min(cold) if cold else None,
        peak_max_c=None if peak_max is None else peak_max.t_max_c,
        peak_max_case=None if peak_max is None else peak_max.case,
        peak_min_c=None if peak_min is None else peak_min.t_min_c,
        peak_min_case=None if peak_min is None else peak_min.case,
        limit_cold_c=limit_cold,
        limit_hot_c=limit_hot,
        margin_cold_k=margin_cold,
        margin_hot_k=margin_hot,
    )


def margin_rows(summary: Sequence[SummaryRow]) -> list[MarginRow]:
    """The rows of ``margins.csv``.

    Inputs: summary (Sequence[SummaryRow]): the rows of ``summary.csv``, in file order.
    Outputs: list[MarginRow]; see the module docstring for grouping, order and values.
    """
    environments: list[str] = []
    nodes: list[str] = []
    groups: dict[GroupKey, list[SummaryRow]] = {}
    for row in summary:
        if row.environment not in environments:
            environments.append(row.environment)
        if row.node not in nodes:
            nodes.append(row.node)
        if row.kind is CaseKind.TRANSIENT:
            continue
        groups.setdefault((row.environment, row.regime, row.node), []).append(row)
    out: list[MarginRow] = []
    for environment in environments:
        for regime in (Regime.OPERATING, Regime.SURVIVAL):
            for node in nodes:
                key = (environment, regime, node)
                if key in groups:
                    out.append(_margin_row(key, groups[key]))
    return out
