"""Rows of ``summary.csv`` built from the rows of the case tables (spec 5.12, notes R25).

Non-obvious behaviour:
    - One summary row per (environment, life, case, coating, node), in the order the
      combination first appears in the input rows, so the summary keeps the order the
      case tables were written in.
    - ``t_max_c`` / ``at_max``: the highest ``t_max_c`` over every point and branch and
      the point where it occurs; ties keep the first row. ``t_min_c`` / ``at_min``
      likewise. ``t_steady_max_c`` / ``t_steady_min_c``: extremes of ``t_steady_c``
      (None when no row has one, as for a transient).
    - ``limit_hot_c`` comes from the row that holds the maximum and ``limit_cold_c``
      from the row that holds the minimum; within a case they are the same on every
      row. Margins are recomputed from the extremes: ``t_min_c - limit_cold_c`` and
      ``limit_hot_c - t_max_c``.
    - ``max_rate_c_per_min``, ``q_mount_mean_w`` and ``q_mount_max_w`` are the largest
      values over the case's rows (None when every row is empty).

Satisfies: spec 5.12 ``summary.csv``, notes R25 (thermal tool redesign).
"""

from collections.abc import Sequence

from .table_rows import CaseRow, SummaryRow

GroupKey = tuple[str, str, str, str, str]


def _largest(values: Sequence[float | None]) -> float | None:
    """Largest value that is not None. Inputs: values. Outputs: float | None."""
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _smallest(values: Sequence[float | None]) -> float | None:
    """Smallest value that is not None. Inputs: values. Outputs: float | None."""
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _summarise(group: Sequence[CaseRow]) -> SummaryRow:
    """One summary row from the rows of one group.

    Inputs: group (Sequence[CaseRow]): non-empty, one environment, life, case, coating
        and node. Outputs: SummaryRow.
    """
    hot = group[0]
    cold = group[0]
    for row in group[1:]:
        if row.t_max_c > hot.t_max_c:
            hot = row
        if row.t_min_c < cold.t_min_c:
            cold = row
    limit_cold = cold.limit_cold_c
    limit_hot = hot.limit_hot_c
    return SummaryRow(
        environment=hot.environment,
        life=hot.life,
        case=hot.case,
        coating=hot.coating,
        node=hot.node,
        t_max_c=hot.t_max_c,
        at_max=hot.point,
        t_min_c=cold.t_min_c,
        at_min=cold.point,
        t_steady_max_c=_largest([row.t_steady_c for row in group]),
        t_steady_min_c=_smallest([row.t_steady_c for row in group]),
        max_rate_c_per_min=_largest([row.max_rate_c_per_min for row in group]),
        limit_cold_c=limit_cold,
        limit_hot_c=limit_hot,
        margin_cold_k=None if limit_cold is None else cold.t_min_c - limit_cold,
        margin_hot_k=None if limit_hot is None else limit_hot - hot.t_max_c,
        q_mount_mean_w=_largest([row.q_mount_mean_w for row in group]),
        q_mount_max_w=_largest([row.q_mount_max_w for row in group]),
    )


def summary_rows(rows: Sequence[CaseRow]) -> list[SummaryRow]:
    """Summary rows of any number of case rows (several cases, environments, lives).

    Inputs: rows (Sequence[CaseRow]). Outputs: list[SummaryRow]; see the module docstring.
    """
    groups: dict[GroupKey, list[CaseRow]] = {}
    for row in rows:
        key = (row.environment, row.life, row.case, row.coating, row.node)
        groups.setdefault(key, []).append(row)
    return [_summarise(group) for group in groups.values()]
