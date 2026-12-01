"""``diff`` step 3: the ``summary.csv`` of two runs (spec 5.12 "Separate and comparable",
5.13).

Rows are matched by (environment, life, case, coating, node). One group per environment,
life and case (titled ``<environment> / <life> / <case>``), in the order of run ``a``
then the groups only in run ``b``; inside a group one item per ``<coating> / <node>``.

Compared fields: ``t_max_c`` (highest maximum) with its point ``at_max``, ``t_min_c``
(lowest minimum) with ``at_min``, ``t_steady_max_c``, ``t_steady_min_c``,
``margin_cold_k``, ``margin_hot_k``.

Non-obvious behaviour:
    - Temperatures and margins are compared on an absolute floor only: a change is
      reported when ``|b - a| >= SUMMARY_FLOOR_K`` (0.1 K). A percentage of a temperature
      in deg C has no meaning. Values are written in deg C (temperatures) and K (margins
      and differences).
    - A point name (``at_max``, ``at_min``) is reported only together with a reported
      change of its temperature; alone it can switch between two points of nearly the
      same value.
    - A value present on one side only (an empty steady value, a margin where only one
      graph has a limit) is always reported.

Functions: compare_summaries.

Satisfies: spec 5.12, 5.13 (``diff``: summaries).
"""

from collections.abc import Sequence

from ..report.tables import SummaryRow
from .diff import ABSENT, ChangeKind, FieldChange, Group, ItemChange

SUMMARY_FLOOR_K: float = 0.1

type RowKey = tuple[str, str, str, str, str]


def _value(value: float | None, unit: str) -> str:
    """A temperature or margin to 0.001 with unit, or "(absent)". Outputs: str."""
    return ABSENT if value is None else f"{value:.3f} {unit}"


def _temp(
    name: str, a: float | None, b: float | None, unit: str, points: tuple[str, str] | None
) -> FieldChange | None:
    """One temperature or margin change.

    Inputs: name (str); a, b (float | None); unit (str): ``C`` or ``K``; points
        (tuple[str, str] | None): the point names of ``a`` and ``b``, written next to the
        values when given. Outputs: FieldChange | None.
    """
    if a is None and b is None:
        return None
    if a is not None and b is not None and abs(b - a) < SUMMARY_FLOOR_K:
        return None
    sa, sb = _value(a, unit), _value(b, unit)
    if points is not None:
        sa, sb = f"{sa} at {points[0]}", f"{sb} at {points[1]}"
    delta = f"{b - a:+.3f} K" if a is not None and b is not None else ""
    return FieldChange(name, sa, sb, delta)


def _changes(a: SummaryRow, b: SummaryRow) -> tuple[FieldChange, ...]:
    """Field changes of two matched summary rows. Outputs: tuple[FieldChange, ...]."""
    found = [
        _temp("t_max_c", a.t_max_c, b.t_max_c, "C", (a.at_max, b.at_max)),
        _temp("t_min_c", a.t_min_c, b.t_min_c, "C", (a.at_min, b.at_min)),
        _temp("t_steady_max_c", a.t_steady_max_c, b.t_steady_max_c, "C", None),
        _temp("t_steady_min_c", a.t_steady_min_c, b.t_steady_min_c, "C", None),
        _temp("margin_cold_k", a.margin_cold_k, b.margin_cold_k, "K", None),
        _temp("margin_hot_k", a.margin_hot_k, b.margin_hot_k, "K", None),
    ]
    return tuple(f for f in found if f is not None)


def _detail(row: SummaryRow) -> str:
    """One-line values of an added or removed row. Outputs: str."""
    return (
        f"t_max_c {row.t_max_c:.3f} C at {row.at_max}, t_min_c {row.t_min_c:.3f} C at {row.at_min}"
    )


def _key(row: SummaryRow) -> RowKey:
    """Matching key of a row. Outputs: RowKey."""
    return (row.environment, row.life, row.case, row.coating, row.node)


def _group_name(key: RowKey) -> str:
    """Group title of a key: ``<environment> / <life> / <case>``. Outputs: str."""
    return f"{key[0]} / {key[1]} / {key[2]}"


def compare_summaries(
    rows_a: Sequence[SummaryRow], rows_b: Sequence[SummaryRow]
) -> tuple[Group, ...]:
    """Compare the summaries of two runs.

    Inputs: rows_a, rows_b (Sequence[SummaryRow]): ``read_summary`` of each run.
    Outputs: tuple[Group, ...]: one group per environment, life and case (module
        docstring), every group present (empty when nothing moved).
    """
    by_a = {_key(r): r for r in rows_a}
    by_b = {_key(r): r for r in rows_b}
    keys: list[RowKey] = list(by_a) + [k for k in by_b if k not in by_a]
    groups: dict[str, list[ItemChange]] = {}
    for key in keys:
        items = groups.setdefault(_group_name(key), [])
        name = f"{key[3]} / {key[4]}"
        if key not in by_b:
            items.append(ItemChange(ChangeKind.REMOVED, name, (), _detail(by_a[key])))
        elif key not in by_a:
            items.append(ItemChange(ChangeKind.ADDED, name, (), _detail(by_b[key])))
        else:
            fields = _changes(by_a[key], by_b[key])
            if fields:
                items.append(ItemChange(ChangeKind.CHANGED, name, fields, ""))
    return tuple(Group(title, tuple(items)) for title, items in groups.items())
