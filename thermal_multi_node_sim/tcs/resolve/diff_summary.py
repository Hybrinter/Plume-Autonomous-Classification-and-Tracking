"""``diff`` step 3: the ``summary.csv`` of two runs of one case file (spec 5.6, 6).

Rows are matched by (environment, case, flux set, node). A bound case has one row per flux
set and node, so its three flux sets are three rows. One group per environment, case and
flux set (titled ``<environment> / <case> / <flux set>``), in the order of run ``a`` then
the groups only in run ``b``; inside a group one item per node.

Compared fields: ``t_max_c``, ``t_min_c``, ``t_mean_c``, ``t_orbit_mean_c``,
``margin_cold_k``, ``margin_hot_k`` (``TEMPERATURE_FIELDS``), ``settle_orbit`` and
``settle_time_h``.

Non-obvious behaviour:
    - Temperatures and margins are compared on an absolute floor only: a change is
      reported when ``|b - a| >= SUMMARY_FLOOR_K`` (0.1 K). A percentage of a temperature
      in deg C has no meaning. Values are written in deg C (temperatures) and K (margins
      and differences).
    - ``settle_orbit`` and ``settle_time_h`` are reported whenever they differ: the orbit
      is a count, and the time follows from it.
    - A value present on one side only (a margin where only one graph has a limit, a
      settle orbit where only one run settled) is always reported.
    - A row on one side only is ADDED or REMOVED with its peaks on one line.

Functions: compare_summaries.

Satisfies: spec 5.6 (``diff``: results), 6 (``summary.csv``).
"""

from collections.abc import Sequence

from ..report.tables import SummaryRow
from .diff import ABSENT, ChangeKind, FieldChange, Group, ItemChange

SUMMARY_FLOOR_K: float = 0.1
TEMPERATURE_FIELDS: tuple[str, ...] = (
    "t_max_c",
    "t_min_c",
    "t_mean_c",
    "t_orbit_mean_c",
    "margin_cold_k",
    "margin_hot_k",
)

type RowKey = tuple[str, str, str, str]


def _value(value: float | None, unit: str) -> str:
    """A temperature or margin to 0.001 with unit, or "(absent)". Outputs: str."""
    return ABSENT if value is None else f"{value:.3f} {unit}"


def _temp(name: str, a: float | None, b: float | None, unit: str) -> FieldChange | None:
    """One temperature or margin change.

    Inputs: name (str); a, b (float | None); unit (str): ``C`` or ``K``.
    Outputs: FieldChange | None: None when both are absent or the move is below the floor.
    """
    if a is None and b is None:
        return None
    if a is not None and b is not None and abs(b - a) < SUMMARY_FLOOR_K:
        return None
    delta = f"{b - a:+.3f} K" if a is not None and b is not None else ""
    return FieldChange(name, _value(a, unit), _value(b, unit), delta)


def _settle_orbit(a: int | None, b: int | None) -> FieldChange | None:
    """Change of the settle orbit, whenever it differs. Outputs: FieldChange | None."""
    if a == b:
        return None
    sa = ABSENT if a is None else str(a)
    sb = ABSENT if b is None else str(b)
    delta = f"{b - a:+d}" if a is not None and b is not None else ""
    return FieldChange("settle_orbit", sa, sb, delta)


def _settle_time(a: float | None, b: float | None) -> FieldChange | None:
    """Change of the settle time (h), whenever it differs. Outputs: FieldChange | None."""
    if a == b:
        return None
    sa = ABSENT if a is None else f"{a:.3f} h"
    sb = ABSENT if b is None else f"{b:.3f} h"
    delta = f"{b - a:+.3f} h" if a is not None and b is not None else ""
    return FieldChange("settle_time_h", sa, sb, delta)


def _temperatures(row: SummaryRow) -> tuple[float | None, ...]:
    """Values of ``TEMPERATURE_FIELDS`` of a row, in that order. Outputs: tuple."""
    return (
        row.t_max_c,
        row.t_min_c,
        row.t_mean_c,
        row.t_orbit_mean_c,
        row.margin_cold_k,
        row.margin_hot_k,
    )


def _changes(a: SummaryRow, b: SummaryRow) -> tuple[FieldChange, ...]:
    """Field changes of two matched summary rows. Outputs: tuple[FieldChange, ...]."""
    values = zip(TEMPERATURE_FIELDS, _temperatures(a), _temperatures(b), strict=True)
    found = [_temp(name, va, vb, "K" if name.endswith("_k") else "C") for name, va, vb in values]
    found += [_settle_orbit(a.settle_orbit, b.settle_orbit)]
    found += [_settle_time(a.settle_time_h, b.settle_time_h)]
    return tuple(f for f in found if f is not None)


def _detail(row: SummaryRow) -> str:
    """One-line values of an added or removed row. Outputs: str."""
    return f"t_max_c {row.t_max_c:.3f} C, t_min_c {row.t_min_c:.3f} C"


def _key(row: SummaryRow) -> RowKey:
    """Matching key of a row: (environment, case, flux set, node). Outputs: RowKey."""
    return (row.environment, row.case, row.flux, row.node)


def _group_name(key: RowKey) -> str:
    """Group title of a key: ``<environment> / <case> / <flux set>``. Outputs: str."""
    return f"{key[0]} / {key[1]} / {key[2]}"


def compare_summaries(
    rows_a: Sequence[SummaryRow], rows_b: Sequence[SummaryRow]
) -> tuple[Group, ...]:
    """Compare the summaries of two runs.

    Inputs: rows_a, rows_b (Sequence[SummaryRow]): ``read_summary`` of each run.
    Outputs: tuple[Group, ...]: one group per environment, case and flux set (module
        docstring), every group present (empty when nothing moved).
    """
    by_a = {_key(r): r for r in rows_a}
    by_b = {_key(r): r for r in rows_b}
    keys: list[RowKey] = list(by_a) + [k for k in by_b if k not in by_a]
    groups: dict[str, list[ItemChange]] = {}
    for key in keys:
        items = groups.setdefault(_group_name(key), [])
        name = key[3]
        if key not in by_b:
            items.append(ItemChange(ChangeKind.REMOVED, name, (), _detail(by_a[key])))
        elif key not in by_a:
            items.append(ItemChange(ChangeKind.ADDED, name, (), _detail(by_b[key])))
        else:
            fields = _changes(by_a[key], by_b[key])
            if fields:
                items.append(ItemChange(ChangeKind.CHANGED, name, fields, ""))
    return tuple(Group(title, tuple(items)) for title, items in groups.items())
