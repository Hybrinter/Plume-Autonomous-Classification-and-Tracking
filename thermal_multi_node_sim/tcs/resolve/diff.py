"""Shared parts of ``diff`` (spec 5.6): the change records, the comparison rule for numbers,
the JSON access helpers and the Markdown report.

A report is a tuple of ``Section`` (records; resolved graphs; summaries), each a tuple of
``Group`` (one kind of object, for example ``nodes``), each a tuple of ``ItemChange``
(one object added, removed or changed), each changed object with its ``FieldChange`` rows
(both values and, for numbers, the difference with unit and in percent).

Non-obvious behaviour:
    - The "2 percent" rule (``moved``): a number moved when ``|b - a| > 0.02 |a|`` AND
      ``|b - a| > floor``. The percentage is of the value of graph ``a`` (the parent). The
      absolute floor of each quantity (``Tolerance``) decides near zero: a value that goes
      from 0 to below its floor is not reported; a value that goes from 0 to above its floor
      is. The floors are listed in the report header (``tolerance_lines``).
    - A quantity whose ``Tolerance`` is not ``relative`` (a temperature in deg C, where a
      percentage has no meaning) is compared on its absolute floor only, and its
      difference is written without a percentage.
    - In ``sees`` and radiation links a target or link that a resolved graph does not list
      counts as 0 (the resolved graph leaves out view factors below 0.001 and links that
      carry nothing); its side is written "(not listed)".
    - Values are formatted with 6 significant digits; JSON values of records are written
      as in the file (``json.dumps``, ASCII).
    - The order of items is file order: the order of graph ``a``, then the items only in
      ``b`` in the order of ``b`` (``ordered_union``).
    - The report has no time stamp and no absolute path, so the same inputs give the same
      bytes.

Classes: ChangeKind, FieldChange, ItemChange, Group, Section, Tolerance.
Functions: as_obj, as_list, as_num, as_str, show_json, ordered_union, moved, fmt_value,
tol_moved, number_change, item_changes_count, render_report, tolerance_lines.

Satisfies: spec 5.6 (``diff``).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from ..inputs.load_json import Json

REL_TOL: float = 0.02
NOT_LISTED: str = "(not listed)"
ABSENT: str = "(absent)"


class ChangeKind(Enum):
    """What happened to one object between graph ``a`` and graph ``b``."""

    ADDED = "ADDED"
    REMOVED = "REMOVED"
    CHANGED = "CHANGED"


@dataclass(slots=True, frozen=True)
class FieldChange:
    """One field that differs.

    Inputs: name (str): field path, for example ``mass[camera].mass_kg``; a, b (str): the
        formatted values of graph ``a`` and ``b``; delta (str): ``b - a`` with unit and
        percent for numbers, empty otherwise.
    """

    name: str
    a: str
    b: str
    delta: str


@dataclass(slots=True, frozen=True)
class ItemChange:
    """One object added, removed or changed.

    Inputs: kind (ChangeKind); item (str): the object name; fields (tuple[FieldChange,
        ...]): the differing fields (CHANGED) or empty; detail (str): the record of an
        added or removed object on one line, empty for CHANGED.
    """

    kind: ChangeKind
    item: str
    fields: tuple[FieldChange, ...]
    detail: str


@dataclass(slots=True, frozen=True)
class Group:
    """The changes of one kind of object. Inputs: title (str); items (tuple[ItemChange])."""

    title: str
    items: tuple[ItemChange, ...]


@dataclass(slots=True, frozen=True)
class Section:
    """One comparison of the report.

    Inputs: title (str); notes (tuple[str, ...]): lines printed under the title (what was
        compared, what was skipped and why); groups (tuple[Group, ...]).
    """

    title: str
    notes: tuple[str, ...]
    groups: tuple[Group, ...]


@dataclass(slots=True, frozen=True)
class Tolerance:
    """Unit and absolute floor of one quantity of the resolved graph.

    Inputs: label (str): name in the report header; unit (str): appended to values
        (empty for a dimensionless share); floor (float): absolute floor in that unit;
        relative (bool): the 2 percent rule applies as well (default); False compares on
        the floor only.
    """

    label: str
    unit: str
    floor: float
    relative: bool = True


def as_obj(value: Json) -> dict[str, Json]:
    """A JSON object, or an empty one. Inputs: value (Json). Outputs: dict[str, Json]."""
    return value if isinstance(value, dict) else {}


def as_list(value: Json) -> list[Json]:
    """A JSON array, or an empty one. Inputs: value (Json). Outputs: list[Json]."""
    return value if isinstance(value, list) else []


def as_num(value: Json) -> float | None:
    """A JSON number as float (booleans are not numbers). Inputs: value (Json).
    Outputs: float | None.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def as_str(value: Json) -> str | None:
    """A JSON string. Inputs: value (Json). Outputs: str | None."""
    return value if isinstance(value, str) else None


def show_json(value: Json) -> str:
    """A JSON value on one line, ASCII. Inputs: value (Json). Outputs: str."""
    return json.dumps(value, ensure_ascii=True)


def ordered_union(keys_a: Sequence[str], keys_b: Sequence[str]) -> list[str]:
    """Keys of ``a`` in order, then the keys only in ``b`` in order.

    Inputs: keys_a, keys_b (Sequence[str]). Outputs: list[str] without repeats.
    """
    out = list(dict.fromkeys(keys_a))
    seen = set(out)
    out += [k for k in dict.fromkeys(keys_b) if k not in seen]
    return out


def moved(a: float, b: float, floor: float) -> bool:
    """The 2 percent rule with an absolute floor.

    Inputs: a, b (float): values of graph ``a`` and ``b``; floor (float): absolute floor.
    Outputs: bool: ``|b - a| > 0.02 |a|`` and ``|b - a| > floor``.
    Notes: with ``a = 0`` only the floor decides.
    """
    change = abs(b - a)
    return change > REL_TOL * abs(a) and change > floor


def tol_moved(a: float, b: float, tol: Tolerance) -> bool:
    """Whether a number moved under its tolerance.

    Inputs: a, b (float); tol (Tolerance). Outputs: bool: ``moved`` for a relative
    tolerance, ``|b - a| > floor`` otherwise.
    """
    if tol.relative:
        return moved(a, b, tol.floor)
    return abs(b - a) > tol.floor


def fmt_value(value: float, unit: str) -> str:
    """A number with 6 significant digits and its unit. Inputs: value; unit (str).
    Outputs: str.
    """
    text = f"{value:.6g}"
    return f"{text} {unit}" if unit else text


def _delta(a: float, b: float, unit: str, percent: bool) -> str:
    """``b - a`` with unit, and in percent of ``a`` when ``percent`` and ``a`` is not 0.

    Inputs: a, b (float); unit (str); percent (bool). Outputs: str.
    """
    change = b - a
    text = f"{change:+.6g}" + (f" {unit}" if unit else "")
    if percent and a != 0.0:
        text += f", {100.0 * change / abs(a):+.1f} %"
    return text


def number_change(
    name: str, a: float | None, b: float | None, tol: Tolerance, absent_is_zero: bool
) -> FieldChange | None:
    """Compare one number of two resolved graphs.

    Inputs: name (str): field path; a, b (float | None): the values, None when absent;
        tol (Tolerance); absent_is_zero (bool): an absent value counts as 0 (``sees``,
        radiation links). Outputs: FieldChange | None: None when the value did not move.
    Notes: without ``absent_is_zero`` a value present on one side only is always reported.
    """
    if a is None and b is None:
        return None
    if absent_is_zero:
        va, vb = a if a is not None else 0.0, b if b is not None else 0.0
        if not tol_moved(va, vb, tol):
            return None
        sa = fmt_value(va, tol.unit) if a is not None else NOT_LISTED
        sb = fmt_value(vb, tol.unit) if b is not None else NOT_LISTED
        return FieldChange(name, sa, sb, _delta(va, vb, tol.unit, tol.relative))
    if a is None or b is None:
        sa = fmt_value(a, tol.unit) if a is not None else ABSENT
        sb = fmt_value(b, tol.unit) if b is not None else ABSENT
        return FieldChange(name, sa, sb, "")
    if not tol_moved(a, b, tol):
        return None
    sa, sb = fmt_value(a, tol.unit), fmt_value(b, tol.unit)
    return FieldChange(name, sa, sb, _delta(a, b, tol.unit, tol.relative))


def item_changes_count(items: Sequence[ItemChange]) -> str:
    """Counts of one group, for its heading. Inputs: items. Outputs: str."""
    n_add = sum(1 for i in items if i.kind is ChangeKind.ADDED)
    n_rem = sum(1 for i in items if i.kind is ChangeKind.REMOVED)
    n_chg = sum(1 for i in items if i.kind is ChangeKind.CHANGED)
    return f"{n_chg} changed, {n_add} added, {n_rem} removed"


def tolerance_lines(tols: Sequence[Tolerance]) -> list[str]:
    """Header lines that state the comparison rule of the resolved graphs.

    Inputs: tols (Sequence[Tolerance]). Outputs: list[str].
    """
    floors = ", ".join(f"{t.label} {fmt_value(t.floor, t.unit)}" for t in tols)
    absolute = [t.label for t in tols if not t.relative]
    lines = [
        "Rule: a number is reported when |b - a| > 2 % of |a| and |b - a| > its absolute "
        "floor; the percentage is of the value of graph a.",
        f"Absolute floors: {floors}.",
    ]
    if absolute:
        lines.append(f"Compared on the absolute floor only: {', '.join(absolute)}.")
    return lines + [
        f"A view factor or link that a resolved graph does not list counts as 0 and is "
        f"written {NOT_LISTED}.",
    ]


def _item_lines(item: ItemChange) -> list[str]:
    """Markdown lines of one item. Inputs: item (ItemChange). Outputs: list[str]."""
    if item.kind is not ChangeKind.CHANGED:
        head = f"- {item.kind.value} `{item.item}`"
        return [f"{head}: {item.detail}" if item.detail else head]
    lines = [f"- {item.kind.value} `{item.item}`"]
    for f in item.fields:
        tail = f"  ({f.delta})" if f.delta else ""
        lines.append(f"  - `{f.name}`: {f.a} -> {f.b}{tail}")
    return lines


def render_report(title: str, header: Sequence[str], sections: Sequence[Section]) -> str:
    """The report as Markdown (ASCII, ``\\n`` line ends, final line end).

    Inputs: title (str); header (Sequence[str]): bullet lines under the title; sections
        (Sequence[Section]). Outputs: str.
    Notes: a group without items is written as one line "<title>: no change" so that the
        reader sees that it was compared.
    """
    lines = [f"# {title}", ""]
    lines += [f"- {h}" for h in header]
    lines.append("")
    for number, section in enumerate(sections, start=1):
        if lines[-1]:
            lines.append("")
        lines += [f"## {number}. {section.title}", ""]
        lines += section.notes
        if section.notes:
            lines.append("")
        for group in section.groups:
            if not group.items:
                lines.append(f"{group.title}: no change")
                lines.append("")
                continue
            lines += [f"### {group.title} ({item_changes_count(group.items)})", ""]
            for item in group.items:
                lines += _item_lines(item)
            lines.append("")
    while lines and not lines[-1]:
        lines.pop()
    text = "\n".join(lines) + "\n"
    return text.encode("ascii", errors="replace").decode("ascii")
