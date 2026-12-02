"""``diff`` step 1: the records of two graph files (spec 5.6).

The files are compared as written (parsed JSON), not as loaded, so a change shows with
the key and value of the file (the unit is in the key) and nothing the loader derives
hides it.

Groups, in this order: ``graph`` (every top-level key that is not one of the sections
below, ``totals`` included), ``materials``, ``finishes``, ``poses``, ``power`` (by
``node``), ``mount``, ``nodes`` (without ``mass``, ``limits`` and ``surfaces``),
``limits`` (by node), ``mass items``, ``surfaces``, ``conductors`` (without ``parts``),
``conductor parts``.

Non-obvious behaviour:
    - Mass items and conductor parts have no id. They are named
      ``<node or conductor>/<what>``; a ``what`` that occurs more than once in one list
      gets ``#2``, ``#3`` for its later occurrences, and an item without ``what`` is
      ``#<position from 1>``. Renaming ``what`` therefore shows as one item removed and one
      added.
    - Surfaces are keyed by their id over the whole graph (ids are unique); the owning
      node is the field ``node``, so a surface moved to another node is one change. Every
      surface names a finish, so a new finish on a surface is a change of ``finish``.
    - A finish has an absorptance per life (``absorptance.bol``, ``absorptance.eol``) or
      one for both (``absorptance``), an emittance and an optional ``min_temp_c``. A
      finish whose absorptance turns from one number into a map shows ``absorptance`` as
      removed and the two life keys as added (each field with ``(absent)`` on one side).
    - Nested objects are flattened to dotted paths (``w.imaging``, ``footprint.x_m``);
      arrays of numbers or strings compare whole; arrays of objects by position
      (``[0].x``).
    - Numbers compare by value (``1`` equals ``1.0``); a boolean never equals a number.
    - Added and removed items carry their record on one line (``detail``).

Functions: compare_records, flatten, list_keys.

Satisfies: spec 5.6 (``diff``: records), 4.3 (finishes).
"""

from collections.abc import Sequence

from ..inputs.load_json import Json
from .diff import (
    ABSENT,
    ChangeKind,
    FieldChange,
    Group,
    ItemChange,
    as_list,
    as_num,
    as_obj,
    as_str,
    ordered_union,
    show_json,
)

_SECTIONS: tuple[str, ...] = (
    "materials",
    "finishes",
    "poses",
    "power",
    "mount",
    "nodes",
    "conductors",
)
_NODE_SUB: tuple[str, ...] = ("mass", "limits", "surfaces")


def flatten(value: Json, prefix: str, out: dict[str, Json]) -> None:
    """Flatten a JSON value into dotted paths.

    Inputs: value (Json); prefix (str): path so far ("" at the top); out (dict[str, Json]):
        filled in place, path -> scalar or array of scalars. Outputs: None.
    Notes: an array that holds an object is flattened item by item (``[i]``); any other
        array is kept whole as one value. An empty object gives no path.
    """
    if isinstance(value, dict):
        for key, sub in value.items():
            flatten(sub, f"{prefix}.{key}" if prefix else key, out)
        return
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        for index, sub in enumerate(value):
            flatten(sub, f"{prefix}[{index}]", out)
        return
    out[prefix] = value


def _same(a: Json, b: Json) -> bool:
    """Equality of two flattened values; numbers by value, booleans apart. Outputs: bool."""
    na, nb = as_num(a), as_num(b)
    if na is not None and nb is not None:
        return na == nb
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _field_changes(rec_a: dict[str, Json], rec_b: dict[str, Json]) -> tuple[FieldChange, ...]:
    """Field-by-field changes of two records (already without sub-lists).

    Inputs: rec_a, rec_b (dict[str, Json]). Outputs: tuple[FieldChange, ...] in file order.
    """
    flat_a: dict[str, Json] = {}
    flat_b: dict[str, Json] = {}
    flatten(rec_a, "", flat_a)
    flatten(rec_b, "", flat_b)
    out: list[FieldChange] = []
    for key in ordered_union(list(flat_a), list(flat_b)):
        in_a, in_b = key in flat_a, key in flat_b
        if in_a and in_b and _same(flat_a[key], flat_b[key]):
            continue
        sa = show_json(flat_a[key]) if in_a else ABSENT
        sb = show_json(flat_b[key]) if in_b else ABSENT
        out.append(FieldChange(key, sa, sb, _num_delta(flat_a.get(key), flat_b.get(key))))
    return tuple(out)


def _num_delta(a: Json, b: Json) -> str:
    """``b - a`` of two numbers in the unit of the key, empty otherwise. Outputs: str."""
    na, nb = as_num(a), as_num(b)
    if na is None or nb is None:
        return ""
    text = f"{nb - na:+.6g}"
    return text + (f", {100.0 * (nb - na) / abs(na):+.1f} %" if na != 0.0 else "")


def _compare_keyed(
    recs_a: dict[str, dict[str, Json]], recs_b: dict[str, dict[str, Json]]
) -> tuple[ItemChange, ...]:
    """Compare two keyed record sets.

    Inputs: recs_a, recs_b (dict[str, dict[str, Json]]): name -> record, in file order.
    Outputs: tuple[ItemChange, ...] in file order.
    """
    out: list[ItemChange] = []
    for key in ordered_union(list(recs_a), list(recs_b)):
        if key not in recs_b:
            out.append(ItemChange(ChangeKind.REMOVED, key, (), show_json(recs_a[key])))
        elif key not in recs_a:
            out.append(ItemChange(ChangeKind.ADDED, key, (), show_json(recs_b[key])))
        else:
            fields = _field_changes(recs_a[key], recs_b[key])
            if fields:
                out.append(ItemChange(ChangeKind.CHANGED, key, fields, ""))
    return tuple(out)


def _without(record: dict[str, Json], keys: Sequence[str]) -> dict[str, Json]:
    """A record without some keys. Inputs: record; keys. Outputs: dict[str, Json]."""
    return {k: v for k, v in record.items() if k not in keys}


def list_keys(items: Sequence[dict[str, Json]], owner: str) -> list[str]:
    """Names of id-less list items (mass items, conductor parts).

    Inputs: items (Sequence[dict[str, Json]]); owner (str): node or conductor id.
    Outputs: list[str]: ``<owner>/<what>``, ``#k`` for the k-th repeat of a ``what``,
        ``<owner>/#<position>`` without ``what``.
    """
    seen: dict[str, int] = {}
    out: list[str] = []
    for position, item in enumerate(items, start=1):
        what = as_str(item.get("what"))
        if what is None:
            out.append(f"{owner}/#{position}")
            continue
        seen[what] = seen.get(what, 0) + 1
        out.append(f"{owner}/{what}" + (f"#{seen[what]}" if seen[what] > 1 else ""))
    return out


def _by_id(records: list[Json], key: str) -> dict[str, dict[str, Json]]:
    """Records of a JSON array by a string key; records without it by position.

    Inputs: records (list[Json]); key (str). Outputs: dict[str, dict[str, Json]].
    """
    out: dict[str, dict[str, Json]] = {}
    for position, value in enumerate(records, start=1):
        rec = as_obj(value)
        name = as_str(rec.get(key)) or f"#{position}"
        out[name] = rec
    return out


def _of_dict(value: Json) -> dict[str, dict[str, Json]]:
    """Records of a JSON object keyed by id (materials, finishes, poses). Outputs: dict."""
    return {k: as_obj(v) for k, v in as_obj(value).items()}


def _sub_items(
    owners: dict[str, dict[str, Json]], key: str, keyed_by: str | None
) -> dict[str, dict[str, Json]]:
    """Sub-records of every owner (mass items, parts, limits, surfaces).

    Inputs: owners (dict[str, dict[str, Json]]): node or conductor records by id; key
        (str): the sub-list or sub-object key; keyed_by (str | None): ``id`` for surfaces,
        None for id-less items (``list_keys``); for ``limits`` the item is the owner id.
    Outputs: dict[str, dict[str, Json]].
    Notes: a surface record gets the field ``node`` (its owner) first.
    """
    out: dict[str, dict[str, Json]] = {}
    for owner, rec in owners.items():
        sub = rec.get(key)
        if isinstance(sub, dict):
            out[owner] = sub
            continue
        items = [as_obj(v) for v in as_list(sub)]
        if keyed_by is None:
            out.update(zip(list_keys(items, owner), items, strict=True))
            continue
        for position, item in enumerate(items, start=1):
            name = as_str(item.get(keyed_by)) or f"{owner}/#{position}"
            out[name] = {"node": owner, **_without(item, (keyed_by,))}
    return out


def compare_records(graph_a: Json, graph_b: Json) -> tuple[Group, ...]:
    """Compare the records of two graph files.

    Inputs: graph_a, graph_b (Json): the parsed files. Outputs: tuple[Group, ...] in the
        order of the module docstring, every group present (empty when nothing changed).
    """
    a, b = as_obj(graph_a), as_obj(graph_b)
    top_a = {"graph": _without(a, _SECTIONS)}
    top_b = {"graph": _without(b, _SECTIONS)}
    nodes_a = _by_id(as_list(a.get("nodes")), "id")
    nodes_b = _by_id(as_list(b.get("nodes")), "id")
    cond_a = _by_id(as_list(a.get("conductors")), "id")
    cond_b = _by_id(as_list(b.get("conductors")), "id")
    groups = [
        Group("graph", _compare_keyed(top_a, top_b)),
        Group(
            "materials", _compare_keyed(_of_dict(a.get("materials")), _of_dict(b.get("materials")))
        ),
        Group("finishes", _compare_keyed(_of_dict(a.get("finishes")), _of_dict(b.get("finishes")))),
        Group("poses", _compare_keyed(_of_dict(a.get("poses")), _of_dict(b.get("poses")))),
        Group(
            "power",
            _compare_keyed(
                _by_id(as_list(a.get("power")), "node"), _by_id(as_list(b.get("power")), "node")
            ),
        ),
        Group(
            "mount",
            _compare_keyed({"mount": as_obj(a.get("mount"))}, {"mount": as_obj(b.get("mount"))}),
        ),
        Group(
            "nodes",
            _compare_keyed(
                {k: _without(v, _NODE_SUB) for k, v in nodes_a.items()},
                {k: _without(v, _NODE_SUB) for k, v in nodes_b.items()},
            ),
        ),
        Group(
            "limits",
            _compare_keyed(
                _sub_items(nodes_a, "limits", None), _sub_items(nodes_b, "limits", None)
            ),
        ),
        Group(
            "mass items",
            _compare_keyed(_sub_items(nodes_a, "mass", None), _sub_items(nodes_b, "mass", None)),
        ),
        Group(
            "surfaces",
            _compare_keyed(
                _sub_items(nodes_a, "surfaces", "id"), _sub_items(nodes_b, "surfaces", "id")
            ),
        ),
        Group(
            "conductors",
            _compare_keyed(
                {k: _without(v, ("parts",)) for k, v in cond_a.items()},
                {k: _without(v, ("parts",)) for k, v in cond_b.items()},
            ),
        ),
        Group(
            "conductor parts",
            _compare_keyed(_sub_items(cond_a, "parts", None), _sub_items(cond_b, "parts", None)),
        ),
    ]
    return tuple(groups)
