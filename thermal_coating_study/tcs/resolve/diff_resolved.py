"""``diff`` step 2: two resolved graphs of the same environment and pose (spec 5.2, 5.6).

The resolved graphs are schema ``tcs-resolved/2``: one set of finishes, so a radiation
link and an absorbed load are single numbers (the absorbed load per life).

Groups, in this order, with the quantities compared and their tolerance (``diff.moved``:
2 percent of the value of graph ``a`` and an absolute floor):
    ``totals``      mass_kg (kg), c_j_per_k (J/K), area_m2 (m2), power_w.<mode> (W)
    ``nodes``       mass_kg, c_j_per_k, area_m2, temp_c.high / temp_c.low (boundary
                    nodes, deg C); kind (text)
    ``conductors``  g_w_per_k (W/K); a, b (text)
    ``surfaces``    area_m2, holes_m2 (m2), earth_view and sees.<target> (share); node,
                    finish (text, a finish id)
    ``sky``         share_of_sphere (share)
    ``radiation``   ea_m2 (m2), g300_w_per_k (W/K); a, b (text)
    ``reference loads``  incident.<band>, absorbed.bol, absorbed.eol (W)

Floors (``TOLERANCES``): mass 1e-4 kg, heat capacity 0.01 J/K, area 1e-6 m2 (1 mm2),
conductance and radiation link 1e-4 W/K, view factor and share 0.002, power and load
0.01 W, temperature 0.01 K. A temperature is compared on its floor only (no percentage
of a value in deg C).

Non-obvious behaviour:
    - Nodes, conductors, surfaces, sky regions and reference-load points present in one
      graph only are ADDED / REMOVED. A ``sees`` target or a radiation link that one graph
      does not list counts as 0 (the resolved graph leaves out view factors below 0.001
      and links that carry nothing), so it shows as a CHANGED value, filtered by the floor.
    - The view-factor floor (0.002) is above the listing threshold of ``sees`` (0.001), so
      a target that crosses the listing threshold by Monte Carlo noise is not reported.
    - A reference-load point is named by its scalar keys other than ``surface``
      (``flux``, ``attitude`` or ``orientation``, ``beta_deg``), then the surface:
      ``high_combined/XVV_POS/beta_deg=0.0/vis_front``.
    - Text fields are reported whenever they differ.
    - ``numerics`` of the two graphs are compared by ``numerics_note``: different trace
      settings (rays, seed, directions, visibility points) mean the view factors differ
      by Monte Carlo noise as well. The geometry key is not compared: it differs whenever
      the geometry differs.

Classes: Part. Functions: compare_resolved, numerics_note.

Satisfies: spec 5.2 (resolved files of one set of finishes), 5.6 (``diff``: resolved
graphs).
"""

from enum import Enum

from ..inputs.load_json import Json
from .diff import (
    ABSENT,
    ChangeKind,
    FieldChange,
    Group,
    ItemChange,
    Tolerance,
    as_list,
    as_num,
    as_obj,
    as_str,
    number_change,
    ordered_union,
    show_json,
)

MASS = Tolerance("mass", "kg", 1e-4)
HEAT_CAPACITY = Tolerance("heat capacity", "J/K", 0.01)
AREA = Tolerance("area", "m2", 1e-6)
CONDUCTANCE = Tolerance("conductance and radiation link", "W/K", 1e-4)
SHARE = Tolerance("view factor and share", "", 0.002)
POWER = Tolerance("power and load", "W", 0.01)
TEMPERATURE = Tolerance("temperature", "C", 0.01, relative=False)
TOLERANCES: tuple[Tolerance, ...] = (
    MASS,
    HEAT_CAPACITY,
    AREA,
    CONDUCTANCE,
    SHARE,
    POWER,
    TEMPERATURE,
)
NUMERICS_KEYS: tuple[str, ...] = (
    "rays_per_surface",
    "ray_seed",
    "visibility_directions",
    "visibility_points_per_surface",
)

type Rec = dict[str, Json]


class Part(Enum):
    """The groups of the resolved-graph comparison; the title is the lower-case name."""

    TOTALS = "TOTALS"
    NODES = "NODES"
    CONDUCTORS = "CONDUCTORS"
    SURFACES = "SURFACES"
    SKY = "SKY"
    RADIATION = "RADIATION"
    REFERENCE_LOADS = "REFERENCE_LOADS"

    @property
    def title(self) -> str:
        """Group title in the report. Outputs: str, for example ``reference loads``."""
        return self.value.lower().replace("_", " ")


_LOAD_VALUES: tuple[str, ...] = ("surface", "incident", "incident_clear", "absorbed")
_LOAD_TEXTS: tuple[str, ...] = ("flux", "attitude", "orientation")


def _nums(rec: Rec, key: str) -> dict[str, float]:
    """Numbers of a nested object, by dotted path.

    Inputs: rec (Rec); key (str): the object key (``sees``, ``absorbed``).
    Outputs: dict[str, float]: ``key.sub[.sub]`` -> value, in file order.
    """
    out: dict[str, float] = {}
    stack: list[tuple[str, Json]] = [(key, rec.get(key))]
    while stack:
        path, value = stack.pop(0)
        if isinstance(value, dict):
            stack = [(f"{path}.{k}", v) for k, v in value.items()] + stack
            continue
        number = as_num(value)
        if number is not None:
            out[path] = number
    return out


def _by_key(records: Json, key: str) -> dict[str, Rec]:
    """Records of a resolved-graph array by a string key. Outputs: dict[str, Rec]."""
    out: dict[str, Rec] = {}
    for position, value in enumerate(as_list(records), start=1):
        rec = as_obj(value)
        out[as_str(rec.get(key)) or f"#{position}"] = rec
    return out


def _load_name(rec: Rec) -> str:
    """Name of a reference-load point (module docstring). Outputs: str."""
    parts: list[str] = []
    for k, v in rec.items():
        if k in _LOAD_VALUES or isinstance(v, dict | list):
            continue
        text = as_str(v)
        parts.append(text if text is not None and k in _LOAD_TEXTS else f"{k}={show_json(v)}")
    parts.append(as_str(rec.get("surface")) or "?")
    return "/".join(parts)


def _numbers(
    rec_a: Rec, rec_b: Rec, keys: tuple[tuple[str, Tolerance], ...], absent_is_zero: bool
) -> list[FieldChange]:
    """Number changes of fixed or nested keys of two records.

    Inputs: rec_a, rec_b (Rec); keys: (key, Tolerance) pairs; a key that holds an object
        is compared path by path; absent_is_zero (bool): see ``diff.number_change``.
    Outputs: list[FieldChange] in key order, then file order.
    """
    out: list[FieldChange] = []
    for key, tol in keys:
        nums_a, nums_b = _nums(rec_a, key), _nums(rec_b, key)
        for path in ordered_union(list(nums_a), list(nums_b)):
            change = number_change(path, nums_a.get(path), nums_b.get(path), tol, absent_is_zero)
            if change is not None:
                out.append(change)
    return out


def _texts(rec_a: Rec, rec_b: Rec, keys: tuple[str, ...]) -> list[FieldChange]:
    """Changes of text (or other non-number) fields. Outputs: list[FieldChange]."""
    out: list[FieldChange] = []
    for key in keys:
        va, vb = rec_a.get(key), rec_b.get(key)
        if va != vb:
            sa = show_json(va) if key in rec_a else ABSENT
            sb = show_json(vb) if key in rec_b else ABSENT
            out.append(FieldChange(key, sa, sb, ""))
    return out


def _fields(group: Part, rec_a: Rec, rec_b: Rec) -> list[FieldChange]:
    """The compared fields of one group (module docstring).

    Inputs: group (Part); rec_a, rec_b (Rec). Outputs: list[FieldChange].
    """
    keys: tuple[tuple[str, Tolerance], ...]
    if group is Part.TOTALS:
        keys = (("mass_kg", MASS), ("c_j_per_k", HEAT_CAPACITY), ("area_m2", AREA))
        keys += (("power_w", POWER),)
        return _numbers(rec_a, rec_b, keys, False)
    elif group is Part.NODES:
        keys = (("mass_kg", MASS), ("c_j_per_k", HEAT_CAPACITY), ("area_m2", AREA))
        keys += (("temp_c", TEMPERATURE),)
        return _texts(rec_a, rec_b, ("kind",)) + _numbers(rec_a, rec_b, keys, False)
    elif group is Part.CONDUCTORS:
        g = _numbers(rec_a, rec_b, (("g_w_per_k", CONDUCTANCE),), False)
        return _texts(rec_a, rec_b, ("a", "b")) + g
    elif group is Part.SURFACES:
        keys = (("area_m2", AREA), ("holes_m2", AREA), ("earth_view", SHARE))
        fixed = _numbers(rec_a, rec_b, keys, False)
        sees = _numbers(rec_a, rec_b, (("sees", SHARE),), True)
        return _texts(rec_a, rec_b, ("node", "finish")) + fixed + sees
    elif group is Part.SKY:
        return _numbers(rec_a, rec_b, (("share_of_sphere", SHARE),), False)
    elif group is Part.RADIATION:
        keys = (("ea_m2", AREA), ("g300_w_per_k", CONDUCTANCE))
        texts = _texts(rec_a, rec_b, ("a", "b")) if rec_a and rec_b else []
        return texts + _numbers(rec_a, rec_b, keys, True)
    keys = (("incident", POWER), ("absorbed", POWER))
    return _numbers(rec_a, rec_b, keys, False)


def _group(group: Part, recs_a: dict[str, Rec], recs_b: dict[str, Rec]) -> Group:
    """Compare one group of two resolved graphs.

    Inputs: group (Part); recs_a, recs_b (dict[str, Rec]): records by name.
    Outputs: Group.
    Notes: in ``radiation`` a link listed on one side only is compared against 0
        (CHANGED), not ADDED / REMOVED.
    """
    items: list[ItemChange] = []
    for name in ordered_union(list(recs_a), list(recs_b)):
        one_sided = name not in recs_a or name not in recs_b
        if one_sided and group is not Part.RADIATION:
            kind = ChangeKind.ADDED if name not in recs_a else ChangeKind.REMOVED
            rec = recs_b[name] if name not in recs_a else recs_a[name]
            items.append(ItemChange(kind, name, (), _detail(group, rec)))
            continue
        fields = _fields(group, recs_a.get(name, {}), recs_b.get(name, {}))
        if fields:
            items.append(ItemChange(ChangeKind.CHANGED, name, tuple(fields), ""))
    return Group(group.title, tuple(items))


def _detail(group: Part, rec: Rec) -> str:
    """One-line record of an added or removed object, without the bulky blocks.

    Inputs: group (Part); rec (Rec). Outputs: str.
    """
    if group is Part.SURFACES:
        keep = ("node", "shape", "area_m2", "finish")
        return show_json({k: rec[k] for k in keep if k in rec})
    elif group is Part.REFERENCE_LOADS:
        return show_json({k: rec[k] for k in ("incident", "absorbed") if k in rec})
    return show_json({k: v for k, v in rec.items() if k != "id"})


def compare_resolved(res_a: Json, res_b: Json) -> tuple[Group, ...]:
    """Compare two resolved graphs (same environment and pose).

    Inputs: res_a, res_b (Json): parsed ``resolved/<pose>.json`` of graph ``a`` and ``b``.
    Outputs: tuple[Group, ...] in the order of the module docstring, every group present.
    """
    a, b = as_obj(res_a), as_obj(res_b)
    loads_a = {_load_name(as_obj(r)): as_obj(r) for r in as_list(a.get("reference_loads_w"))}
    loads_b = {_load_name(as_obj(r)): as_obj(r) for r in as_list(b.get("reference_loads_w"))}
    return (
        _group(
            Part.TOTALS, {"totals": as_obj(a.get("totals"))}, {"totals": as_obj(b.get("totals"))}
        ),
        _group(Part.NODES, _by_key(a.get("nodes"), "id"), _by_key(b.get("nodes"), "id")),
        _group(
            Part.CONDUCTORS, _by_key(a.get("conductors"), "id"), _by_key(b.get("conductors"), "id")
        ),
        _group(Part.SURFACES, _by_key(a.get("surfaces"), "id"), _by_key(b.get("surfaces"), "id")),
        _group(Part.SKY, _by_key(a.get("sky"), "id"), _by_key(b.get("sky"), "id")),
        _group(
            Part.RADIATION, _by_key(a.get("radiation"), "id"), _by_key(b.get("radiation"), "id")
        ),
        _group(Part.REFERENCE_LOADS, loads_a, loads_b),
    )


def numerics_note(res_a: Json, res_b: Json) -> str | None:
    """A note when the two resolved graphs were traced with different numerics.

    Inputs: res_a, res_b (Json). Outputs: str | None: None when the four trace settings
        agree.
    Notes: compares ``NUMERICS_KEYS``; the geometry key is left out (it differs whenever
    the geometry differs).
    """
    na, nb = as_obj(as_obj(res_a).get("numerics")), as_obj(as_obj(res_b).get("numerics"))
    keys = NUMERICS_KEYS
    if all(na.get(k) == nb.get(k) for k in keys):
        return None
    sa = ", ".join(f"{k} {show_json(na.get(k))}" for k in keys)
    sb = ", ".join(f"{k} {show_json(nb.get(k))}" for k in keys)
    return (
        f"The numerics differ (a: {sa}; b: {sb}): view factors and loads differ by Monte "
        "Carlo noise as well as by the design."
    )
