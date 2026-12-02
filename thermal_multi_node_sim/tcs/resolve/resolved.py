"""Data classes of the resolved graph and their deterministic text (spec 5.9, schema
``tcs-resolved/2``), plus the view-factor matrix as CSV.

Layout of the JSON text: one top-level key per line in a fixed order; a top-level list
holds one record per line; keys inside a record keep a fixed order. Numbers are rounded
by two helpers (notes R18): ``share`` (view factors, shares, powers: 1e-6 absolute) and
``sig`` (areas, masses, heat capacities, conductances, area factors: 6 significant
digits); coordinates of the viewer geometry keep 1e-9 m. No time stamp, no float that
depends on the dict order of a run: the same inputs give the same bytes.

Records the spec's example does not show (decided here):
    - ``frame``: the attitude (station) or orientation (free) that ``sees``, ``sky``,
      ``earth_view`` and ``radiation`` are given for.
    - ``numerics``: the trace settings of ``configs/geometry.json`` (rays per surface,
      seed, visibility directions, visibility points per surface) and the geometry cache
      key of the trace used.
    - ``nodes``: payload nodes and environment nodes (``origin``), boundary nodes with
      ``temp_c`` per side (``high``, ``low``), diffusion environment nodes with
      ``c_j_per_k``.
    - ``conductors``: a switched conductor has ``switch`` instead of ``g_w_per_k``.
    - ``surfaces``: ``origin`` (payload or near), ``sky`` (share of the view per region),
      ``earth_view_clear`` (closed form, no blockage; ``earth_view`` is with visibility
      and regions) and ``geometry`` (the placed shape and holes in the site frame, for the
      viewer).
    - ``surfaces``: ``finish`` is always a finish id (every surface names one).
    - ``radiation``: ``ea_m2`` and ``g300_w_per_k`` are numbers (one set of finishes).
    - ``reference_loads_w``: one record per point and surface; ``absorbed`` maps each life
      (``bol``, ``eol``) to the power the surface absorbs, all bands, with reflections
      (R11).
    - ``checks``: ``max_back_hit`` and ``bookkeeping_error`` (rule E3) besides the spec's.

Classes: FileRef, ResolvedNode, ResolvedConductor, ResolvedSurface, SkyShare, RadEntry,
Bands, ReferenceLoad, Checks, Resolved. Functions: share, sig, resolved_json,
view_factors_csv.

Satisfies: spec 5.9.
"""

import json
import math
from dataclasses import dataclass

from .exchange import Exchange

SCHEMA = "tcs-resolved/2"

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


def share(value: float) -> float:
    """Round a view factor, share or power to 1e-6. Inputs: value. Outputs: float."""
    out = round(float(value), 6)
    return 0.0 if out == 0.0 else out


def sig(value: float) -> float:
    """Round to 6 significant digits. Inputs: value. Outputs: float."""
    out = float(f"{float(value):.6g}")
    return 0.0 if out == 0.0 else out


def coord(value: float) -> float:
    """Round a coordinate to 1e-9 m. Inputs: value. Outputs: float."""
    out = round(float(value), 9)
    return 0.0 if out == 0.0 else out


@dataclass(frozen=True, slots=True)
class FileRef:
    """A file that was resolved. Fields: name (str); sha256 (str)."""

    name: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ResolvedNode:
    """A node. Fields: id, kind (``diffusion`` | ``boundary``), origin (``payload`` |
    ``environment``) (str); label, group (str | None); mass_kg, c_j_per_k (float | None);
    area_m2 (float); power_w, limits, temp_c (dict[str, float]).
    """

    id: str
    kind: str
    origin: str
    label: str | None
    group: str | None
    mass_kg: float | None
    c_j_per_k: float | None
    area_m2: float
    power_w: dict[str, float]
    limits: dict[str, float]
    temp_c: dict[str, float]


@dataclass(frozen=True, slots=True)
class ResolvedConductor:
    """A conductor. Fields: id, a, b (str); g_w_per_k (float | None): None when switched;
    parts_w_per_k (tuple[float, ...]); switch (dict[str, JsonValue] | None).
    """

    id: str
    a: str
    b: str
    g_w_per_k: float | None
    parts_w_per_k: tuple[float, ...]
    switch: dict[str, JsonValue] | None


@dataclass(frozen=True, slots=True)
class ResolvedSurface:
    """A surface. Fields: id, node, origin, shape (str); normal, axis (tuple | None);
    center_m (tuple[float, float, float]); area_m2, holes_m2 (float); finish (str):
    finish id; back_hit (float); sees (tuple[(str, float), ...]);
    space_fraction (float); sky (tuple[(str, float), ...]); earth_view,
    earth_view_clear (float); geometry (dict[str, JsonValue]).
    """

    id: str
    node: str
    origin: str
    shape: str
    normal: tuple[float, float, float] | None
    axis: tuple[float, float, float] | None
    center_m: tuple[float, float, float]
    area_m2: float
    holes_m2: float
    finish: str
    back_hit: float
    sees: tuple[tuple[str, float], ...]
    space_fraction: float
    sky: tuple[tuple[str, float], ...]
    earth_view: float
    earth_view_clear: float
    geometry: dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class SkyShare:
    """A sky region. Fields: id, node (str); share_of_sphere (float)."""

    id: str
    node: str
    share_of_sphere: float


@dataclass(frozen=True, slots=True)
class RadEntry:
    """A radiation link. Fields: id, a, b (str); ea_m2 (float): area factor, m2;
    g300_w_per_k (float): the link linearised at 300 K.
    """

    id: str
    a: str
    b: str
    ea_m2: float
    g300_w_per_k: float


@dataclass(frozen=True, slots=True)
class Bands:
    """Orbit-mean power per band, W. Fields: solar, albedo, earth_ir (float)."""

    solar: float
    albedo: float
    earth_ir: float


@dataclass(frozen=True, slots=True)
class ReferenceLoad:
    """Loads of one surface at one reference point.

    Fields: flux (str); attitude (str | None); orientation (int | None); beta_deg (float);
    surface (str); incident, incident_clear (Bands); absorbed (dict[str, float]): life
    (``bol`` / ``eol``) -> W.
    """

    flux: str
    attitude: str | None
    orientation: int | None
    beta_deg: float
    surface: str
    incident: Bands
    incident_clear: Bands
    absorbed: dict[str, float]


@dataclass(frozen=True, slots=True)
class Checks:
    """Closure numbers. Fields: row_sum_error, reciprocity_error, largest_move_from_raw,
    sky_agreement, max_back_hit, bookkeeping_error (float).
    """

    row_sum_error: float
    reciprocity_error: float
    largest_move_from_raw: float
    sky_agreement: float
    max_back_hit: float
    bookkeeping_error: float


@dataclass(frozen=True, slots=True)
class Resolved:
    """A resolved graph (one environment and pose).

    Fields: graph, environment (FileRef); pose (str); frame (dict[str, JsonValue]);
    numerics (dict[str, JsonValue]); totals (dict[str, JsonValue]); nodes, conductors,
    surfaces, sky, radiation, reference_loads (tuples of records); checks (Checks).
    """

    graph: FileRef
    environment: FileRef
    pose: str
    frame: dict[str, JsonValue]
    numerics: dict[str, JsonValue]
    totals: dict[str, JsonValue]
    nodes: tuple[ResolvedNode, ...]
    conductors: tuple[ResolvedConductor, ...]
    surfaces: tuple[ResolvedSurface, ...]
    sky: tuple[SkyShare, ...]
    radiation: tuple[RadEntry, ...]
    reference_loads: tuple[ReferenceLoad, ...]
    checks: Checks


def _vec(values: tuple[float, float, float] | None) -> JsonValue:
    """Vector to JSON. Inputs: values. Outputs: JsonValue."""
    return None if values is None else [coord(v) for v in values]


def _node(n: ResolvedNode) -> dict[str, JsonValue]:
    """Record of a node. Inputs: n. Outputs: dict."""
    out: dict[str, JsonValue] = {"id": n.id, "kind": n.kind, "origin": n.origin}
    if n.label is not None:
        out["label"] = n.label
    if n.group is not None:
        out["group"] = n.group
    if n.mass_kg is not None:
        out["mass_kg"] = sig(n.mass_kg)
    if n.c_j_per_k is not None:
        out["c_j_per_k"] = sig(n.c_j_per_k)
    out["area_m2"] = sig(n.area_m2)
    out["power_w"] = {k: share(v) for k, v in n.power_w.items()}
    out["limits"] = {k: sig(v) for k, v in n.limits.items()}
    if n.temp_c:
        out["temp_c"] = {k: sig(v) for k, v in n.temp_c.items()}
    return out


def _conductor(c: ResolvedConductor) -> dict[str, JsonValue]:
    """Record of a conductor. Inputs: c. Outputs: dict."""
    out: dict[str, JsonValue] = {"id": c.id, "a": c.a, "b": c.b}
    if c.g_w_per_k is not None:
        out["g_w_per_k"] = sig(c.g_w_per_k)
    if c.parts_w_per_k:
        out["parts_w_per_k"] = [sig(v) for v in c.parts_w_per_k]
    if c.switch is not None:
        out["switch"] = c.switch
    return out


def _bands(b: Bands) -> dict[str, JsonValue]:
    """Record of bands. Inputs: b. Outputs: dict."""
    return {"solar": share(b.solar), "albedo": share(b.albedo), "earth_ir": share(b.earth_ir)}


def _surface(s: ResolvedSurface) -> dict[str, JsonValue]:
    """Record of a surface. Inputs: s. Outputs: dict."""
    out: dict[str, JsonValue] = {"id": s.id, "node": s.node, "origin": s.origin}
    out["shape"] = s.shape
    if s.normal is not None:
        out["normal"] = _vec(s.normal)
    if s.axis is not None:
        out["axis"] = _vec(s.axis)
    out["center_m"] = _vec(s.center_m)
    out["area_m2"] = sig(s.area_m2)
    out["holes_m2"] = sig(s.holes_m2)
    out["finish"] = s.finish
    out["back_hit"] = share(s.back_hit)
    out["sees"] = {k: share(v) for k, v in s.sees}
    out["space_fraction"] = share(s.space_fraction)
    out["sky"] = {k: share(v) for k, v in s.sky}
    out["earth_view"] = share(s.earth_view)
    out["earth_view_clear"] = share(s.earth_view_clear)
    out["geometry"] = s.geometry
    return out


def _reference(r: ReferenceLoad) -> dict[str, JsonValue]:
    """Record of a reference load. Inputs: r. Outputs: dict."""
    out: dict[str, JsonValue] = {"flux": r.flux}
    if r.attitude is not None:
        out["attitude"] = r.attitude
    if r.orientation is not None:
        out["orientation"] = r.orientation
    out["beta_deg"] = sig(r.beta_deg)
    out["surface"] = r.surface
    out["incident"] = _bands(r.incident)
    out["incident_clear"] = _bands(r.incident_clear)
    out["absorbed"] = {life: share(v) for life, v in r.absorbed.items()}
    return out


def resolved_dict(r: Resolved) -> dict[str, JsonValue]:
    """The resolved graph as JSON values in the fixed key order.

    Inputs: r (Resolved). Outputs: dict[str, JsonValue].
    """
    c = r.checks
    return {
        "schema": SCHEMA,
        "graph": {"name": r.graph.name, "sha256": r.graph.sha256},
        "environment": {"name": r.environment.name, "sha256": r.environment.sha256},
        "pose": r.pose,
        "frame": r.frame,
        "numerics": r.numerics,
        "totals": r.totals,
        "nodes": [_node(n) for n in r.nodes],
        "conductors": [_conductor(k) for k in r.conductors],
        "surfaces": [_surface(s) for s in r.surfaces],
        "sky": [
            {"id": s.id, "node": s.node, "share_of_sphere": share(s.share_of_sphere)} for s in r.sky
        ],
        "radiation": [
            {
                "id": e.id,
                "a": e.a,
                "b": e.b,
                "ea_m2": sig(e.ea_m2),
                "g300_w_per_k": sig(e.g300_w_per_k),
            }
            for e in r.radiation
        ],
        "reference_loads_w": [_reference(x) for x in r.reference_loads],
        "checks": {
            "row_sum_error": sig(c.row_sum_error),
            "reciprocity_error": sig(c.reciprocity_error),
            "largest_move_from_raw": sig(c.largest_move_from_raw),
            "sky_agreement": sig(c.sky_agreement),
            "max_back_hit": sig(c.max_back_hit),
            "bookkeeping_error": sig(c.bookkeeping_error),
        },
    }


def _inline(value: JsonValue) -> str:
    """One-line JSON text. Inputs: value. Outputs: str."""
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(", ", ": "))


def json_text(data: dict[str, JsonValue]) -> str:
    """Deterministic text: one top-level key per line, one list record per line.

    Inputs: data (dict[str, JsonValue]). Outputs: str ending in a newline.
    """
    lines = ["{"]
    keys = list(data)
    for k, key in enumerate(keys):
        value = data[key]
        end = "," if k < len(keys) - 1 else ""
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            lines.append(f"  {json.dumps(key)}: [")
            for i, item in enumerate(value):
                lines.append("    " + _inline(item) + ("," if i < len(value) - 1 else ""))
            lines.append("  ]" + end)
        else:
            lines.append(f"  {json.dumps(key)}: {_inline(value)}{end}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def resolved_json(r: Resolved) -> str:
    """Text of a resolved graph. Inputs: r (Resolved). Outputs: str."""
    return json_text(resolved_dict(r))


def view_factors_csv(ex: Exchange) -> str:
    """The full view-factor matrix as CSV (rows: real surfaces; columns: real surfaces,
    then ``space`` and the region nodes).

    Inputs: ex (Exchange). Outputs: str; values with 6 decimals, ``\\n`` line ends.
    """
    header = ["surface", "node", *ex.ids, *ex.sinks]
    lines = [",".join(header)]
    for i, sid in enumerate(ex.ids):
        values = (f"{share(v):.6f}" for v in ex.f[i])
        lines.append(",".join([sid, ex.nodes[i], *values]))
    return "\n".join(lines) + "\n"


def is_finite_tree(value: JsonValue) -> bool:
    """True if a JSON value holds no NaN or infinity. Inputs: value. Outputs: bool."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(is_finite_tree(v) for v in value)
    if isinstance(value, dict):
        return all(is_finite_tree(v) for v in value.values())
    return True
