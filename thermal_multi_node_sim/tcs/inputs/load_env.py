"""Read a parsed environment file into ``Environment``.

Non-obvious behaviour:
    - A boundary node needs ``temp_c`` (one value per side, ``high`` and ``low``, plus
      provenance) and no ``heat_capacity_j_per_k``; a diffusion node the reverse. A key
      of ``temp_c`` that is not a side is read as a number and kept by name for rule S4
      (``validate_env``); it does not stop the load.
    - ``poses`` is optional: left out it is None (every graph pose can occur).
    - ``reference_loads.attitude`` is a station attitude name or an orientation number.
    - The old keys ``cases``, ``bars`` and ``heatflow`` are unknown keys (S2) like any
      other: the cases are in case files of their own.

Functions: read_environment.

Satisfies: spec 5.1, 5.4, rules S1 and S2 (thermal tool redesign).
"""

from ..types import Attitude, Side
from .env_schema import (
    AttitudeKind,
    AttitudeSpec,
    BoundaryTemp,
    Environment,
    EnvMount,
    EnvNode,
    EnvNodeKind,
    Placement,
    ReferenceLoads,
    SkyCap,
    SkyPatch,
    SkyRegion,
    SkyShape,
)
from .graph_schema import NO_PROVENANCE
from .load_graph import check_schema, read_conductors, read_finishes, read_rotation, read_surfaces
from .load_json import AXES, Json
from .load_reader import Fields, Sink
from .shape_schema import Direction

ENV_SCHEMA = "tcs-env/1"
ATTITUDE_KINDS = {"station": AttitudeKind.STATION, "free": AttitudeKind.FREE}
NODE_KINDS = {"boundary": EnvNodeKind.BOUNDARY, "diffusion": EnvNodeKind.DIFFUSION}
SIDE_KEYS = {"high": Side.HIGH, "low": Side.LOW}
_PROV_KEYS = ("tag", "src", "note")
ATTITUDES = {member.value: member for member in Attitude}
FREE_SET = "axis_aligned_24"


def _read_region(sink: Sink, raw: Json, path: str) -> SkyRegion:
    """Read one sky region. Inputs: sink; raw; path. Outputs: SkyRegion."""
    f = Fields(sink, raw, path)
    rid, node = f.text("id"), f.text("node")
    shape = f.text("shape")
    region: SkyShape
    if shape == "patch":
        region = SkyPatch(f.pair("az_deg"), f.pair("el_deg"))
    else:
        if shape != "cap":
            f.bad("shape", "'cap' or 'patch'")
        toward = f.direction("toward") or Direction("+z", AXES["+z"])
        region = SkyCap(toward, f.number("half_angle_deg"))
    sky = SkyRegion(rid, node, region, f.prov())
    f.done()
    return sky


def _read_temps(g: Fields) -> BoundaryTemp:
    """Read ``temp_c`` of a boundary node. Inputs: g (Fields). Outputs: BoundaryTemp.

    Notes: keys other than the sides and provenance are read as temperatures and kept
    by name in ``other_keys`` (rule S4 reports them).
    """
    prov = g.prov()
    temps: dict[Side, float] = {}
    others: list[str] = []
    for key in [key for key in g.data if key not in _PROV_KEYS]:
        value = g.temp(key)
        if key in SIDE_KEYS:
            temps[SIDE_KEYS[key]] = value
        else:
            others.append(key)
    g.done()
    return BoundaryTemp(temps, tuple(others), prov)


def _read_node(sink: Sink, raw: Json, path: str) -> EnvNode:
    """Read one environment node. Inputs: sink; raw; path. Outputs: EnvNode."""
    f = Fields(sink, raw, path)
    nid, label = f.text("id"), f.opt_text("label")
    kind = f.word("kind", NODE_KINDS) or EnvNodeKind.BOUNDARY
    view = f.view_xy()
    temp: BoundaryTemp | None = None
    capacity: float | None = None
    if kind is EnvNodeKind.BOUNDARY:
        g = f.sub("temp_c")
        if g is not None:
            temp = _read_temps(g)
    else:
        capacity = f.number("heat_capacity_j_per_k")
    node = EnvNode(nid, label, kind, view, temp, capacity, read_surfaces(f), f.prov())
    f.done()
    return node


def _read_reference(f: Fields) -> ReferenceLoads:
    """Read ``reference_loads``. Inputs: f (Fields). Outputs: ReferenceLoads."""
    flux = f.text("flux")
    value = f.raw("attitude")
    attitude: Attitude | None = None
    orientation: int | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        orientation = value
    else:
        attitude = f.word("attitude", ATTITUDES)
    reference = ReferenceLoads(flux, attitude, orientation, f.numbers("beta_deg"), f.prov())
    f.done()
    return reference


def read_environment(sink: Sink, raw: Json) -> Environment:
    """Read a whole parsed environment file.

    Inputs: sink (Sink); raw (Json). Outputs: Environment; meaningful only when
    ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, ENV_SCHEMA)
    name, description, frame = f.text("name"), f.text("description"), f.text("frame")
    g = f.sub("attitude")
    attitude = AttitudeSpec(AttitudeKind.STATION, None, NO_PROVENANCE)
    if g is not None:
        kind = g.word("kind", ATTITUDE_KINDS) or AttitudeKind.STATION
        free_set = g.text("set") if kind is AttitudeKind.FREE else None
        if free_set is not None and free_set != FREE_SET:
            g.bad("set", f"'{FREE_SET}'")
        attitude = AttitudeSpec(kind, free_set, g.prov())
        g.done()
    poses = f.texts("poses") if f.has("poses") else None
    placement = Placement((0.0, 0.0, 0.0), (), NO_PROVENANCE)
    g = f.sub("placement", False)
    if g is not None:
        origin = g.vec3("origin_m") if g.has("origin_m") else (0.0, 0.0, 0.0)
        rotations = []
        for item, path in g.items("rotate"):
            h = Fields(sink, item, path)
            rotations.append(read_rotation(h, False))
            h.done()
        placement = Placement(origin, tuple(rotations), g.prov())
        g.done()
    mount = None
    g = f.sub("mount", False)
    if g is not None:
        mount = EnvMount(g.text("to"), g.number("g_w_per_k"), g.prov())
        g.done()
    finishes = read_finishes(f)
    nodes = tuple(_read_node(sink, item, path) for item, path in f.items("nodes", True))
    conductors = read_conductors(f)
    sky = tuple(_read_region(sink, item, path) for item, path in f.items("sky"))
    g = f.sub("reference_loads", False)
    reference = None if g is None else _read_reference(g)
    f.done()
    return Environment(
        sink.source,
        name,
        description,
        frame,
        attitude,
        poses,
        placement,
        mount,
        finishes,
        nodes,
        conductors,
        sky,
        reference,
    )
