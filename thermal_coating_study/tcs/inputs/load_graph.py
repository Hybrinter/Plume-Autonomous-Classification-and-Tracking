"""Read a parsed graph file into ``Graph``; also the readers shared with environments.

Non-obvious behaviour:
    - A surface without ``shape`` is an aligned rectangle; ``"rect"``, ``"disc"`` and
      ``"cylinder"`` select the other forms. The allowed keys follow from the form.
    - A pose is either "as written" (only note/src/tag), one rotation written at its
      top level (``group``, ``axis``, ``pivot_m``, ``angle_deg``), or ``moves``.
    - A conductor needs exactly one of ``parts`` and ``switch``; a part needs either
      ``g_w_per_k`` or ``material`` + ``section_m`` + ``length_m``; a mass item exactly
      one of ``mass_kg`` and ``size_m``. Breaking these is S2.
    - ``max_rate_c_per_min`` is converted to K/s; every ``*_c`` to kelvin.
    - Every surface needs ``finish`` (a missing key is S2). A finish's ``absorptance`` is
      a number (equal at both lives) or ``{"bol": x, "eol": y}``. In the map a key that
      is not ``bol`` or ``eol`` is S2; a missing life is rule S5, reported here because
      the record keeps no trace of it (the missing value reads as 0).

Satisfies: spec 5.3, 5.5, rules S1 and S2 (thermal tool redesign).
"""

from ..types import Severity, SwitchSense
from .graph_schema import (
    ConductorDef,
    ConductorPart,
    Finish,
    Footprint,
    Graph,
    GraphMount,
    GraphNode,
    Limits,
    MassItem,
    Material,
    Pose,
    PowerRow,
    Rotation,
    Surface,
    SwitchDef,
    Totals,
)
from .load_json import AXES, Json
from .load_reader import Fields, Sink
from .shape_schema import AlignedRect, Cylinder, CylinderSide, Direction, Disc, Shape, TiltedRect

GRAPH_SCHEMA = "tcs-graph/1"
SIDES: dict[str, CylinderSide] = {"out": CylinderSide.OUT, "in": CylinderSide.IN}
SENSES: dict[str, SwitchSense] = {
    "colder_end": SwitchSense.COLDER_END,
    "a": SwitchSense.NODE_A,
    "b": SwitchSense.NODE_B,
}
_PLUS_Z = Direction("+z", AXES["+z"])


def check_schema(f: Fields, expected: str) -> None:
    """Check the ``schema`` key. Inputs: f (Fields); expected (str). Outputs: None."""
    value = f.text("schema")
    if value and value != expected:
        f.bad("schema", f"'{expected}'")


def read_shape(f: Fields) -> Shape:
    """Read the shape keys of a surface record.

    Inputs: f (Fields): the surface object. Outputs: Shape.
    """
    word = f.opt_text("shape")
    if word is None:
        normal = f.direction("normal") or _PLUS_Z
        return AlignedRect(normal, f.coord("x_m"), f.coord("y_m"), f.coord("z_m"))
    if word == "rect":
        return TiltedRect(f.vec3("corner_m"), f.vec3("edge_u_m"), f.vec3("edge_v_m"))
    if word == "disc":
        normal = f.direction("normal") or _PLUS_Z
        return Disc(f.vec3("center_m"), normal, f.number("radius_m"))
    if word == "cylinder":
        axis = f.direction("axis") or _PLUS_Z
        center = f.vec3("center_m")
        radius = f.number("radius_m")
        length = f.number("length_m")
        side = f.word("side", SIDES) or CylinderSide.OUT
        return Cylinder(center, axis, radius, length, side)
    f.bad("shape", "'rect', 'disc' or 'cylinder' (leave it out for an aligned rectangle)")
    return AlignedRect(_PLUS_Z, 0.0, 0.0, 0.0)


def read_surface(sink: Sink, raw: Json, path: str) -> Surface:
    """Read one surface record. Inputs: sink; raw (Json); path (str). Outputs: Surface."""
    f = Fields(sink, raw, path)
    sid = f.text("id")
    shape = read_shape(f)
    masked = f.texts("masked_by")
    finish = f.text("finish")
    surface = Surface(sid, shape, masked, finish, f.prov())
    f.done()
    return surface


def read_surfaces(f: Fields) -> tuple[Surface, ...]:
    """Read the optional ``surfaces`` list. Inputs: f (Fields). Outputs: tuple[Surface]."""
    return tuple(read_surface(f.sink, raw, path) for raw, path in f.items("surfaces"))


def _read_absorptance(f: Fields) -> tuple[float, float]:
    """Read ``absorptance`` of a finish: a number or a ``bol`` / ``eol`` map.

    Inputs: f (Fields): the finish object.
    Outputs: tuple[float, float]: (bol, eol); 0.0 for a missing or bad value.
    Notes: a map without one of the two lives is an S5 ERROR (spec 4.3); it does not
    stop the load.
    """
    value = f.raw("absorptance")
    if not isinstance(value, dict):
        number = f.number("absorptance")
        return number, number
    g = Fields(f.sink, value, f.at("absorptance"))
    lives: list[float] = []
    for life in ("bol", "eol"):
        found = g.opt_number(life)
        if found is None and life not in g.data:
            f.sink.add(
                "S5",
                Severity.ERROR,
                g.at(life),
                f"the '{life}' absorptance is missing; write both 'bol' and 'eol', "
                "or one number when the finish does not age.",
            )
        lives.append(0.0 if found is None else found)
    g.done()
    return lives[0], lives[1]


def read_finishes(f: Fields) -> dict[str, Finish]:
    """Read the optional ``finishes`` map. Inputs: f. Outputs: dict[str, Finish]."""
    result: dict[str, Finish] = {}
    for name, raw, path in f.entries("finishes"):
        g = Fields(f.sink, raw, path)
        bol, eol = _read_absorptance(g)
        result[name] = Finish(
            name, bol, eol, g.number("emittance"), g.opt_temp("min_temp_c"), g.prov()
        )
        g.done()
    return result


def read_part(sink: Sink, raw: Json, path: str) -> ConductorPart:
    """Read one conductor part. Inputs: sink; raw; path. Outputs: ConductorPart."""
    f = Fields(sink, raw, path)
    what = f.opt_text("what")
    g = f.opt_number("g_w_per_k")
    material = f.opt_text("material")
    section: tuple[float, float] | None = None
    length: float | None = None
    if g is None or material is not None:
        if g is not None:
            f.bad("g_w_per_k", "left out when the part is a bar (material, section_m, length_m)")
        material = f.text("material")
        section = f.pair("section_m")
        length = f.number("length_m")
    count = f.opt_integer("count")
    part = ConductorPart(
        what, g, material, section, length, 1 if count is None else count, f.prov()
    )
    f.done()
    return part


def read_switch(f: Fields) -> SwitchDef:
    """Read a ``switch`` object. Inputs: f (Fields). Outputs: SwitchDef."""
    g_on = f.number("g_on_w_per_k")
    g_off = f.number("g_off_w_per_k")
    on_above = f.temp("on_above_c")
    off_below = f.temp("off_below_c")
    sense = f.word("sense", SENSES) or SwitchSense.COLDER_END
    q_max = f.opt_number("q_max_w")
    starts_on = f.boolean("starts_on")
    switch = SwitchDef(g_on, g_off, on_above, off_below, sense, q_max, starts_on, f.prov())
    f.done()
    return switch


def read_conductor(sink: Sink, raw: Json, path: str) -> ConductorDef:
    """Read one conductor. Inputs: sink; raw; path. Outputs: ConductorDef."""
    f = Fields(sink, raw, path)
    cid, a, b = f.text("id"), f.text("a"), f.text("b")
    parts = tuple(read_part(sink, item, p) for item, p in f.items("parts"))
    switch_fields = f.sub("switch", False)
    switch = None if switch_fields is None else read_switch(switch_fields)
    if (switch is None) == (len(parts) == 0):
        f.bad("parts", "a non-empty list, or left out when the conductor has a 'switch'")
    conductor = ConductorDef(cid, a, b, parts, switch, f.prov())
    f.done()
    return conductor


def read_conductors(f: Fields) -> tuple[ConductorDef, ...]:
    """Read the optional ``conductors`` list. Inputs: f. Outputs: tuple[ConductorDef]."""
    return tuple(read_conductor(f.sink, raw, path) for raw, path in f.items("conductors"))


def read_rotation(f: Fields, with_group: bool) -> Rotation:
    """Read the keys of one rotation from ``f`` (does not call ``done``).

    Inputs: f (Fields); with_group (bool): a pose move (``group`` required).
    Outputs: Rotation; ``pivot_m`` defaults to the origin.
    """
    group = f.text("group") if with_group else None
    axis = f.direction("axis") or _PLUS_Z
    pivot = f.vec3("pivot_m") if f.has("pivot_m") else (0.0, 0.0, 0.0)
    return Rotation(group, axis, pivot, f.number("angle_deg"))


def _read_pose(sink: Sink, name: str, raw: Json, path: str) -> Pose:
    """Read one pose. Inputs: sink; name (str); raw; path. Outputs: Pose."""
    f = Fields(sink, raw, path)
    prov = f.prov()
    moves: list[Rotation] = []
    if f.has("moves"):
        for item, p in f.items("moves"):
            g = Fields(sink, item, p)
            moves.append(read_rotation(g, True))
            g.done()
    elif any(key in f.data for key in ("group", "axis", "pivot_m", "angle_deg")):
        moves.append(read_rotation(f, True))
    f.done()
    return Pose(name, tuple(moves), prov)


def _read_mass_item(sink: Sink, raw: Json, path: str) -> MassItem:
    """Read one mass item. Inputs: sink; raw; path. Outputs: MassItem."""
    f = Fields(sink, raw, path)
    what = f.opt_text("what")
    material = f.text("material")
    mass = f.opt_number("mass_kg")
    size = None
    if mass is None:
        size = f.vec3("size_m")
    elif f.has("size_m"):
        f.bad("size_m", "left out when 'mass_kg' is given (write one of the two)")
    item = MassItem(what, material, mass, size, f.prov())
    f.done()
    return item


def _read_limits(f: Fields) -> Limits:
    """Read a ``limits`` object. Inputs: f (Fields). Outputs: Limits."""
    rate = f.opt_number("max_rate_c_per_min")
    limits = Limits(
        f.opt_temp("cold_survival_c"),
        f.opt_temp("cold_operating_c"),
        f.opt_temp("hot_operating_c"),
        f.opt_temp("hot_survival_c"),
        None if rate is None else rate / 60.0,
        f.prov(),
    )
    f.done()
    return limits


def _read_node(sink: Sink, raw: Json, path: str) -> GraphNode:
    """Read one payload node. Inputs: sink; raw; path. Outputs: GraphNode."""
    f = Fields(sink, raw, path)
    nid = f.text("id")
    label, group, view = f.opt_text("label"), f.opt_text("group"), f.view_xy()
    mass = tuple(_read_mass_item(sink, item, p) for item, p in f.items("mass"))
    limit_fields = f.sub("limits", False)
    limits = None if limit_fields is None else _read_limits(limit_fields)
    node = GraphNode(nid, label, group, view, mass, limits, read_surfaces(f), f.prov())
    f.done()
    return node


def _read_power(sink: Sink, raw: Json, path: str) -> PowerRow:
    """Read one power row. Inputs: sink; raw; path. Outputs: PowerRow."""
    f = Fields(sink, raw, path)
    node = f.text("node")
    watts: dict[str, float] = {}
    w = f.sub("w")
    if w is not None:
        for mode in list(w.data):
            value = w.opt_number(mode)
            if value is not None:
                watts[mode] = value
    row = PowerRow(node, watts, f.prov())
    f.done()
    return row


def _read_mount(f: Fields) -> GraphMount:
    """Read the graph ``mount``. Inputs: f (Fields). Outputs: GraphMount."""
    node = f.text("node")
    footprint = None
    g = f.sub("footprint", False)
    if g is not None:
        footprint = Footprint(
            g.text("id"), g.coord("x_m"), g.coord("y_m"), g.coord("z_m"), g.prov()
        )
        g.done()
    f.done()
    return GraphMount(node, footprint)


def _read_totals(f: Fields) -> Totals:
    """Read ``totals``. Inputs: f (Fields). Outputs: Totals."""
    mass = f.opt_number("mass_kg")
    power: dict[str, float] = {}
    g = f.sub("power_w", False)
    if g is not None:
        for mode in list(g.data):
            value = g.opt_number(mode)
            if value is not None:
                power[mode] = value
        g.done()
    totals = Totals(mass, power, f.prov())
    f.done()
    return totals


def read_graph(sink: Sink, raw: Json) -> Graph:
    """Read a whole parsed graph file.

    Inputs: sink (Sink): collects findings; raw (Json): the parsed file.
    Outputs: Graph; meaningful only when ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, GRAPH_SCHEMA)
    name, description, frame = f.text("name"), f.text("description"), f.text("frame")
    totals_fields = f.sub("totals", False)
    totals = None if totals_fields is None else _read_totals(totals_fields)
    materials: dict[str, Material] = {}
    for mid, item, path in f.entries("materials", True):
        g = Fields(sink, item, path)
        materials[mid] = Material(
            mid,
            g.number("cp_j_per_kg_k"),
            g.opt_number("k_w_per_m_k"),
            g.opt_number("rho_kg_per_m3"),
            g.prov(),
        )
        g.done()
    finishes = read_finishes(f)
    poses = {pid: _read_pose(sink, pid, item, path) for pid, item, path in f.entries("poses")}
    power = tuple(_read_power(sink, item, path) for item, path in f.items("power"))
    mount_fields = f.sub("mount", False)
    mount = None if mount_fields is None else _read_mount(mount_fields)
    nodes = tuple(_read_node(sink, item, path) for item, path in f.items("nodes", True))
    conductors = read_conductors(f)
    f.done()
    return Graph(
        sink.source,
        name,
        description,
        frame,
        totals,
        materials,
        finishes,
        poses,
        power,
        mount,
        nodes,
        conductors,
    )
