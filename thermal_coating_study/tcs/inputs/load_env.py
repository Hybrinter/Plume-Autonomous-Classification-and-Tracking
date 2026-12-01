"""Read a parsed environment file into ``Environment``.

Non-obvious behaviour:
    - A boundary node needs ``temp_c`` (one value per flux set plus provenance) and no
      ``heat_capacity_j_per_k``; a diffusion node the reverse.
    - ``at`` is one object or a list; ``beta_deg``, ``duty`` and ``orientations`` are one
      value or a list. A transient may hold at most one of each and one ``at``; it needs
      exactly one of ``duration_h`` (stored in seconds) and ``duration_orbits``. Only a
      transient takes ``start``; only a cyclic sweep takes ``time_charts``.
    - An ``at`` entry and a ``heatflow`` entry are ``{"case", "pick" | "where"}``; a
      ``time_charts`` entry is ``{"pick"}`` or a flat point (``beta_deg``, ``duty``,
      ``orientation``).
    - ``reference_loads.attitude`` is a station attitude name or an orientation number.

Satisfies: spec 5.4, 5.7, rules S1 and S2 (thermal tool redesign).
"""

from ..types import Attitude
from .env_schema import (
    STEADY_START,
    AttitudeKind,
    AttitudeSpec,
    BarSpec,
    BoundaryTemp,
    Case,
    CaseKind,
    Environment,
    EnvMount,
    EnvNode,
    EnvNodeKind,
    Pick,
    Placement,
    PointRef,
    PointSel,
    PointWhere,
    ReferenceLoads,
    SkyCap,
    SkyPatch,
    SkyRegion,
    SkyShape,
    Start,
    StartKind,
)
from .graph_schema import NO_PROVENANCE
from .load_graph import check_schema, read_conductors, read_finishes, read_rotation, read_surfaces
from .load_json import AXES, Json
from .load_reader import Fields, Sink
from .shape_schema import Direction

ENV_SCHEMA = "tcs-env/1"
ATTITUDE_KINDS = {"station": AttitudeKind.STATION, "free": AttitudeKind.FREE}
NODE_KINDS = {"boundary": EnvNodeKind.BOUNDARY, "diffusion": EnvNodeKind.DIFFUSION}
CASE_KINDS = {
    "steady_sweep": CaseKind.STEADY_SWEEP,
    "cyclic_sweep": CaseKind.CYCLIC_SWEEP,
    "transient": CaseKind.TRANSIENT,
}
PICKS = {"min_hot_margin": Pick.MIN_HOT_MARGIN, "min_cold_margin": Pick.MIN_COLD_MARGIN}
ATTITUDES = {member.value: member for member in Attitude}
FREE_SET = "axis_aligned_24"


def _read_where(f: Fields) -> PointWhere:
    """Read point values from ``f`` (no ``done``). Inputs: f. Outputs: PointWhere."""
    return PointWhere(f.opt_number("beta_deg"), f.opt_number("duty"), f.opt_integer("orientation"))


def _read_point_ref(sink: Sink, raw: Json, path: str) -> PointRef:
    """Read ``{"case", "pick" | "where"}``. Inputs: sink; raw; path. Outputs: PointRef."""
    f = Fields(sink, raw, path)
    case = f.text("case")
    pick = f.word("pick", PICKS, False)
    where_fields = f.sub("where", False)
    where = None
    if where_fields is not None:
        where = _read_where(where_fields)
        where_fields.done()
    if (pick is None) == (where is None):
        f.bad("pick", "given, or 'where' given instead (exactly one of the two)")
    ref = PointRef(case, PointSel(pick, where), f.prov())
    f.done()
    return ref


def _read_chart(sink: Sink, raw: Json, path: str) -> PointSel:
    """Read a ``time_charts`` entry. Inputs: sink; raw; path. Outputs: PointSel."""
    f = Fields(sink, raw, path)
    pick = f.word("pick", PICKS, False)
    where = _read_where(f)
    named = where.beta_deg is not None or where.duty is not None or where.orientation is not None
    if (pick is None) == (not named):
        f.bad("pick", "given, or a point (beta_deg, duty, orientation) given instead")
    f.done()
    return PointSel(pick, where if named else None)


def _read_start(f: Fields) -> Start:
    """Read the optional ``start`` of a transient. Inputs: f (case). Outputs: Start."""
    value = f.raw("start")
    if value is None:
        return STEADY_START
    if value == "end_of_at":
        return Start(StartKind.END_OF_AT, None, None, None)
    if not isinstance(value, dict):
        f.bad("start", '\'end_of_at\', {"uniform_c": ...} or {"state_file": ...}')
        return STEADY_START
    g = Fields(f.sink, value, f.at("start"))
    if g.has("uniform_c"):
        start = Start(StartKind.UNIFORM, g.temp("uniform_c"), None, None)
    else:
        start = Start(StartKind.STATE_FILE, None, g.text("state_file"), g.opt_temp("default_c"))
    g.done()
    return start


def _read_case(sink: Sink, raw: Json, path: str) -> Case:
    """Read one case. Inputs: sink; raw; path. Outputs: Case."""
    f = Fields(sink, raw, path)
    cid, title = f.text("id"), f.opt_text("title")
    kind = f.word("kind", CASE_KINDS) or CaseKind.STEADY_SWEEP
    pose, flux, schedule = f.opt_text("pose"), f.opt_text("flux"), f.opt_text("schedule")
    attitude = f.word("attitude", ATTITUDES, False)
    beta = f.numbers("beta_deg", None, False)
    duty = f.numbers("duty", None, False)
    orientations = f.ints("orientations")
    at_raw = f.raw("at")
    at: tuple[PointRef, ...]
    if isinstance(at_raw, dict):
        at = (_read_point_ref(sink, at_raw, f.at("at")),)
    else:
        at = tuple(_read_point_ref(sink, item, p) for item, p in f.items("at"))
    charts: tuple[PointSel, ...] = ()
    start = STEADY_START
    duration_s: float | None = None
    orbits: int | None = None
    if kind is CaseKind.CYCLIC_SWEEP:
        charts = tuple(_read_chart(sink, item, p) for item, p in f.items("time_charts"))
    if kind is CaseKind.TRANSIENT:
        start = _read_start(f)
        hours = f.opt_number("duration_h")
        duration_s = None if hours is None else hours * 3600.0
        orbits = f.opt_integer("duration_orbits")
        if (duration_s is None) == (orbits is None):
            f.bad("duration_h", "given, or 'duration_orbits' given instead (exactly one)")
        for key, size in (("beta_deg", len(beta)), ("duty", len(duty)), ("at", len(at))):
            if size > 1:
                f.bad(key, "a single value in a transient")
        if len(orientations) > 1:
            f.bad("orientations", "a single value in a transient")
    case = Case(
        cid,
        title,
        kind,
        pose,
        attitude,
        flux,
        schedule,
        beta,
        duty,
        orientations,
        at,
        charts,
        start,
        duration_s,
        orbits,
        f.prov(),
    )
    f.done()
    return case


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
            prov = g.prov()
            temps = {}
            for flux in [key for key in g.data if key not in ("tag", "src", "note")]:
                temps[flux] = g.temp(flux)
            temp = BoundaryTemp(temps, prov)
            g.done()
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


def _read_bar(sink: Sink, raw: Json, path: str) -> BarSpec:
    """Read one ``bars`` entry. Inputs: sink; raw; path. Outputs: BarSpec."""
    f = Fields(sink, raw, path)
    bar = BarSpec(
        f.text("id"),
        f.opt_text("title"),
        f.texts("hot_cases", True),
        f.texts("cold_cases", True),
        f.prov(),
    )
    f.done()
    return bar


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
    cases = tuple(_read_case(sink, item, path) for item, path in f.items("cases"))
    bars = tuple(_read_bar(sink, item, path) for item, path in f.items("bars"))
    heatflow = tuple(_read_point_ref(sink, item, path) for item, path in f.items("heatflow"))
    f.done()
    return Environment(
        sink.source,
        name,
        description,
        frame,
        attitude,
        placement,
        mount,
        finishes,
        nodes,
        conductors,
        sky,
        reference,
        cases,
        bars,
        heatflow,
    )
