"""Records of the resolved graph that need no trace: nodes, conductors, totals and the
placed geometry of each surface (spec 5.9).

Non-obvious behaviour:
    - Node limits are written in deg C (``*_c``) and deg C per minute, as in graph files.
    - The ``mount`` conductor (payload mount node to the environment node) is listed after
      the graph's conductors and before the environment's; an environment without a
      ``mount`` lists none (adiabatic).
    - Areas are net areas (holes subtracted). The ``totals`` area ``area_m2`` sums the
      payload surfaces; near surfaces do not count.
    - ``temp_c`` of a boundary node is keyed by side (``high``, ``low``), in that order.
    - ``surface_geometry`` writes the placed kernel shape and its holes in the site frame
      for the viewer (rect: corner and edges; disc: centre, normal, radius; cylinder:
      centre, axis, radius, length, side).

Functions: node_records, conductor_records, totals_record, surface_geometry, shape_word.

Satisfies: spec 5.9.
"""

from ..geometry.place import PlacedGeometry, SurfaceKind
from ..geometry.shapes import CylinderSide, ShapeKind, Surface, surface_area
from ..geometry.shapes import Shape as KernelShape
from ..inputs.derive import (
    conductor_g_w_per_k,
    graph_totals,
    node_heat_capacity_j_per_k,
    node_mass_kg,
    parts_g_w_per_k,
)
from ..inputs.env_schema import Environment, EnvNodeKind
from ..inputs.graph_schema import ConductorDef, Graph, Limits, Material
from ..types import FloatArray, Side, k_to_c
from .resolved import JsonValue, ResolvedConductor, ResolvedNode, coord, sig


def node_areas(placed: PlacedGeometry) -> dict[str, float]:
    """Net radiating area per node. Inputs: placed. Outputs: dict[str, float], m^2."""
    out: dict[str, float] = {}
    for p in placed.surfaces:
        out[p.node] = out.get(p.node, 0.0) + surface_area(p.surface)
    return out


def _limits(limits: Limits | None) -> dict[str, float]:
    """Limits in deg C. Inputs: limits. Outputs: dict[str, float]."""
    if limits is None:
        return {}
    out: dict[str, float] = {}
    pairs = (
        ("cold_survival_c", limits.cold_survival_k),
        ("cold_operating_c", limits.cold_operating_k),
        ("hot_operating_c", limits.hot_operating_k),
        ("hot_survival_c", limits.hot_survival_k),
    )
    for key, value in pairs:
        if value is not None:
            out[key] = k_to_c(value)
    if limits.max_rate_k_per_s is not None:
        out["max_rate_c_per_min"] = limits.max_rate_k_per_s * 60.0
    return out


def _side_temps_c(temps_k: dict[Side, float]) -> dict[str, float]:
    """Boundary temperatures by side word in deg C, ``high`` before ``low``.

    Inputs: temps_k (dict[Side, float]): K by side. Outputs: dict[str, float].
    """
    return {s.value.lower(): k_to_c(temps_k[s]) for s in (Side.HIGH, Side.LOW) if s in temps_k}


def node_records(graph: Graph, env: Environment, placed: PlacedGeometry) -> list[ResolvedNode]:
    """Payload nodes, then environment nodes.

    Inputs: graph; env; placed (for areas). Outputs: list[ResolvedNode].
    """
    areas = node_areas(placed)
    out: list[ResolvedNode] = []
    for n in graph.nodes:
        power = {mode: w for row in graph.power if row.node == n.id for mode, w in row.w.items()}
        out.append(
            ResolvedNode(
                id=n.id,
                kind="diffusion",
                origin="payload",
                label=n.label,
                group=n.group,
                mass_kg=node_mass_kg(n, graph.materials),
                c_j_per_k=node_heat_capacity_j_per_k(n, graph.materials),
                area_m2=areas.get(n.id, 0.0),
                power_w=power,
                limits=_limits(n.limits),
                temp_c={},
            )
        )
    for e in env.nodes:
        boundary = e.kind is EnvNodeKind.BOUNDARY
        temps = {} if e.temp is None else _side_temps_c(e.temp.temps_k)
        out.append(
            ResolvedNode(
                id=e.id,
                kind="boundary" if boundary else "diffusion",
                origin="environment",
                label=e.label,
                group=None,
                mass_kg=None,
                c_j_per_k=None if boundary else e.heat_capacity_j_per_k,
                area_m2=areas.get(e.id, 0.0),
                power_w={},
                limits={},
                temp_c=temps,
            )
        )
    return out


def _conductor(cond: ConductorDef, materials: dict[str, Material]) -> ResolvedConductor:
    """One conductor record. Inputs: cond; materials. Outputs: ResolvedConductor."""
    switch: dict[str, JsonValue] | None = None
    if cond.switch is not None:
        s = cond.switch
        switch = {
            "g_on_w_per_k": sig(s.g_on_w_per_k),
            "g_off_w_per_k": sig(s.g_off_w_per_k),
            "on_above_c": sig(k_to_c(s.on_above_k)),
            "off_below_c": sig(k_to_c(s.off_below_k)),
            "sense": s.sense.value.lower(),
            "q_max_w": None if s.q_max_w is None else sig(s.q_max_w),
            "starts_on": s.starts_on,
        }
        return ResolvedConductor(cond.id, cond.a, cond.b, None, (), switch)
    parts = parts_g_w_per_k(cond, materials)
    return ResolvedConductor(
        cond.id, cond.a, cond.b, conductor_g_w_per_k(cond, materials), parts, None
    )


def conductor_records(graph: Graph, env: Environment) -> list[ResolvedConductor]:
    """Graph conductors, the mount, environment conductors.

    Inputs: graph; env. Outputs: list[ResolvedConductor].
    """
    out = [_conductor(c, graph.materials) for c in graph.conductors]
    if env.mount is not None and graph.mount is not None:
        out.append(
            ResolvedConductor(
                "mount", graph.mount.node, env.mount.to, env.mount.g_w_per_k, (), None
            )
        )
    out += [_conductor(c, graph.materials) for c in env.conductors]
    return out


def totals_record(graph: Graph, placed: PlacedGeometry) -> dict[str, JsonValue]:
    """The ``totals`` block. Inputs: graph; placed. Outputs: dict[str, JsonValue]."""
    t = graph_totals(graph)
    area = sum(surface_area(p.surface) for p in placed.surfaces if p.kind is SurfaceKind.PAYLOAD)
    return {
        "mass_kg": sig(t.mass_kg),
        "c_j_per_k": sig(t.c_j_per_k),
        "area_m2": sig(area),
        "power_w": {k: sig(v) for k, v in t.power_w.items()},
    }


def shape_word(shape: KernelShape) -> str:
    """``rect``, ``disc`` or ``cylinder``. Inputs: shape. Outputs: str."""
    if shape.kind is ShapeKind.RECT:
        return "rect"
    if shape.kind is ShapeKind.DISC:
        return "disc"
    return "cylinder"


def _v(values: FloatArray) -> JsonValue:
    """Vector to JSON at 1e-9. Inputs: values (FloatArray, (3,)). Outputs: JsonValue."""
    return [coord(float(x)) for x in values]


def shape_record(shape: KernelShape) -> dict[str, JsonValue]:
    """A kernel shape as JSON. Inputs: shape. Outputs: dict[str, JsonValue]."""
    if shape.kind is ShapeKind.RECT:
        return {
            "shape": "rect",
            "corner_m": _v(shape.corner),
            "edge_u_m": _v(shape.edge_u),
            "edge_v_m": _v(shape.edge_v),
        }
    if shape.kind is ShapeKind.DISC:
        return {
            "shape": "disc",
            "center_m": _v(shape.center),
            "normal": _v(shape.normal),
            "radius_m": coord(shape.radius_m),
        }
    return {
        "shape": "cylinder",
        "center_m": _v(shape.center),
        "axis": _v(shape.axis),
        "radius_m": coord(shape.radius_m),
        "length_m": coord(shape.length_m),
        "side": "out" if shape.side is CylinderSide.OUT else "in",
    }


def surface_geometry(surface: Surface) -> dict[str, JsonValue]:
    """The placed shape of a surface and its holes. Inputs: surface. Outputs: dict."""
    out = shape_record(surface.shape)
    out["holes"] = [shape_record(h) for h in surface.holes]
    return out
