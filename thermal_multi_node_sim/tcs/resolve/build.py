"""Graph + environment + pose + study + traced geometry -> resolved graph (spec 5.9).

Frames (notes R10, R20). A ``station`` environment gives ``sees``, ``sky``, ``earth_view``
and the radiation links in the attitude of ``reference_loads`` (XVV_POS when the file has
none); the sky split and the links do not depend on the attitude there (the regions turn
with the site). A ``free`` environment gives them at orientation 0, and the reference
loads at orientation 0 and at the orientation named by ``reference_loads`` (once if it is
0).

Reference loads (and rules G8 and E3) are computed by ``refloads``; this module raises
the E3 finding from their largest bookkeeping error. The first reference point is the
reference frame itself; its exchange is reused (by index), not rebuilt. The load views
come from an ``envload.ViewStore`` keyed by the frame key (``frame_key``), so the first
reference point gets the view of the reference frame, and a store the caller passes in
(``run``, ``heatflow``) hands the same views to the ``Assembler``s of the solve.

Poses (``poses_used``): the poses an environment declares (``poses``), else every pose of
the graph. The radiation links use the emittances of the finishes, which do not change
with life. The ``numerics`` block takes the trace settings from ``GeometryConfig``; the
flux samples per orbit of the reference loads come from ``LoadsConfig``.

Functions: poses_used, finish_table, reference_frame, reference_points, frame_key,
exchange_for, build_resolved.

Satisfies: spec 5.6 steps 5 to 8, 5.9, rules G8, E3 (reference points); notes R7, R10,
R11, R20.
"""

from dataclasses import dataclass

import numpy as np

from ..cases.envload import (
    FrameKey,
    Frames,
    LoadView,
    ViewStore,
    earth_views,
    free_frames,
    station_frames,
)
from ..geometry.cache import GeometryResult
from ..geometry.checks import sky_agreement
from ..geometry.place import PlacedGeometry, SurfaceKind, kernel_regions
from ..geometry.shapes import ShapeKind, holes_area, shape_center, shape_normal, surface_area
from ..geometry.sky import sphere_shares, split_all
from ..inputs.env_schema import AttitudeKind, Environment
from ..inputs.graph_schema import Finish, Graph
from ..inputs.study_schema import Study
from ..settings import GeometryConfig, LoadsConfig
from ..types import Attitude, Finding, FloatArray, Severity
from .exchange import (
    Exchange,
    Life,
    build_exchange,
    g300_w_per_k,
    ir_links,
    surface_optics,
)
from .records import conductor_records, node_records, shape_word, surface_geometry, totals_record
from .refloads import E3_REL, RefContext, RefOut, RefPoint, reference_point
from .resolved import (
    Checks,
    FileRef,
    JsonValue,
    RadEntry,
    Resolved,
    ResolvedSurface,
    SkyShare,
)

SEE_MIN: float = 1e-3


@dataclass(frozen=True, slots=True, eq=False)
class BuildResult:
    """Output of ``build_resolved``.

    Fields: resolved (Resolved); exchange (Exchange): in the reference frame;
    findings (tuple[Finding, ...]): G8 and E3.
    """

    resolved: Resolved
    exchange: Exchange
    findings: tuple[Finding, ...]


def poses_used(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Poses that can occur in an environment.

    Inputs: graph (Graph); env (Environment).
    Outputs: tuple[str, ...]: ``env.poses`` in file order when the environment declares
        them, else every pose of the graph in file order.
    """
    if env.poses is not None:
        return tuple(env.poses)
    return tuple(graph.poses)


def reference_frame(env: Environment) -> RefPoint:
    """The frame ``sees``, ``sky``, ``earth_view`` and the links are given in.

    Inputs: env. Outputs: RefPoint.
    """
    if env.attitude.kind is AttitudeKind.FREE:
        return RefPoint(free_frames(0), None, 0)
    ref = env.reference_loads
    att = ref.attitude if ref is not None and ref.attitude is not None else Attitude.XVV_POS
    return RefPoint(station_frames(att), att.value, None)


def reference_points(env: Environment) -> tuple[RefPoint, ...]:
    """Frames of the reference loads (R20). Inputs: env. Outputs: tuple[RefPoint, ...]."""
    first = reference_frame(env)
    ref = env.reference_loads
    if env.attitude.kind is not AttitudeKind.FREE or ref is None or not ref.orientation:
        return (first,)
    return first, RefPoint(free_frames(ref.orientation), None, ref.orientation)


def frame_key(point: RefPoint) -> FrameKey:
    """View-store frame key of a reference point, as ``Assembler.frames`` gives it.

    Inputs: point (RefPoint). Outputs: FrameKey: ``("A", attitude value)`` for a station
        frame, else ``("O", orientation)`` (orientation 0 when it has none).
    """
    if point.attitude is not None:
        return "A", point.attitude
    return "O", point.orientation if point.orientation is not None else 0


def exchange_for(
    placed: PlacedGeometry, geo: GeometryResult, env: Environment, frames: Frames
) -> Exchange:
    """Full exchange matrix of a placed geometry in one frame.

    Inputs: placed; geo (its trace and map); env (for the regions); frames.
    Outputs: Exchange.
    """
    regions = kernel_regions(env)
    split = split_all(geo.visibility, frames.r_site_to_station, regions)  # (S, 1 + R)
    return build_exchange(
        [p.surface.id for p in placed.surfaces],
        [p.node for p in placed.surfaces],
        geo.trace.areas_m2,
        geo.trace.final,
        split,
        [r.node for r in env.sky],
    )


def _sees(ex: Exchange, i: int) -> tuple[tuple[str, float], ...]:
    """``sees`` of one surface: targets >= 0.001, largest first, always space. Outputs: tuple."""
    n_s = len(ex.ids)
    names = (*ex.ids, *ex.sinks)
    values: dict[str, float] = {}
    for j, name in enumerate(names):
        value = float(ex.f[i, j])
        if j >= n_s or value >= SEE_MIN:
            values[name] = values.get(name, 0.0) + value
    kept = [(k, v) for k, v in values.items() if v >= SEE_MIN or k == "space"]
    return tuple(sorted(kept, key=lambda kv: (-kv[1], kv[0])))


def _surfaces(
    placed: PlacedGeometry, geo: GeometryResult, ex: Exchange, env: Environment, view: LoadView
) -> list[ResolvedSurface]:
    """Surface records in the reference frame. Outputs: list[ResolvedSurface]."""
    seen, clear = earth_views(view)
    n_s = len(placed.surfaces)
    split = split_all(geo.visibility, view.frames.r_site_to_station, view.regions)
    escaped = geo.trace.final[:, n_s]  # np.ndarray[float64, (S,)]
    out: list[ResolvedSurface] = []
    for i, p in enumerate(placed.surfaces):
        shape = p.surface.shape
        normal: tuple[float, float, float] | None = None
        axis: tuple[float, float, float] | None = None
        if shape.kind is ShapeKind.CYLINDER:
            axis = _t(shape.axis)
        else:
            normal = _t(shape_normal(shape))
        sky = tuple((r.id, float(escaped[i] * split[i, 1 + k])) for k, r in enumerate(env.sky))
        out.append(
            ResolvedSurface(
                id=p.surface.id,
                node=p.node,
                origin="payload" if p.kind is SurfaceKind.PAYLOAD else "near",
                shape=shape_word(shape),
                normal=normal,
                axis=axis,
                center_m=_t(shape_center(shape)),
                area_m2=surface_area(p.surface),
                holes_m2=holes_area(p.surface),
                finish=p.finish,
                back_hit=float(geo.trace.back_hit[i]),
                sees=_sees(ex, i),
                space_fraction=float(ex.f[i, n_s]),
                sky=sky,
                earth_view=float(seen[i]),
                earth_view_clear=float(clear[i]),
                geometry=surface_geometry(p.surface),
            )
        )
    return out


def _t(values: FloatArray) -> tuple[float, float, float]:
    """3-tuple of a vector. Inputs: values (FloatArray, (3,)). Outputs: tuple."""
    return float(values[0]), float(values[1]), float(values[2])


def finish_table(graph: Graph, env: Environment) -> dict[str, Finish]:
    """Finishes of the graph and the environment merged (the environment's win a clash).

    Inputs: graph (Graph); env (Environment). Outputs: dict[str, Finish].
    """
    out = dict(graph.finishes)
    out.update(env.finishes)
    return out


def _radiation(
    ex: Exchange, finishes: tuple[str, ...], table: dict[str, Finish]
) -> tuple[RadEntry, ...]:
    """Infrared links of the finishes (emittance does not depend on life).

    Inputs: ex (Exchange); finishes (tuple[str, ...]): finish id per surface; table.
    Outputs: tuple[RadEntry, ...] sorted by id.
    """
    _, eps = surface_optics(finishes, table, Life.BOL)
    links = sorted(ir_links(ex, eps), key=lambda link: link.name)
    return tuple(
        RadEntry(
            link.name,
            link.node_a,
            link.node_b,
            link.area_factor_m2,
            g300_w_per_k(link.area_factor_m2),
        )
        for link in links
    )


def build_resolved(
    graph: Graph,
    env: Environment,
    study: Study,
    placed: PlacedGeometry,
    geo: GeometryResult,
    hashes: tuple[str, str],
    geometry_cfg: GeometryConfig,
    loads_cfg: LoadsConfig,
    views: ViewStore | None = None,
) -> BuildResult:
    """Resolve one environment and pose.

    Inputs: graph; env; study; placed (PlacedGeometry of ``placed.pose``); geo
    (GeometryResult of that placement); hashes (tuple[str, str]): SHA-256 of the graph
    and environment files (R16); geometry_cfg (GeometryConfig): written to
    ``numerics``; loads_cfg (LoadsConfig): flux samples per orbit; views (ViewStore |
    None): the load views of the command; None for a private store.
    Outputs: BuildResult.
    Notes: assumes inputs without static ERROR findings; raises ValueError otherwise. The
    first reference point is always the frame of ``reference_frame`` (a new object with
    the same rotations), so its exchange is the one built for the reference frame, reused
    by index, and its view comes from the store under the same key: ``exchange_for`` and
    ``prepare_view`` run once per distinct frame (``prepare_view`` not at all when the
    store already holds the view).
    """
    regions = kernel_regions(env)
    altitude = study.orbit.altitude_m
    store = views if views is not None else ViewStore()
    ref = reference_frame(env)
    ex = exchange_for(placed, geo, env, ref.frames)

    def view_of(point: RefPoint) -> LoadView:
        """The stored view of a frame. Inputs: point (RefPoint). Outputs: LoadView."""
        key = frame_key(point)
        return store.view(geo.key, key, env.name, geo.visibility, point.frames, regions, altitude)

    view = view_of(ref)
    finishes = tuple(p.finish for p in placed.surfaces)
    table = finish_table(graph, env)
    acc = RefOut([], [], 0.0)
    if env.reference_loads is not None:
        for k, point in enumerate(reference_points(env)):
            p_ex = ex if k == 0 else exchange_for(placed, geo, env, point.frames)
            p_view = view_of(point)
            steps = loads_cfg.flux_steps_per_orbit
            ctx = RefContext(placed, p_ex, study, finishes, table, steps)
            for beta in env.reference_loads.beta_deg:
                reference_point(acc, ctx, point, p_view, beta, env.reference_loads.flux)
    if acc.worst > E3_REL:
        message = (
            f"absorbed plus lost differs from incident by {acc.worst:.2e} (relative) at a "
            "reference point; report this as a tool error."
        )
        acc.findings.append(Finding("E3", Severity.ERROR, f"{env.source}:(geometry)", message))
    shares = sphere_shares(regions) if regions else np.zeros(0)
    frame: dict[str, JsonValue] = (
        {"attitude": ref.attitude} if ref.attitude is not None else {"orientation": ref.orientation}
    )
    tr = geo.trace
    resolved = Resolved(
        graph=FileRef(graph.name, hashes[0]),
        environment=FileRef(env.name, hashes[1]),
        pose=placed.pose,
        frame=frame,
        numerics={
            "rays_per_surface": geometry_cfg.rays_per_surface,
            "ray_seed": geometry_cfg.ray_seed,
            "visibility_directions": geometry_cfg.visibility_directions,
            "visibility_points_per_surface": geometry_cfg.visibility_points_per_surface,
            "geometry_key": geo.key,
        },
        totals=totals_record(graph, placed),
        nodes=tuple(node_records(graph, env, placed)),
        conductors=tuple(conductor_records(graph, env)),
        surfaces=tuple(_surfaces(placed, geo, ex, env, view)),
        sky=tuple(SkyShare(r.id, r.node, float(shares[k])) for k, r in enumerate(env.sky)),
        radiation=_radiation(ex, finishes, table),
        reference_loads=tuple(acc.rows),
        checks=Checks(
            row_sum_error=tr.row_sum_error,
            reciprocity_error=tr.reciprocity_error,
            largest_move_from_raw=tr.largest_move_from_raw,
            sky_agreement=sky_agreement(placed, geo),
            max_back_hit=float(np.max(tr.back_hit)) if tr.back_hit.size else 0.0,
            bookkeeping_error=acc.worst,
        ),
    )
    return BuildResult(resolved, ex, tuple(acc.findings))
