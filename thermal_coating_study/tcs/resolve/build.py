"""Graph + environment + pose + study + traced geometry -> resolved graph (spec 5.9).

Frames (notes R10, R20). A ``station`` environment gives ``sees``, ``sky``, ``earth_view``
and the radiation links in the attitude of ``reference_loads`` (XVV_POS when the file has
none); the sky split and the links do not depend on the attitude there (the regions turn
with the site). A ``free`` environment gives them at orientation 0, and the reference
loads at orientation 0 and at the orientation named by ``reference_loads`` (once if it is
0).

Reference loads. For each point (frame, beta) of ``reference_loads`` and each surface
(payload and near): the orbit-mean incident power per band (W = mean flux x net area),
the same with nothing in the way (``incident_clear``), and the power the surface absorbs
at each coating and life with reflections (R11: solar band = direct + albedo with
absorptances, infrared band = Earth infrared with emittances).

Rules raised here:
    - G8 (ERROR): an ``incident`` band above its ``incident_clear`` by more than
      ``G8_REL`` (1e-9) relative plus ``G8_ABS`` (1e-12 W). By construction (every weight
      is in [0, 1]) the difference is at most rounding, about 1e-15 relative; the allowance
      covers that and the summation order of the matrix products.
    - E3 (ERROR): absorbed plus lost differs from incident by more than 1e-9 relative, per
      band, at a reference point (``bookkeeping_error`` holds the largest value).

Functions: poses_used, reference_frame, reference_points, exchange_for, build_resolved.

Satisfies: spec 5.6 steps 5 to 8, 5.9, rules G8, E3 (reference points); notes R7, R10,
R11, R20.
"""

from dataclasses import dataclass

import numpy as np

from ..cases.envload import (
    Frames,
    LoadView,
    earth_views,
    free_frames,
    incident_loads,
    orbit_mean,
    prepare_view,
    station_frames,
)
from ..geometry.cache import GeometryResult
from ..geometry.checks import sky_agreement
from ..geometry.place import PlacedGeometry, SurfaceKind, kernel_regions
from ..geometry.shapes import ShapeKind, holes_area, shape_center, shape_normal, surface_area
from ..geometry.sky import sphere_shares, split_all
from ..inputs.env_schema import AttitudeKind, Case, Environment
from ..inputs.graph_schema import FixedFinish, Graph
from ..inputs.study_schema import Study
from ..types import Attitude, EnvParams, Finding, FloatArray, Severity
from .exchange import (
    Exchange,
    Life,
    build_exchange,
    g300_w_per_k,
    ir_links,
    surface_optics,
    surface_shares,
)
from .records import conductor_records, node_records, shape_word, surface_geometry, totals_record
from .resolved import (
    Bands,
    Checks,
    FileRef,
    JsonValue,
    RadEntry,
    ReferenceLoad,
    Resolved,
    ResolvedSurface,
    SkyShare,
)

G8_REL: float = 1e-9
G8_ABS: float = 1e-12
E3_REL: float = 1e-9
SEE_MIN: float = 1e-3
LIVES: tuple[Life, ...] = (Life.BOL, Life.EOL)


@dataclass(frozen=True, slots=True)
class RefPoint:
    """One frame of the reference loads. Fields: frames (Frames); attitude (str | None);
    orientation (int | None).
    """

    frames: Frames
    attitude: str | None
    orientation: int | None


@dataclass(frozen=True, slots=True, eq=False)
class BuildResult:
    """Output of ``build_resolved``.

    Fields: resolved (Resolved); exchange (Exchange): in the reference frame;
    findings (tuple[Finding, ...]): G8 and E3.
    """

    resolved: Resolved
    exchange: Exchange
    findings: tuple[Finding, ...]


def _case_pose(env: Environment, case: Case, depth: int = 0) -> str | None:
    """Pose of a case after inheritance through ``at``. Outputs: str | None."""
    if case.pose is not None or not case.at or depth > len(env.cases):
        return case.pose
    for other in env.cases:
        if other.id == case.at[0].case:
            return _case_pose(env, other, depth + 1)
    return None


def poses_used(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Poses the cases of an environment use, in first-use order.

    Inputs: graph; env. Outputs: tuple[str, ...]; every graph pose when no case names one.
    """
    out: list[str] = []
    for case in env.cases:
        pose = _case_pose(env, case)
        if pose is not None and pose in graph.poses and pose not in out:
            out.append(pose)
    return tuple(out) if out else tuple(graph.poses)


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
                finish="swept" if p.finish is None else p.finish,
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


def _fixed(graph: Graph, env: Environment) -> dict[str, FixedFinish]:
    """Fixed finishes of the graph and the environment merged. Outputs: dict."""
    out = dict(graph.finishes)
    out.update(env.finishes)
    return out


def _radiation(
    ex: Exchange, finishes: list[str | None], fixed: dict[str, FixedFinish], study: Study
) -> tuple[RadEntry, ...]:
    """Infrared links per coating merged by link id (emittance does not depend on life).

    Outputs: tuple[RadEntry, ...] sorted by id; a coating without the link gets 0.
    """
    per: dict[str, dict[str, float]] = {}
    ends: dict[str, tuple[str, str]] = {}
    for coating in study.coatings:
        _, eps = surface_optics(finishes, fixed, coating, Life.BOL)
        for link in ir_links(ex, eps):
            per.setdefault(link.name, {})[coating.id] = link.area_factor_m2
            ends[link.name] = (link.node_a, link.node_b)
    out: list[RadEntry] = []
    for name in sorted(per):
        ea = {c.id: per[name].get(c.id, 0.0) for c in study.coatings}
        g = {k: g300_w_per_k(v) for k, v in ea.items()}
        out.append(RadEntry(name, ends[name][0], ends[name][1], ea, g))
    return tuple(out)


def _flux_params(study: Study, flux: str) -> EnvParams:
    """EnvParams of a flux set. Inputs: study; flux. Outputs: EnvParams."""
    fs = study.flux_sets[flux]
    return EnvParams(fs.id, fs.solar_w_per_m2, fs.albedo, fs.olr_w_per_m2)


@dataclass(slots=True)
class _RefOut:
    """Accumulator of reference loads. Fields: rows; findings; worst (E3 relative error)."""

    rows: list[ReferenceLoad]
    findings: list[Finding]
    worst: float


def _g8(acc: _RefOut, obj: str, inc: FloatArray, clr: FloatArray, where: str) -> None:
    """Rule G8 on one surface. Inputs: acc; obj; inc, clr (FloatArray, (3,)); where."""
    bands = ("solar", "albedo", "earth_ir")
    for k in range(3):
        if inc[k] > clr[k] * (1.0 + G8_REL) + G8_ABS:
            message = (
                f"reference load {bands[k]} {inc[k]:.6g} W is above its incident_clear "
                f"{clr[k]:.6g} W at {where}; report this as a tool error."
            )
            acc.findings.append(Finding("G8", Severity.ERROR, obj, message))


def _reference_point(
    acc: _RefOut,
    ctx: tuple[PlacedGeometry, Exchange, Study, list[str | None], dict[str, FixedFinish]],
    point: RefPoint,
    view: LoadView,
    beta: float,
    flux: str,
) -> None:
    """Reference loads of one frame and beta (appends to ``acc``)."""
    placed, ex, study, finishes, fixed = ctx
    areas = ex.areas_m2
    loads = incident_loads(
        view,
        beta,
        _flux_params(study, flux),
        study.numerics.flux_steps_per_orbit,
        study.orbit.albedo_sza_correction,
        True,
    )
    if loads.clear is None:
        raise ValueError("internal: clear loads missing")
    inc = np.array(orbit_mean(loads.incident)) * areas[None, :]  # np.ndarray[float64, (3, S)]
    clr = np.array(orbit_mean(loads.clear)) * areas[None, :]  # np.ndarray[float64, (3, S)]
    n_s = len(ex.ids)
    absorbed: dict[tuple[str, str], FloatArray] = {}
    for coating in study.coatings:
        for life in LIVES:
            alpha, eps = surface_optics(finishes, fixed, coating, life)
            total = np.zeros(n_s)  # np.ndarray[float64, (S,)]
            for power, a in ((inc[0] + inc[1], alpha), (inc[2], eps)):
                shares = power @ surface_shares(ex, a)  # np.ndarray[float64, (S + K,)]
                total += shares[:n_s]
                scale = max(float(np.sum(power)), 1e-300)
                acc.worst = max(
                    acc.worst, abs(float(np.sum(shares)) - float(np.sum(power))) / scale
                )
            absorbed[(life.value.lower(), coating.id)] = total
    where = f"beta {beta:g} deg, flux {flux}"
    for i, p in enumerate(placed.surfaces):
        _g8(acc, p.obj, inc[:, i], clr[:, i], where)
        acc.rows.append(
            ReferenceLoad(
                flux=flux,
                attitude=point.attitude,
                orientation=point.orientation,
                beta_deg=beta,
                surface=p.surface.id,
                incident=Bands(float(inc[0, i]), float(inc[1, i]), float(inc[2, i])),
                incident_clear=Bands(float(clr[0, i]), float(clr[1, i]), float(clr[2, i])),
                absorbed={
                    life.value.lower(): {
                        c.id: float(absorbed[(life.value.lower(), c.id)][i]) for c in study.coatings
                    }
                    for life in LIVES
                },
            )
        )


def build_resolved(
    graph: Graph,
    env: Environment,
    study: Study,
    placed: PlacedGeometry,
    geo: GeometryResult,
    hashes: tuple[str, str],
) -> BuildResult:
    """Resolve one environment and pose.

    Inputs: graph; env; study; placed (PlacedGeometry of ``placed.pose``); geo
    (GeometryResult of that placement); hashes (tuple[str, str]): SHA-256 of the graph
    and environment files (R16).
    Outputs: BuildResult.
    Notes: assumes inputs without static ERROR findings; raises ValueError otherwise.
    """
    regions = kernel_regions(env)
    altitude = study.orbit.altitude_m
    ref = reference_frame(env)
    ex = exchange_for(placed, geo, env, ref.frames)
    view = prepare_view(geo.visibility, ref.frames, regions, altitude)
    finishes = [p.finish for p in placed.surfaces]
    fixed = _fixed(graph, env)
    acc = _RefOut([], [], 0.0)
    if env.reference_loads is not None:
        for point in reference_points(env):
            p_ex = ex if point is ref else exchange_for(placed, geo, env, point.frames)
            p_view = (
                view
                if point is ref
                else prepare_view(geo.visibility, point.frames, regions, altitude)
            )
            for beta in env.reference_loads.beta_deg:
                ctx = (placed, p_ex, study, finishes, fixed)
                _reference_point(acc, ctx, point, p_view, beta, env.reference_loads.flux)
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
            "rays_per_surface": tr.rays_per_surface,
            "seed": tr.seed,
            "visibility_directions": int(geo.visibility.directions.shape[0]),
            "geometry_key": geo.key,
        },
        totals=totals_record(graph, placed),
        nodes=tuple(node_records(graph, env, placed)),
        conductors=tuple(conductor_records(graph, env)),
        surfaces=tuple(_surfaces(placed, geo, ex, env, view)),
        sky=tuple(SkyShare(r.id, r.node, float(shares[k])) for k, r in enumerate(env.sky)),
        radiation=_radiation(ex, finishes, fixed, study),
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
