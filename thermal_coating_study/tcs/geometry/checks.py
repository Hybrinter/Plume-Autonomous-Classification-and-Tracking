"""Geometry rules of spec 5.14: G1 to G4 and K4 before the trace, G5 to G7 and K5 after it.

Static rules (``static_checks``, per environment and every pose used):
    - G1 (ERROR): every written shape builds (``place.kernel_shape``): an aligned rectangle
      with a signed axis-name normal, one plane value and two ordered spans; a tilted
      rectangle with non-zero perpendicular edges; a disc or cylinder with a positive
      radius (and length) and a written normal or axis of unit length (to 1e-6); a mount
      footprint with one plane value; a pose or placement axis that is not zero. With any
      G1 finding the other rules are skipped (nothing can be placed).
    - G2 (ERROR): a hole is flat, its parent is flat, and it lies in the parent's plane
      and inside it (``holes.hole_problem``) in every pose used; holes of one surface do
      not overlap. One finding per problem, listing the poses where it occurs.
    - G3 (ERROR): two flat surfaces in one plane facing the same way overlap after holes.
    - G4 (WARN): a payload coordinate (written, body frame) beyond +/- 5 m; a net area below
      1e-6 m^2. A net area of zero or less is an ERROR under G4 (the trace cannot start a
      ray on it).
    - K4 (WARN): a near surface whose sample points all lie farther than 5 m from the box
      around the payload surfaces. It uses the base 36-point layout (refinement 1) and the
      corners whatever ``visibility_points_per_surface`` is, so the warning does not
      depend on a numerical setting.

Overlap areas and the coplanar test are in ``overlap.py``.

Traced rules (``traced_checks``, per environment over the poses used):
    - G5 (ERROR): the back-hit fraction of an emitting surface above ``max_back_hit``,
      naming the surface whose back is struck most.
    - G6 (ERROR): a row sum or reciprocity error above 1e-9, or a near-surface row that
      needs an escaped share below -1e-6; (WARN) the closure moved a factor by more than
      ``move_tol`` (``geometry_check_tol`` of ``configs/checks.json``), naming the row
      and column.
    - G7 (WARN): emitting surfaces only (R29): escaped fraction from the map and from the
      trace differ by more than ``g7_tol``.
    - K5 (INFO): a near surface that no payload surface sees with 0.001 or more in any pose.

Satisfies: spec 5.14 rules G1 to G7, K4, K5; notes R29, R30.
"""

import math
from collections.abc import Sequence

import numpy as np

from ..inputs.env_schema import Environment
from ..inputs.graph_schema import Graph, Rotation
from ..inputs.graph_schema import Surface as WrittenSurface
from ..inputs.shape_schema import Cylinder, Direction, Disc, Shape
from ..types import Finding, Severity
from .cache import GeometryResult
from .holes import hole_problem
from .overlap import coplanar_same_side, corner_points, counts, overlap_area
from .place import (
    FOOTPRINT_ID,
    PlacedGeometry,
    SurfaceKind,
    footprint_rect,
    kernel_shape,
    placed_shapes,
)
from .sampling import visibility_points
from .shapes import (
    FlatShape,
    ShapeKind,
    Surface,
    shape_area,
)
from .visibility import map_escaped_fraction

LIMIT_M: float = 5.0
MIN_AREA_M2: float = 1e-6
UNIT_TOL: float = 1e-6
CLOSURE_TOL: float = 1e-9
NEAR_NEG_TOL: float = 1e-6
SEE_MIN: float = 1e-3
G5_TEXT = "add a hole, add the missing face, or remove a contact face"


def _finding(rule: str, severity: Severity, obj: str, message: str) -> Finding:
    """Build a finding. Inputs: rule, severity, obj, message. Outputs: Finding."""
    return Finding(rule, severity, obj, message)


def _unit_problem(direction: Direction, what: str) -> str | None:
    """G1 for a written vector. Inputs: direction; what (str). Outputs: str | None."""
    if direction.axis is not None:
        return None
    norm = math.sqrt(sum(c * c for c in direction.vector))
    if not math.isfinite(norm) or abs(norm - 1.0) > UNIT_TOL:
        return f"the {what} {list(direction.vector)} is not a unit vector; write a unit vector"
    return None


def shape_g1(shape: Shape) -> str | None:
    """Why a written shape fails rule G1, or None.

    Inputs: shape (Shape). Outputs: str | None.
    """
    problem: str | None = None
    if isinstance(shape, Disc):
        problem = _unit_problem(shape.normal, "normal")
    elif isinstance(shape, Cylinder):
        problem = _unit_problem(shape.axis, "axis")
    if problem is not None:
        return problem
    try:
        kernel_shape(shape)
    except ValueError as exc:
        return str(exc)
    return None


def _written_surfaces(graph: Graph, env: Environment) -> list[tuple[str, WrittenSurface]]:
    """Every written surface with its object id. Inputs: graph; env. Outputs: list."""
    out = [
        (f"{graph.source}:nodes[{n.id}].surfaces[{s.id}]", s)
        for n in graph.nodes
        for s in n.surfaces
    ]
    out += [
        (f"{env.source}:nodes[{n.id}].surfaces[{s.id}]", s) for n in env.nodes for s in n.surfaces
    ]
    return out


def _rotations(graph: Graph, env: Environment) -> list[tuple[str, Rotation]]:
    """Every pose move and placement rotation with its object id. Outputs: list."""
    out = [
        (f"{graph.source}:poses.{pid}.moves[{k}]", rot)
        for pid, pose in graph.poses.items()
        for k, rot in enumerate(pose.moves)
    ]
    out += [(f"{env.source}:placement.rotate[{k}]", r) for k, r in enumerate(env.placement.rotate)]
    return out


def check_g1(graph: Graph, env: Environment) -> list[Finding]:
    """Rule G1 on every written shape, the footprint and every rotation axis.

    Inputs: graph (Graph); env (Environment). Outputs: list[Finding].
    """
    out: list[Finding] = []
    for obj, s in _written_surfaces(graph, env):
        problem = shape_g1(s.shape)
        if problem is not None:
            out.append(_finding("G1", Severity.ERROR, obj, f"shape is not well formed: {problem}."))
    if graph.mount is not None and graph.mount.footprint is not None:
        try:
            footprint_rect(graph.mount.footprint)
        except ValueError as exc:
            obj = f"{graph.source}:mount.footprint"
            out.append(_finding("G1", Severity.ERROR, obj, f"shape is not well formed: {exc}."))
    for obj, rot in _rotations(graph, env):
        v = rot.axis.vector
        if not all(math.isfinite(c) for c in v) or math.sqrt(sum(c * c for c in v)) == 0.0:
            out.append(_finding("G1", Severity.ERROR, obj, "the axis is zero; give an axis."))
    return out


def _pose_problems(
    graph: Graph, env: Environment, pose: str, objs: dict[str, str]
) -> list[tuple[str, str, str]]:
    """G2 and G3 problems in one pose as (rule, obj, message) without the pose.

    Inputs: graph; env; pose (str); objs (dict[str, str]): object id per surface id.
    Outputs: list[tuple[str, str, str]].
    """
    shapes = placed_shapes(graph, env, pose)
    written = [s for _o, s in _written_surfaces(graph, env)]
    out: list[tuple[str, str, str]] = []
    surfaces: list[Surface] = []
    for s in written:
        holes: list[FlatShape] = []
        for hid in s.masked_by:
            hole = shapes[hid]
            if hole.kind is ShapeKind.CYLINDER:
                out.append(("G2", objs[s.id], f"hole '{hid}' is a cylinder; a hole must be flat"))
                continue
            problem = hole_problem(shapes[s.id], hole)
            if problem is not None:
                out.append(("G2", objs[s.id], f"hole '{hid}': {problem}"))
                continue
            holes.append(hole)
        for i in range(len(holes)):
            for j in range(i + 1, len(holes)):
                h1, h2 = Surface("h1", holes[i]), Surface("h2", holes[j])
                area = overlap_area(h1, h2)
                if counts(area, shape_area(holes[i]), shape_area(holes[j])):
                    names = f"'{s.masked_by[i]}' and '{s.masked_by[j]}'"
                    out.append(("G2", objs[s.id], f"holes {names} overlap by {area:.3g} m^2"))
        surfaces.append(Surface(s.id, shapes[s.id], tuple(holes)))
    for i in range(len(surfaces)):
        for j in range(i + 1, len(surfaces)):
            a, b = surfaces[i], surfaces[j]
            if not coplanar_same_side(a.shape, b.shape):
                continue
            area = overlap_area(a, b)
            if counts(area, shape_area(a.shape), shape_area(b.shape)):
                message = (
                    f"overlaps '{b.id}' in the same plane and facing the same way by "
                    f"{area:.3g} m^2; make one a hole of the other (masked_by) or move it"
                )
                out.append(("G3", objs[a.id], message))
    return out


def _g4_k4(graph: Graph, env: Environment, pose: str) -> list[Finding]:
    """Rules G4 and K4 in one pose. Inputs: graph; env; pose. Outputs: list[Finding]."""
    out: list[Finding] = []
    shapes = placed_shapes(graph, env, pose)
    for node in graph.nodes:
        for s in node.surfaces:
            pts = corner_points(kernel_shape(s.shape))
            if float(np.max(np.abs(pts))) > LIMIT_M:
                obj = f"{graph.source}:nodes[{node.id}].surfaces[{s.id}]"
                message = f"a coordinate lies beyond +/- {LIMIT_M} m; check the units (metres)."
                out.append(_finding("G4", Severity.WARN, obj, message))
    for obj, s in _written_surfaces(graph, env):
        area = shape_area(shapes[s.id]) - sum(shape_area(shapes[h]) for h in s.masked_by)
        if area <= 0.0:
            message = "no area is left after the holes; remove the surface or its holes."
            out.append(_finding("G4", Severity.ERROR, obj, message))
        elif area < MIN_AREA_M2:
            message = f"net area {area:.3g} m^2 is below {MIN_AREA_M2} m^2; check the sizes."
            out.append(_finding("G4", Severity.WARN, obj, message))
    payload = [shapes[s.id] for n in graph.nodes for s in n.surfaces]
    if not payload:
        return out
    every = np.concatenate([corner_points(p) for p in payload])  # np.ndarray[float64, (M, 3)]
    lo, hi = np.min(every, axis=0), np.max(every, axis=0)
    for env_node in env.nodes:
        for s in env_node.surfaces:
            pts = np.concatenate(
                [
                    visibility_points(Surface(s.id, shapes[s.id]), 1).points,
                    corner_points(shapes[s.id]),
                ]
            )
            gap = np.maximum(np.maximum(lo - pts, pts - hi), 0.0)  # np.ndarray[float64, (M, 3)]
            if float(np.min(np.linalg.norm(gap, axis=1))) > LIMIT_M:
                obj = f"{env.source}:nodes[{env_node.id}].surfaces[{s.id}]"
                message = (
                    f"lies farther than {LIMIT_M} m from the payload; enter it as a sky region."
                )
                out.append(_finding("K4", Severity.WARN, obj, message))
    return out


def static_checks(graph: Graph, env: Environment, poses: Sequence[str]) -> list[Finding]:
    """Rules G1 to G4 and K4 for one environment over the poses used.

    Inputs: graph (Graph); env (Environment); poses (Sequence[str]): pose ids used by
    the cases. Outputs: list[Finding]; duplicates across poses are merged.
    """
    out = check_g1(graph, env)
    if out:
        return out
    objs = {s.id: obj for obj, s in _written_surfaces(graph, env)}
    if graph.mount is not None and graph.mount.footprint is not None:
        objs[FOOTPRINT_ID] = f"{graph.source}:mount.footprint"
    seen: dict[tuple[str, str, str], list[str]] = {}
    for pose in poses:
        for key in _pose_problems(graph, env, pose, objs):
            seen.setdefault(key, []).append(pose)
    for (rule, obj, message), where in seen.items():
        text = f"{message} (pose {', '.join(where)}); fix the shape or the hole."
        out.append(_finding(rule, Severity.ERROR, obj, text))
    merged: list[Finding] = []
    for pose in poses:
        for f in _g4_k4(graph, env, pose):
            if f not in merged:
                merged.append(f)
    return out + merged


def _g5(placed: PlacedGeometry, geo: GeometryResult, max_back_hit: float) -> list[Finding]:
    """Rule G5 for one pose. Inputs: placed; geo; max_back_hit. Outputs: list[Finding]."""
    out: list[Finding] = []
    tr = geo.trace
    for i, p in enumerate(placed.surfaces):
        if p.kind is SurfaceKind.NEAR or float(tr.back_hit[i]) <= max_back_hit:
            continue
        j = int(tr.worst_back_hit[i])
        other = placed.surfaces[j].surface.id if j >= 0 else "(unknown)"
        message = (
            f"{tr.back_hit[i]:.4f} of its rays first hit the back of a surface, most of them "
            f"the back of '{other}' ({tr.back_hit_pairs[i, j]:.4f}) in pose '{placed.pose}'; "
            f"{G5_TEXT}."
        )
        out.append(_finding("G5", Severity.ERROR, p.obj, message))
    return out


def _g6(
    placed: PlacedGeometry, geo: GeometryResult, env_obj: str, move_tol: float
) -> list[Finding]:
    """Rule G6 for one pose. Inputs: placed; geo; env_obj; move_tol. Outputs: list[Finding]."""
    out: list[Finding] = []
    tr = geo.trace
    pose = placed.pose
    if tr.row_sum_error > CLOSURE_TOL or tr.reciprocity_error > CLOSURE_TOL:
        message = (
            f"view factors in pose '{pose}' do not close (row sum error {tr.row_sum_error:.2e}, "
            f"reciprocity error {tr.reciprocity_error:.2e}); check for enclosed surfaces."
        )
        out.append(_finding("G6", Severity.ERROR, env_obj, message))
    for i, p in enumerate(placed.surfaces):
        value = float(tr.near_escape_raw[i])
        if p.kind is SurfaceKind.NEAR and value < -NEAR_NEG_TOL:
            message = (
                f"its view of the payload in pose '{pose}' sums above 1 (escaped share "
                f"{value:.2e}); the payload surfaces facing it overlap or are too large."
            )
            out.append(_finding("G6", Severity.ERROR, p.obj, message))
    moved = np.abs(tr.final - tr.raw)  # np.ndarray[float64, (S, S + 1)]
    flat = int(np.argmax(moved))
    i, j = flat // moved.shape[1], flat % moved.shape[1]
    if float(moved[i, j]) > move_tol:
        target = placed.surfaces[j].surface.id if j < len(placed.surfaces) else "escaped"
        message = (
            f"closure moved its view factor to '{target}' by {moved[i, j]:.4f} in pose "
            f"'{pose}' (above {move_tol}); raise rays_per_surface or check the geometry."
        )
        out.append(_finding("G6", Severity.WARN, placed.surfaces[i].obj, message))
    return out


def _g7(placed: PlacedGeometry, geo: GeometryResult, g7_tol: float) -> list[Finding]:
    """Rule G7 for one pose. Inputs: placed; geo; g7_tol. Outputs: list[Finding]."""
    out: list[Finding] = []
    n_s = len(placed.surfaces)
    diff = map_escaped_fraction(geo.visibility) - geo.trace.final[:, n_s]  # (S,)
    for i, p in enumerate(placed.surfaces):
        if p.kind is SurfaceKind.PAYLOAD and abs(float(diff[i])) > g7_tol:
            message = (
                f"escaped fraction from the visibility map and from the trace differ by "
                f"{diff[i]:+.4f} in pose '{placed.pose}' (above {g7_tol}); raise "
                "visibility_directions or rays_per_surface."
            )
            out.append(_finding("G7", Severity.WARN, p.obj, message))
    return out


def sky_agreement(placed: PlacedGeometry, geo: GeometryResult) -> float:
    """Largest |map escaped - trace escaped| over emitting surfaces (rule G7 value).

    Inputs: placed; geo. Outputs: float.
    """
    n_s = len(placed.surfaces)
    diff = np.abs(map_escaped_fraction(geo.visibility) - geo.trace.final[:, n_s])  # (S,)
    emitting = np.array([p.kind is SurfaceKind.PAYLOAD for p in placed.surfaces])
    return float(np.max(diff[emitting])) if bool(np.any(emitting)) else 0.0


def traced_checks(
    env: Environment,
    traced: Sequence[tuple[PlacedGeometry, GeometryResult]],
    max_back_hit: float,
    move_tol: float,
    g7_tol: float,
) -> list[Finding]:
    """Rules G5, G6, G7 per pose and K5 over all poses of one environment.

    Inputs: env (Environment); traced (Sequence[(PlacedGeometry, GeometryResult)]);
    max_back_hit (float): ``max_back_hit`` of ``configs/checks.json``; move_tol, g7_tol
    (float): ``geometry_check_tol`` of ``configs/checks.json``. Outputs: list[Finding].
    """
    out: list[Finding] = []
    env_obj = f"{env.source}:(geometry)"
    seen_by: dict[str, float] = {}
    near_obj: dict[str, str] = {}
    for placed, geo in traced:
        out += _g5(placed, geo, max_back_hit)
        out += _g6(placed, geo, env_obj, move_tol)
        out += _g7(placed, geo, g7_tol)
        final = geo.trace.final
        payload = [i for i, p in enumerate(placed.surfaces) if p.kind is SurfaceKind.PAYLOAD]
        for j, p in enumerate(placed.surfaces):
            if p.kind is SurfaceKind.NEAR:
                best = float(np.max(final[payload, j])) if payload else 0.0
                seen_by[p.surface.id] = max(seen_by.get(p.surface.id, 0.0), best)
                near_obj[p.surface.id] = p.obj
    for sid, best in seen_by.items():
        if best < SEE_MIN:
            message = (
                f"no payload surface sees it (largest view {best:.4f} in any pose); "
                "it only exchanges with space and the sky for its own node; check its "
                "position, or remove it if its node does not need it."
            )
            out.append(_finding("K5", Severity.INFO, near_obj[sid], message))
    return out
