"""Vectorised first-hit ray casting against rectangles, discs and cylinders with holes.

Classes
-------
Scene
    The placed surfaces packed into per-kind numpy arrays (one block for rectangles, one
    for discs, one for cylinders) plus the holes and the distance tolerance ``t_min``.

Functions
---------
build_scene
    Packs surfaces into a Scene. ``t_min`` is 1e-9 times the largest shape size.
hit_distances
    For M rays and all S surfaces: the hit distance (inf for no hit) and whether the ray
    strikes the back side. Rectangle and disc tests use one plane intersection; the
    cylinder test solves the quadratic in the stable form ``q = -(b + sign(b) sqrt(D))``
    and keeps the nearer root inside the length. A hit strictly inside a hole of the
    struck surface is removed, so a part set into the hole is what the ray meets there.
cast
    The first surface struck by each ray and whether it was struck on its front side.
    The emitter is excluded except for a cylinder of side IN, which can see itself (its
    start point, at distance about 0, is rejected by ``t_min``). A back-side hit gets
    ``t_min`` added to its distance before the nearest hit is chosen, so of two faces in
    one plane (opposite faces of a zero-thickness plate) the one struck on its front side
    wins, independent of surface order and of round-off.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..types import BoolArray, FloatArray
from .holes import inside_flat
from .shapes import CylinderSide, FlatShape, ShapeKind, Surface, shape_size

IntArray = npt.NDArray[np.int64]

_T_MIN_REL: float = 1e-9
_EDGE_SLACK: float = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class Scene:
    """Placed surfaces packed for vectorised ray casting.

    Fields: n_surfaces (int); t_min (float), smallest accepted hit distance, m; self_hit
    (BoolArray, (S,)), True for surfaces that can strike themselves (cylinder IN);
    per-kind blocks: ``*_idx`` (IntArray), the surface index of each entry, and the
    geometric arrays below; holes (tuple[FlatShape, ...]) with hole_owner (IntArray).
    """

    n_surfaces: int
    t_min: float
    self_hit: BoolArray  # np.ndarray[bool, (S,)]
    rect_idx: IntArray  # np.ndarray[int64, (Kr,)]
    rect_corner: FloatArray  # np.ndarray[float64, (Kr, 3)]
    rect_u: FloatArray  # np.ndarray[float64, (Kr, 3)]
    rect_v: FloatArray  # np.ndarray[float64, (Kr, 3)]
    rect_n: FloatArray  # np.ndarray[float64, (Kr, 3)]
    disc_idx: IntArray  # np.ndarray[int64, (Kd,)]
    disc_center: FloatArray  # np.ndarray[float64, (Kd, 3)]
    disc_n: FloatArray  # np.ndarray[float64, (Kd, 3)]
    disc_r2: FloatArray  # np.ndarray[float64, (Kd,)]
    cyl_idx: IntArray  # np.ndarray[int64, (Kc,)]
    cyl_center: FloatArray  # np.ndarray[float64, (Kc, 3)]
    cyl_axis: FloatArray  # np.ndarray[float64, (Kc, 3)]
    cyl_r2: FloatArray  # np.ndarray[float64, (Kc,)]
    cyl_half: FloatArray  # np.ndarray[float64, (Kc,)]
    cyl_inner: BoolArray  # np.ndarray[bool, (Kc,)]
    holes: tuple[FlatShape, ...]
    hole_owner: IntArray  # np.ndarray[int64, (H,)]


def _stack(rows: list[FloatArray]) -> FloatArray:
    """Stack 3-vectors into a (K, 3) array, or an empty (0, 3) array.

    Inputs: rows (list[FloatArray]), each (3,).
    Outputs: FloatArray, (K, 3).
    """
    if not rows:
        return np.zeros((0, 3), dtype=np.float64)
    return np.array(rows, dtype=np.float64)


def build_scene(surfaces: tuple[Surface, ...]) -> Scene:
    """Pack surfaces into a Scene.

    Inputs: surfaces (tuple[Surface, ...]), in index order.
    Outputs: Scene.
    Notes: raises ValueError for an empty tuple.
    """
    if not surfaces:
        raise ValueError("geometry has no surfaces")
    r_idx: list[int] = []
    r_c: list[FloatArray] = []
    r_u: list[FloatArray] = []
    r_v: list[FloatArray] = []
    d_idx: list[int] = []
    d_c: list[FloatArray] = []
    d_n: list[FloatArray] = []
    d_r: list[float] = []
    c_idx: list[int] = []
    c_c: list[FloatArray] = []
    c_a: list[FloatArray] = []
    c_r: list[float] = []
    c_l: list[float] = []
    c_in: list[bool] = []
    holes: list[FlatShape] = []
    owners: list[int] = []
    for i, s in enumerate(surfaces):
        sh = s.shape
        if sh.kind is ShapeKind.RECT:
            r_idx.append(i)
            r_c.append(sh.corner)
            r_u.append(sh.edge_u)
            r_v.append(sh.edge_v)
        elif sh.kind is ShapeKind.DISC:
            d_idx.append(i)
            d_c.append(sh.center)
            d_n.append(sh.normal)
            d_r.append(sh.radius_m)
        else:
            c_idx.append(i)
            c_c.append(sh.center)
            c_a.append(sh.axis)
            c_r.append(sh.radius_m)
            c_l.append(sh.length_m)
            c_in.append(sh.side is CylinderSide.IN)
        for h in s.holes:
            holes.append(h)
            owners.append(i)
    rect_u = _stack(r_u)
    rect_v = _stack(r_v)
    rect_n = np.cross(rect_u, rect_v)  # np.ndarray[float64, (Kr, 3)]
    if rect_n.shape[0]:
        rect_n = rect_n / np.linalg.norm(rect_n, axis=1, keepdims=True)
    self_hit = np.zeros(len(surfaces), dtype=np.bool_)  # np.ndarray[bool, (S,)]
    for i, inner in zip(c_idx, c_in, strict=True):
        self_hit[i] = inner
    size = max(shape_size(s.shape) for s in surfaces)
    return Scene(
        n_surfaces=len(surfaces),
        t_min=_T_MIN_REL * size,
        self_hit=self_hit,
        rect_idx=np.array(r_idx, dtype=np.int64),
        rect_corner=_stack(r_c),
        rect_u=rect_u,
        rect_v=rect_v,
        rect_n=rect_n,
        disc_idx=np.array(d_idx, dtype=np.int64),
        disc_center=_stack(d_c),
        disc_n=_stack(d_n),
        disc_r2=np.array(d_r, dtype=np.float64) ** 2,
        cyl_idx=np.array(c_idx, dtype=np.int64),
        cyl_center=_stack(c_c),
        cyl_axis=_stack(c_a),
        cyl_r2=np.array(c_r, dtype=np.float64) ** 2,
        cyl_half=0.5 * np.array(c_l, dtype=np.float64),
        cyl_inner=np.array(c_in, dtype=np.bool_),
        holes=tuple(holes),
        hole_owner=np.array(owners, dtype=np.int64),
    )


def _plane_t(
    points: FloatArray, dirs: FloatArray, anchor: FloatArray, normal: FloatArray, t_min: float
) -> tuple[FloatArray, FloatArray]:
    """Distances to planes and the normal component of each ray direction.

    Inputs: points, dirs (FloatArray, (M, 3)); anchor, normal (FloatArray, (K, 3)), a
    point of each plane and its unit normal; t_min (float).
    Outputs: (t, denom), each FloatArray (M, K): distance (inf when not beyond t_min or
    parallel) and ``d . n`` (positive means the back side is struck).
    """
    denom = dirs @ normal.T  # np.ndarray[float64, (M, K)]
    num = np.sum(anchor * normal, axis=1)[None, :] - points @ normal.T  # (M, K)
    ok = denom != 0.0  # np.ndarray[bool, (M, K)]
    t = np.where(ok, num / np.where(ok, denom, 1.0), np.inf)  # np.ndarray[float64, (M, K)]
    t[~(t > t_min)] = np.inf
    return t, denom


def _rect_hits(scene: Scene, points: FloatArray, dirs: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Hit distances and back flags against the rectangle block.

    Inputs: scene (Scene); points, dirs (FloatArray, (M, 3)).
    Outputs: (t, back): FloatArray (M, Kr) with inf for no hit, BoolArray (M, Kr).
    """
    c, u, v = scene.rect_corner, scene.rect_u, scene.rect_v
    t, denom = _plane_t(points, dirs, c, scene.rect_n, scene.t_min)
    fin = np.isfinite(t)  # np.ndarray[bool, (M, Kr)]
    tz = np.where(fin, t, 0.0)  # np.ndarray[float64, (M, Kr)]
    uu = np.sum(u * u, axis=1)  # np.ndarray[float64, (Kr,)]
    vv = np.sum(v * v, axis=1)  # np.ndarray[float64, (Kr,)]
    su = (points @ u.T - np.sum(c * u, axis=1) + tz * (dirs @ u.T)) / uu  # (M, Kr)
    sv = (points @ v.T - np.sum(c * v, axis=1) + tz * (dirs @ v.T)) / vv  # (M, Kr)
    lo, hi = -_EDGE_SLACK, 1.0 + _EDGE_SLACK
    inside = fin & (su >= lo) & (su <= hi) & (sv >= lo) & (sv <= hi)
    return np.where(inside, t, np.inf), denom > 0.0


def _disc_hits(scene: Scene, points: FloatArray, dirs: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Hit distances and back flags against the disc block.

    Inputs: scene (Scene); points, dirs (FloatArray, (M, 3)).
    Outputs: (t, back): FloatArray (M, Kd), BoolArray (M, Kd).
    Notes: radius test ``|w + t d|^2 <= r^2`` with ``w = p - c`` expanded into matrix
    products; the plane hit makes the normal component of ``w + t d`` zero.
    """
    c = scene.disc_center
    t, denom = _plane_t(points, dirs, c, scene.disc_n, scene.t_min)
    fin = np.isfinite(t)  # np.ndarray[bool, (M, Kd)]
    tz = np.where(fin, t, 0.0)  # np.ndarray[float64, (M, Kd)]
    pc = points @ c.T  # np.ndarray[float64, (M, Kd)]
    ww = np.sum(points * points, axis=1)[:, None] - 2.0 * pc + np.sum(c * c, axis=1)[None, :]
    wd = np.sum(points * dirs, axis=1)[:, None] - dirs @ c.T  # (M, Kd)
    rr = ww + tz * (2.0 * wd + tz)  # np.ndarray[float64, (M, Kd)]
    inside = fin & (rr <= scene.disc_r2[None, :] * (1.0 + 2.0 * _EDGE_SLACK))
    return np.where(inside, t, np.inf), denom > 0.0


def _cyl_hits(scene: Scene, points: FloatArray, dirs: FloatArray) -> tuple[FloatArray, BoolArray]:
    """Hit distances and back flags against the cylinder block.

    Inputs: scene (Scene); points, dirs (FloatArray, (M, 3)).
    Outputs: (t, back): FloatArray (M, Kc), BoolArray (M, Kc).
    Notes: with ``w = p - c``, ``A = 1 - (d.a)^2``, ``h = w.d - (w.a)(d.a)`` and
    ``C = |w|^2 - (w.a)^2 - r^2`` the roots are ``(-h -/+ sqrt(h^2 - A C)) / A``. The near
    root enters from outside (front for OUT), the far one leaves from inside (front for
    IN). Rays parallel to the axis (A < 1e-12) miss the curved surface.
    """
    c, a = scene.cyl_center, scene.cyl_axis
    pc = points @ c.T  # np.ndarray[float64, (M, Kc)]
    ww = np.sum(points * points, axis=1)[:, None] - 2.0 * pc + np.sum(c * c, axis=1)[None, :]
    wa = points @ a.T - np.sum(c * a, axis=1)[None, :]  # np.ndarray[float64, (M, Kc)]
    da = dirs @ a.T  # np.ndarray[float64, (M, Kc)]
    wd = np.sum(points * dirs, axis=1)[:, None] - dirs @ c.T  # (M, Kc)
    aa = 1.0 - da * da  # np.ndarray[float64, (M, Kc)]
    h = wd - wa * da  # np.ndarray[float64, (M, Kc)]
    cc = ww - wa * wa - scene.cyl_r2[None, :]  # np.ndarray[float64, (M, Kc)]
    disc = h * h - aa * cc  # np.ndarray[float64, (M, Kc)]
    ok = (aa > 1e-12) & (disc >= 0.0)  # np.ndarray[bool, (M, Kc)]
    sq = np.sqrt(np.where(ok, disc, 0.0))  # np.ndarray[float64, (M, Kc)]
    q = -(h + np.where(h >= 0.0, sq, -sq))  # np.ndarray[float64, (M, Kc)]
    aa_s = np.where(ok, aa, 1.0)
    q_s = np.where(q != 0.0, q, 1.0)
    r_a = q / aa_s  # np.ndarray[float64, (M, Kc)]
    r_b = np.where(q != 0.0, cc / q_s, r_a)  # np.ndarray[float64, (M, Kc)]
    t_near = np.minimum(r_a, r_b)
    t_far = np.maximum(r_a, r_b)
    lim = scene.cyl_half[None, :] * (1.0 + _EDGE_SLACK)
    ok_near = ok & (t_near > scene.t_min) & (np.abs(wa + t_near * da) <= lim)
    ok_far = ok & (t_far > scene.t_min) & (np.abs(wa + t_far * da) <= lim)
    t = np.where(ok_near, t_near, np.where(ok_far, t_far, np.inf))  # (M, Kc)
    inner = scene.cyl_inner[None, :]
    back = np.where(inner, ok_near, ~ok_near)  # np.ndarray[bool, (M, Kc)]
    return t, back


def hit_distances(
    scene: Scene, points: FloatArray, dirs: FloatArray
) -> tuple[FloatArray, BoolArray]:
    """Hit distance and back-side flag of every ray against every surface.

    Inputs: scene (Scene); points (FloatArray, (M, 3)), ray starts, m; dirs (FloatArray,
    (M, 3)), unit directions.
    Outputs: (t, back): FloatArray (M, S), inf where the ray does not strike the surface
    beyond ``t_min`` (or strikes it strictly inside a hole); BoolArray (M, S).
    """
    m = points.shape[0]
    t = np.full((m, scene.n_surfaces), np.inf)  # np.ndarray[float64, (M, S)]
    back = np.zeros((m, scene.n_surfaces), dtype=np.bool_)  # np.ndarray[bool, (M, S)]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if scene.rect_idx.size:
            t[:, scene.rect_idx], back[:, scene.rect_idx] = _rect_hits(scene, points, dirs)
        if scene.disc_idx.size:
            t[:, scene.disc_idx], back[:, scene.disc_idx] = _disc_hits(scene, points, dirs)
        if scene.cyl_idx.size:
            t[:, scene.cyl_idx], back[:, scene.cyl_idx] = _cyl_hits(scene, points, dirs)
    for hole, owner in zip(scene.holes, scene.hole_owner, strict=True):
        col = t[:, owner]  # np.ndarray[float64, (M,)]
        rows = np.flatnonzero(np.isfinite(col))  # np.ndarray[int64, (R,)]
        if rows.size == 0:
            continue
        q = points[rows] + col[rows, None] * dirs[rows]  # np.ndarray[float64, (R, 3)]
        t[rows[inside_flat(hole, q, strict=True)], owner] = np.inf
    return t, back


def cast(
    scene: Scene, points: FloatArray, dirs: FloatArray, emitter: int
) -> tuple[IntArray, BoolArray]:
    """Find the first surface struck by each ray.

    Inputs: scene (Scene); points, dirs (FloatArray, (M, 3)); emitter (int), index of the
    surface the rays start on (excluded unless it can see itself), or -1 for none.
    Outputs: (hit, front): IntArray (M,), surface index or -1 for no hit; BoolArray (M,),
    True where the struck side is the front (emitting) side.
    """
    t, back = hit_distances(scene, points, dirs)
    if emitter >= 0 and not bool(scene.self_hit[emitter]):
        t[:, emitter] = np.inf
    key = t + np.where(back, scene.t_min, 0.0)  # np.ndarray[float64, (M, S)]
    first = np.argmin(key, axis=1)  # np.ndarray[int64, (M,)]
    rows = np.arange(key.shape[0])  # np.ndarray[int64, (M,)]
    hit = np.isfinite(key[rows, first])  # np.ndarray[bool, (M,)]
    front: BoolArray = hit & ~back[rows, first]
    out: IntArray = np.where(hit, first, -1).astype(np.int64)
    return out, front
