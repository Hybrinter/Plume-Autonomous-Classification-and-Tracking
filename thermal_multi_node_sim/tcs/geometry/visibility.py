"""Visibility map: for every flux facet and map direction, the share of sample points that
see out of all geometry.

Functions
---------
fibonacci_directions
    A deterministic Fibonacci sphere: point i at ``z = 1 - (2 i + 1) / n`` and azimuth
    ``i`` times the golden angle. Each point stands for the solid angle ``4 pi / n``.
point_blocks
    Consecutive point ranges whose rays (above-horizon directions per point) add up to at
    most ``chunk_rays`` each (a single point with more rays is a block of its own).
compute_visibility
    For every surface (emitting or receive-only) and every map direction above a facet's
    horizon (``n . d > 0``), one ray from each of the facet's sample points; the
    visibility is the share of those rays that strike nothing (front or back). Directions
    at or below the horizon get 0. Rays start on the surface; the surface itself is
    excluded except a cylinder of side IN (as in the trace). Work arrays are bounded by
    ``chunk_rays`` rays (plus one ``(F, D)`` tally per surface), not by points x
    directions; the counts are integers, so the result does not depend on the chunking.
    It is ``prepare_visibility``, then ``visibility_row`` for every surface in index
    order, then ``assemble_visibility``.
prepare_visibility
    The checks of ``compute_visibility`` (its ValueErrors), the scene, the map
    directions, the packed scene and the candidate lists.
visibility_row, visibility_row_numpy, visibility_row_compiled
    Facet normals, shares, integer escape tallies and points used of one surface.
    ``visibility_row`` chooses with ``accel.kernel_name()`` at each call. The numpy one
    is the loop body of the map before the compiled kernels, unchanged (``chunk_rays``
    acts on it only). The compiled one computes the sample points and the horizon mask
    in numpy as before and calls ``kernels.visibility_facet`` once per facet; it imports
    the kernel module at its first call. Rows share no mutable state. With
    ``plan.prune`` (the default) it passes the corners of a flat surface so that the
    kernel prunes targets per direction (see ``kernels``); the rows are equal with and
    without it.
emitter_corners
    Four corners of a flat region that holds the sample points of a flat surface.
visibility_candidates
    Number of candidate surfaces of a row, a cost measure.
assemble_visibility
    The rows to a VisibilityMap (``vis = tally / max(points used, 1)``).
surface_facets
    The facet slice of one surface.
map_escaped_fraction
    Per surface: the cosine-weighted hemispherical mean of the visibility,
    ``sum_d vis cos+ / sum_d cos+`` per facet, summed with the facet area shares. The
    normalisation by the discrete ``sum cos+`` makes an unobstructed facet exactly 1;
    without it the Fibonacci quadrature of ``(1 / pi) int cos dOmega`` is off by
    ``|4 / n sum cos+ - 1|`` (about 1e-4 for 2000 directions).

Classes
-------
VisibilityMap
    The map (directions, facets, visibility).
DirectionLookup
    Nearest map direction of arbitrary unit directions (``scipy.spatial.cKDTree``; the
    Euclidean nearest unit vector is the angular nearest).
VisibilityPlan, VisibilityRow
    What the rows of one map share, and the result of one surface.

Satisfies: speed-up spec 4.1, 4.2 items 1, 5 and 6; 9.2 item 1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from .. import accel
from ..types import FloatArray
from .packed import PackedScene, candidate_lists, pack_scene
from .raycast import Scene, build_scene, cast
from .sampling import POINTS_PER_SURFACE, refine_factor, visibility_points
from .shapes import ShapeKind, Surface, perpendicular_basis

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class VisibilityMap:
    """Visibility of every flux facet over a direction set (site frame).

    Fields: ids (tuple[str, ...]); directions (FloatArray, (D, 3)), unit; facet_start
    (IntArray, (S + 1,)), facets of surface i are ``facet_start[i]:facet_start[i + 1]``;
    facet_normals (FloatArray, (F, 3)); facet_shares (FloatArray, (F,)); vis (FloatArray,
    (F, D)), 0 to 1; points_used (IntArray, (F,)), sample points of each facet.
    """

    ids: tuple[str, ...]
    directions: FloatArray  # np.ndarray[float64, (D, 3)]
    facet_start: IntArray  # np.ndarray[int64, (S + 1,)]
    facet_normals: FloatArray  # np.ndarray[float64, (F, 3)]
    facet_shares: FloatArray  # np.ndarray[float64, (F,)]
    vis: FloatArray  # np.ndarray[float64, (F, D)]
    points_used: IntArray  # np.ndarray[int64, (F,)]


def fibonacci_directions(n: int) -> FloatArray:
    """Return ``n`` near-uniform unit directions on the sphere (Fibonacci lattice).

    Inputs: n (int), >= 1.
    Outputs: FloatArray, (n, 3).
    """
    if n < 1:
        raise ValueError("visibility directions: give at least 1")
    i = np.arange(n, dtype=np.float64)  # np.ndarray[float64, (n,)]
    z = 1.0 - (2.0 * i + 1.0) / n  # np.ndarray[float64, (n,)]
    rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))  # np.ndarray[float64, (n,)]
    phi = i * math.pi * (3.0 - math.sqrt(5.0))  # np.ndarray[float64, (n,)]
    out: FloatArray = np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)
    return out


def point_blocks(rays_per_point: IntArray, chunk_rays: int) -> list[tuple[int, int]]:
    """Split the sample points into consecutive blocks of about ``chunk_rays`` rays.

    Inputs: rays_per_point (IntArray, (P,)), rays of each point, >= 0; chunk_rays (int),
    >= 1.
    Outputs: list[tuple[int, int]], half-open point ranges covering ``0:P`` in order.
    Notes: greedy: each block takes as many points as fit in ``chunk_rays`` rays, and at
    least one point.
    """
    csum = np.cumsum(rays_per_point)  # np.ndarray[int64, (P,)]
    n_p = int(rays_per_point.shape[0])
    blocks: list[tuple[int, int]] = []
    lo, done = 0, 0
    while lo < n_p:
        hi = max(int(np.searchsorted(csum, done + chunk_rays, side="right")), lo + 1)
        blocks.append((lo, hi))
        done = int(csum[hi - 1])
        lo = hi
    return blocks


@dataclass(frozen=True, slots=True, eq=False)
class VisibilityPlan:
    """Everything the rows of one map need; read-only, shared by the row calls.

    Fields: surfaces (tuple[Surface, ...]); refine (int), point refinement ``k``;
    chunk_rays (int), rays per numpy cast; scene (Scene); dirs (FloatArray, (D, 3)), map
    directions; packed (PackedScene); candidates (tuple[IntArray, ...]), per surface;
    prune (bool), the compiled rows prune the targets of a flat facet (the rows are
    equal either way; False is for the tests).
    """

    surfaces: tuple[Surface, ...]
    refine: int
    chunk_rays: int
    scene: Scene
    dirs: FloatArray  # np.ndarray[float64, (D, 3)]
    packed: PackedScene
    candidates: tuple[IntArray, ...]
    prune: bool = True


@dataclass(frozen=True, slots=True, eq=False)
class VisibilityRow:
    """The map of one surface before the division by the points used.

    Fields: facet_normals (FloatArray, (F, 3)); facet_shares (FloatArray, (F,)); tally
    (IntArray, (F, D)), sample points of the facet that see out along each direction;
    points_used (IntArray, (F,)).
    """

    facet_normals: FloatArray  # np.ndarray[float64, (F, 3)]
    facet_shares: FloatArray  # np.ndarray[float64, (F,)]
    tally: IntArray  # np.ndarray[int64, (F, D)]
    points_used: IntArray  # np.ndarray[int64, (F,)]


def prepare_visibility(
    surfaces: tuple[Surface, ...],
    n_directions: int,
    points_per_surface: int = POINTS_PER_SURFACE,
    chunk_rays: int = 8192,
    prune: bool = True,
) -> VisibilityPlan:
    """Check the inputs of a map and build what its rows share.

    Inputs: as ``compute_visibility``; prune (bool), see VisibilityPlan.
    Outputs: VisibilityPlan.
    Notes: raises the ValueErrors of ``compute_visibility`` in the same order
    (``chunk_rays``, the point count, ``build_scene``, the direction count).
    """
    if chunk_rays < 1:
        raise ValueError("chunk_rays must be >= 1")
    refine = refine_factor(points_per_surface)
    scene = build_scene(surfaces)
    dirs = fibonacci_directions(n_directions)  # np.ndarray[float64, (D, 3)]
    return VisibilityPlan(
        surfaces=surfaces,
        refine=refine,
        chunk_rays=chunk_rays,
        scene=scene,
        dirs=dirs,
        packed=pack_scene(scene),
        candidates=candidate_lists(surfaces),
        prune=prune,
    )


def emitter_corners(surface: Surface) -> FloatArray:
    """Corners of a flat region of the plane of a surface that holds its sample points.

    Inputs: surface (Surface).
    Outputs: FloatArray, (4, 3): the four corners of a rectangle, or of the square
    ``centre +- r e1 +- r e2`` around a disc (``e1``, ``e2`` of ``perpendicular_basis``,
    as in ``visibility_points``); (0, 3) for a cylinder (no pruning).
    Notes: holes of the surface are ignored: they only remove points.
    """
    sh = surface.shape
    if sh.kind is ShapeKind.RECT:
        c, u, v = sh.corner, sh.edge_u, sh.edge_v
        return np.array([c, c + u, c + v, (c + u) + v])
    if sh.kind is ShapeKind.DISC:
        e1, e2 = perpendicular_basis(sh.normal)
        r = sh.radius_m
        return np.array([sh.center + (a * r) * e1 + (b * r) * e2 for a in (-1, 1) for b in (-1, 1)])
    return np.zeros((0, 3), dtype=np.float64)


def visibility_row_numpy(plan: VisibilityPlan, i: int) -> VisibilityRow:
    """Map of surface i with the numpy kernel (``cast`` per block of rays).

    Inputs: plan (VisibilityPlan); i (int), surface index.
    Outputs: VisibilityRow.
    Notes: the loop body of the map before the compiled kernels, unchanged.
    """
    scene, dirs, chunk_rays = plan.scene, plan.dirs, plan.chunk_rays
    n_d = dirs.shape[0]
    mp = visibility_points(plan.surfaces[i], plan.refine)
    n_f = mp.facet_normals.shape[0]
    facet_up = (mp.facet_normals @ dirs.T) > 0.0  # np.ndarray[bool, (F, D)]
    per_point = np.count_nonzero(facet_up, axis=1)[mp.point_facet]  # (P,) int64
    tally = np.zeros(n_f * n_d, dtype=np.int64)  # np.ndarray[int64, (F * D,)]
    for lo, hi in point_blocks(per_point.astype(np.int64), chunk_rays):
        p_idx, d_idx = np.nonzero(facet_up[mp.point_facet[lo:hi]])  # (R,) each
        p_idx += lo
        for a in range(0, p_idx.size, chunk_rays):
            b = min(p_idx.size, a + chunk_rays)
            hit, _ = cast(scene, mp.points[p_idx[a:b]], dirs[d_idx[a:b]], i)
            esc = hit < 0  # np.ndarray[bool, (b - a,)]
            flat = mp.point_facet[p_idx[a:b][esc]] * n_d + d_idx[a:b][esc]  # (E,)
            tally += np.bincount(flat, minlength=n_f * n_d)
    used = np.bincount(mp.point_facet, minlength=n_f).astype(np.int64)  # (F,)
    return VisibilityRow(
        facet_normals=mp.facet_normals,
        facet_shares=mp.facet_shares,
        tally=tally.reshape(n_f, n_d),
        points_used=used,
    )


def visibility_row_compiled(plan: VisibilityPlan, i: int) -> VisibilityRow:
    """Map of surface i with the compiled kernel, one call per facet.

    Inputs: plan (VisibilityPlan); i (int), surface index.
    Outputs: VisibilityRow.
    Notes: the sample points and the horizon mask ``facet_normals @ dirs.T > 0`` are
    computed in numpy as in ``visibility_row_numpy``; the kernel tests the candidates of
    surface i only. Imports ``kernels`` (and so Numba) at the first call. With
    ``plan.prune`` the kernel gets ``emitter_corners`` of the surface (none for a
    cylinder) and prunes; the result is the same.
    """
    from . import kernels  # lazy: only the compiled path imports Numba

    dirs = plan.dirs
    n_d = dirs.shape[0]
    mp = visibility_points(plan.surfaces[i], plan.refine)
    n_f = mp.facet_normals.shape[0]
    facet_up = (mp.facet_normals @ dirs.T) > 0.0  # np.ndarray[bool, (F, D)]
    tally = np.zeros((n_f, n_d), dtype=np.int64)  # np.ndarray[int64, (F, D)]
    corners = emitter_corners(plan.surfaces[i]) if plan.prune else np.zeros((0, 3))  # (4, 3)
    for f in range(n_f):
        pts = np.ascontiguousarray(mp.points[mp.point_facet == f])  # (P_f, 3)
        if pts.shape[0] == 0:
            continue
        up = np.ascontiguousarray(facet_up[f])  # np.ndarray[bool, (D,)]
        cand = plan.candidates[i]
        kernels.run_visibility_facet(plan.packed, pts, dirs, up, cand, i, corners, tally[f])
    used = np.bincount(mp.point_facet, minlength=n_f).astype(np.int64)  # (F,)
    return VisibilityRow(
        facet_normals=mp.facet_normals,
        facet_shares=mp.facet_shares,
        tally=tally,
        points_used=used,
    )


def visibility_row(plan: VisibilityPlan, i: int) -> VisibilityRow:
    """Map of surface i with the kernel set of ``accel.kernel_name()``.

    Inputs: plan (VisibilityPlan); i (int), surface index.
    Outputs: VisibilityRow.
    Notes: the choice is made at each call.
    """
    if accel.kernel_name() == accel.KERNEL_COMPILED:
        return visibility_row_compiled(plan, i)
    return visibility_row_numpy(plan, i)


def visibility_candidates(plan: VisibilityPlan, i: int) -> int:
    """Number of candidate surfaces that the compiled row of surface i tests.

    Inputs: plan (VisibilityPlan); i (int), surface index.
    Outputs: int.
    """
    return int(plan.candidates[i].shape[0])


def assemble_visibility(plan: VisibilityPlan, rows: Sequence[VisibilityRow]) -> VisibilityMap:
    """Build the VisibilityMap from the rows of every surface.

    Inputs: plan (VisibilityPlan); rows (Sequence[VisibilityRow]), one per surface in
    index order.
    Outputs: VisibilityMap.
    Notes: ``vis = tally / max(points used, 1)`` per facet, as before the row split.
    """
    starts = [0]
    for row in rows:
        starts.append(starts[-1] + row.facet_normals.shape[0])
    vis_blocks = [r.tally / np.maximum(r.points_used, 1)[:, None] for r in rows]  # (F, D)
    return VisibilityMap(
        ids=tuple(s.id for s in plan.surfaces),
        directions=plan.dirs,
        facet_start=np.array(starts, dtype=np.int64),
        facet_normals=np.concatenate([r.facet_normals for r in rows]),
        facet_shares=np.concatenate([r.facet_shares for r in rows]),
        vis=np.concatenate(vis_blocks),
        points_used=np.concatenate([r.points_used for r in rows]),
    )


def compute_visibility(
    surfaces: tuple[Surface, ...],
    n_directions: int,
    points_per_surface: int = POINTS_PER_SURFACE,
    chunk_rays: int = 8192,
) -> VisibilityMap:
    """Compute the visibility map of a placed geometry.

    Inputs: surfaces (tuple[Surface, ...]); n_directions (int), size of the Fibonacci
    direction set; points_per_surface (int), ``36 k^2`` sample points per surface before
    holes; chunk_rays (int), rays per cast of the numpy kernel.
    Outputs: VisibilityMap.
    Notes: deterministic (no random numbers). A facet whose sample points all lie in
    holes keeps visibility 0. Raises ValueError for a point count that is not ``36 k^2``.
    With the numpy kernel, points are cast in blocks (``point_blocks``) of at most
    ``chunk_rays`` rays, split again by ``chunk_rays`` when one point alone has more
    rays. The rows run in index order in this thread.
    """
    plan = prepare_visibility(surfaces, n_directions, points_per_surface, chunk_rays)
    rows = [visibility_row(plan, i) for i in range(len(surfaces))]
    return assemble_visibility(plan, rows)


def surface_facets(vmap: VisibilityMap, index: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the facets of one surface.

    Inputs: vmap (VisibilityMap); index (int), surface index.
    Outputs: (normals (F_s, 3), shares (F_s,), vis (F_s, D)), FloatArrays.
    """
    a, b = int(vmap.facet_start[index]), int(vmap.facet_start[index + 1])
    return vmap.facet_normals[a:b], vmap.facet_shares[a:b], vmap.vis[a:b]


def map_escaped_fraction(vmap: VisibilityMap) -> FloatArray:
    """Return each surface's escaped fraction as seen by the map (for rule G7).

    Inputs: vmap (VisibilityMap).
    Outputs: FloatArray, (S,).
    Notes: see the module notes on the normalisation.
    """
    cos_pos = np.maximum(vmap.facet_normals @ vmap.directions.T, 0.0)  # (F, D)
    per_facet = np.sum(vmap.vis * cos_pos, axis=1) / np.sum(cos_pos, axis=1)  # (F,)
    weighted = per_facet * vmap.facet_shares  # np.ndarray[float64, (F,)]
    out: FloatArray = np.add.reduceat(weighted, vmap.facet_start[:-1])
    return out


class DirectionLookup:
    """Nearest map direction of arbitrary directions.

    Notes: built once per map; ``nearest`` normalises its input, so any non-zero vectors
    are accepted.
    """

    __slots__ = ("_tree",)

    def __init__(self, directions: FloatArray) -> None:
        """Build the lookup.

        Inputs: directions (FloatArray, (D, 3)), the map directions.
        Outputs: None.
        """
        self._tree = cKDTree(directions)

    def nearest(self, query: FloatArray) -> IntArray:
        """Return the index of the nearest map direction for each query direction.

        Inputs: query (FloatArray, (Q, 3)), non-zero vectors.
        Outputs: IntArray, (Q,).
        """
        q = np.asarray(query, dtype=np.float64).reshape(-1, 3)  # np.ndarray[float64, (Q, 3)]
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        _, idx = self._tree.query(q)
        out: IntArray = np.asarray(idx, dtype=np.int64).reshape(-1)
        return out
