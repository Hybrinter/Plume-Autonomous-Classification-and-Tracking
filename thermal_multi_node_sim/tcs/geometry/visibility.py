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
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from ..types import FloatArray
from .raycast import build_scene, cast
from .sampling import POINTS_PER_SURFACE, refine_factor, visibility_points
from .shapes import Surface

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


def compute_visibility(
    surfaces: tuple[Surface, ...],
    n_directions: int,
    points_per_surface: int = POINTS_PER_SURFACE,
    chunk_rays: int = 8192,
) -> VisibilityMap:
    """Compute the visibility map of a placed geometry.

    Inputs: surfaces (tuple[Surface, ...]); n_directions (int), size of the Fibonacci
    direction set; points_per_surface (int), ``36 k^2`` sample points per surface before
    holes; chunk_rays (int), rays per cast.
    Outputs: VisibilityMap.
    Notes: deterministic (no random numbers). A facet whose sample points all lie in
    holes keeps visibility 0. Raises ValueError for a point count that is not ``36 k^2``.
    Points are cast in blocks (``point_blocks``) of at most ``chunk_rays`` rays, split
    again by ``chunk_rays`` when one point alone has more rays.
    """
    if chunk_rays < 1:
        raise ValueError("chunk_rays must be >= 1")
    refine = refine_factor(points_per_surface)
    scene = build_scene(surfaces)
    dirs = fibonacci_directions(n_directions)  # np.ndarray[float64, (D, 3)]
    n_d = dirs.shape[0]
    starts = [0]
    normals: list[FloatArray] = []
    shares: list[FloatArray] = []
    vis_blocks: list[FloatArray] = []
    used_blocks: list[IntArray] = []
    for i, surf in enumerate(surfaces):
        mp = visibility_points(surf, refine)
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
        vis = tally.reshape(n_f, n_d) / np.maximum(used, 1)[:, None]  # (F, D)
        normals.append(mp.facet_normals)
        shares.append(mp.facet_shares)
        vis_blocks.append(vis)
        used_blocks.append(used)
        starts.append(starts[-1] + n_f)
    return VisibilityMap(
        ids=tuple(s.id for s in surfaces),
        directions=dirs,
        facet_start=np.array(starts, dtype=np.int64),
        facet_normals=np.concatenate(normals),
        facet_shares=np.concatenate(shares),
        vis=np.concatenate(vis_blocks),
        points_used=np.concatenate(used_blocks),
    )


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
