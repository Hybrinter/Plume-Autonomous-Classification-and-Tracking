"""Points and directions on shapes: random ray starts, diffuse directions, facets, map points.

Functions
---------
sample_uniform
    Maps uniform numbers in [0, 1)^2 to area-uniform points and their emitting normals.
sample_starts
    Area-uniform ray starts of a surface with start points inside holes rejected and
    redrawn in batches from the given generator; the sequence of draws depends only on
    the generator state and ``n``, never on chunking.
cosine_directions
    Diffuse (cosine-weighted) directions about per-point normals.
flux_facets
    Flux facets (unit normal, area share) of a surface: one for a rectangle or disc, 12
    azimuth sectors for a cylinder. Sector k is centred on azimuth ``(k + 0.5) 30 deg``
    from ``e1`` of ``perpendicular_basis(axis)`` toward ``e2``.
visibility_points
    The 36 fixed sample points of a surface for the visibility map (rectangle 6 x 6 cell
    centres; disc 3 equal-area rings x 12 azimuths at the area centroid of each annular
    sector cell; cylinder 12 sectors x 3 axial cells at the cell centres) with the facet
    each belongs to. Points strictly inside a hole are dropped.
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..types import FloatArray
from .holes import in_any_hole
from .shapes import CylinderSide, Shape, ShapeKind, Surface, perpendicular_basis

N_SECTORS: int = 12
GRID_RECT: int = 6
DISC_RINGS: int = 3
CYL_AXIAL: int = 3
POINTS_PER_SURFACE: int = 36
_MAX_REJECTION_ROUNDS: int = 1000

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class MapPoints:
    """Visibility sample points of one surface.

    Fields: points (FloatArray, (P, 3)), sample points, m; point_facet (IntArray, (P,)),
    facet of each point; facet_normals (FloatArray, (F, 3)); facet_shares (FloatArray,
    (F,)), area shares summing to 1.
    """

    points: FloatArray  # np.ndarray[float64, (P, 3)]
    point_facet: IntArray  # np.ndarray[int64, (P,)]
    facet_normals: FloatArray  # np.ndarray[float64, (F, 3)]
    facet_shares: FloatArray  # np.ndarray[float64, (F,)]


def _radial(shape_axis: FloatArray, phi: FloatArray) -> FloatArray:
    """Return unit radial vectors of a cylinder at azimuths ``phi``.

    Inputs: shape_axis (FloatArray, (3,)), unit axis; phi (FloatArray, (N,)), rad.
    Outputs: FloatArray, (N, 3).
    """
    e1, e2 = perpendicular_basis(shape_axis)
    out: FloatArray = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    return out


def sample_uniform(shape: Shape, r: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Map uniform numbers to area-uniform points on a shape.

    Inputs: shape (Shape); r (FloatArray, (N, 2)), uniform in [0, 1).
    Outputs: (points, normals), each FloatArray (N, 3): positions in m and unit emitting
    normals (the radial direction, outward for OUT and inward for IN, on a cylinder).
    """
    n = r.shape[0]
    if shape.kind is ShapeKind.RECT:
        points: FloatArray = (
            shape.corner + r[:, 0:1] * shape.edge_u + r[:, 1:2] * shape.edge_v
        )  # np.ndarray[float64, (N, 3)]
        nvec = np.cross(shape.edge_u, shape.edge_v)  # np.ndarray[float64, (3,)]
        nvec = nvec / float(np.linalg.norm(nvec))
        return points, np.broadcast_to(nvec, (n, 3)).copy()
    if shape.kind is ShapeKind.DISC:
        e1, e2 = perpendicular_basis(shape.normal)
        rad = shape.radius_m * np.sqrt(r[:, 0])  # np.ndarray[float64, (N,)]
        phi = 2.0 * math.pi * r[:, 1]  # np.ndarray[float64, (N,)]
        points = (
            shape.center + (rad * np.cos(phi))[:, None] * e1 + (rad * np.sin(phi))[:, None] * e2
        )
        return points, np.broadcast_to(shape.normal, (n, 3)).copy()
    phi = 2.0 * math.pi * r[:, 0]
    radial = _radial(shape.axis, phi)  # np.ndarray[float64, (N, 3)]
    along = (r[:, 1] - 0.5) * shape.length_m  # np.ndarray[float64, (N,)]
    points = shape.center + shape.radius_m * radial + along[:, None] * shape.axis
    sign = 1.0 if shape.side is CylinderSide.OUT else -1.0
    return points, sign * radial


def sample_starts(
    surface: Surface, n: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Draw ``n`` area-uniform ray starts on a surface, rejecting starts inside holes.

    Inputs: surface (Surface); n (int), >= 0; rng (numpy Generator), consumed in place.
    Outputs: (points, normals), each FloatArray (n, 3).
    Notes: candidates are drawn in batches of ``n`` remaining (at least 64), so the draws
    are fixed by the generator state and ``n``. Raises ValueError naming the surface if
    the holes leave (almost) nothing after 1000 rounds.
    """
    got_p: list[FloatArray] = []
    got_n: list[FloatArray] = []
    have = 0
    for _ in range(_MAX_REJECTION_ROUNDS):
        if have >= n:
            break
        batch = max(n - have, 64)
        pts, nrm = sample_uniform(surface.shape, rng.random((batch, 2)))
        if surface.holes:
            keep = ~in_any_hole(surface, pts)  # np.ndarray[bool, (B,)]
            pts, nrm = pts[keep], nrm[keep]
        take = min(n - have, pts.shape[0])
        got_p.append(pts[:take])
        got_n.append(nrm[:take])
        have += take
    if have < n:
        raise ValueError(f"surface {surface.id}: holes cover the surface; remove or shrink them")
    if not got_p:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.concatenate(got_p), np.concatenate(got_n)


def tangent_frames(normals: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return two unit tangents per normal, completing a right-handed basis.

    Inputs: normals (FloatArray, (N, 3)), unit vectors.
    Outputs: (t1, t2), each FloatArray (N, 3), with ``t1 x t2 = normal``.
    """
    use_y = np.abs(normals[:, 0]) > 0.9  # np.ndarray[bool, (N,)]
    seed = np.zeros_like(normals)  # np.ndarray[float64, (N, 3)]
    seed[:, 0] = np.where(use_y, 0.0, 1.0)
    seed[:, 1] = np.where(use_y, 1.0, 0.0)
    t1 = seed - np.sum(seed * normals, axis=1, keepdims=True) * normals  # (N, 3)
    t1 = t1 / np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normals, t1)  # np.ndarray[float64, (N, 3)]
    return t1, t2


def cosine_directions(normals: FloatArray, r: FloatArray) -> FloatArray:
    """Map uniform numbers to diffuse (cosine-weighted) directions about each normal.

    Inputs: normals (FloatArray, (N, 3)), unit; r (FloatArray, (N, 2)), uniform in [0, 1).
    Outputs: FloatArray, (N, 3), unit directions with a positive normal component.
    Notes: Malley's method: ``sin(theta) = sqrt(r0)``, ``phi = 2 pi r1``.
    """
    t1, t2 = tangent_frames(normals)
    sin_t = np.sqrt(r[:, 0:1])  # np.ndarray[float64, (N, 1)]
    cos_t = np.sqrt(1.0 - r[:, 0:1])  # np.ndarray[float64, (N, 1)]
    phi = 2.0 * math.pi * r[:, 1:2]  # np.ndarray[float64, (N, 1)]
    out: FloatArray = sin_t * np.cos(phi) * t1 + sin_t * np.sin(phi) * t2 + cos_t * normals
    return out


def flux_facets(surface: Surface) -> tuple[FloatArray, FloatArray]:
    """Return the flux facets of a surface.

    Inputs: surface (Surface).
    Outputs: (normals, shares): FloatArray (F, 3) unit normals and FloatArray (F,) area
    shares summing to 1. F = 1 for flat shapes and 12 for a cylinder.
    """
    shape = surface.shape
    if shape.kind is ShapeKind.CYLINDER:
        phi = 2.0 * math.pi * (np.arange(N_SECTORS) + 0.5) / N_SECTORS  # (F,)
        sign = 1.0 if shape.side is CylinderSide.OUT else -1.0
        return sign * _radial(shape.axis, phi), np.full(N_SECTORS, 1.0 / N_SECTORS)
    _, normals = sample_uniform(shape, np.full((1, 2), 0.5))
    return normals, np.ones(1)


def _disc_cells(radius_m: float) -> tuple[FloatArray, FloatArray]:
    """Return the polar coordinates of the 36 disc sample points.

    Inputs: radius_m (float).
    Outputs: (rho, phi), each FloatArray (36,), m and rad.
    Notes: ring k spans ``R sqrt(k / 3)`` to ``R sqrt((k + 1) / 3)``; the centroid of an
    annular sector of width ``dphi`` lies at ``2 (r2^3 - r1^3) / (3 (r2^2 - r1^2))
    sin(dphi / 2) / (dphi / 2)``.
    """
    dphi = 2.0 * math.pi / N_SECTORS
    edges = radius_m * np.sqrt(np.arange(DISC_RINGS + 1) / DISC_RINGS)  # (4,)
    r1, r2 = edges[:-1], edges[1:]
    rho_ring = (
        2.0 * (r2**3 - r1**3) / (3.0 * (r2**2 - r1**2)) * math.sin(dphi / 2) / (dphi / 2)
    )  # np.ndarray[float64, (3,)]
    phi_sector = dphi * (np.arange(N_SECTORS) + 0.5)  # np.ndarray[float64, (12,)]
    rho = np.repeat(rho_ring, N_SECTORS)  # np.ndarray[float64, (36,)]
    phi = np.tile(phi_sector, DISC_RINGS)  # np.ndarray[float64, (36,)]
    return rho, phi


def visibility_points(surface: Surface) -> MapPoints:
    """Return the fixed visibility sample points of a surface and its facets.

    Inputs: surface (Surface).
    Outputs: MapPoints.
    Notes: points strictly inside a hole are dropped; a facet that loses all its points
    keeps its share and gets zero visibility in the map.
    """
    shape = surface.shape
    facet_normals, facet_shares = flux_facets(surface)
    if shape.kind is ShapeKind.RECT:
        c = (np.arange(GRID_RECT) + 0.5) / GRID_RECT  # np.ndarray[float64, (6,)]
        uu, vv = np.meshgrid(c, c, indexing="ij")
        points: FloatArray = (
            shape.corner + uu.reshape(-1, 1) * shape.edge_u + vv.reshape(-1, 1) * shape.edge_v
        )  # np.ndarray[float64, (36, 3)]
        facet = np.zeros(points.shape[0], dtype=np.int64)  # np.ndarray[int64, (36,)]
    elif shape.kind is ShapeKind.DISC:
        e1, e2 = perpendicular_basis(shape.normal)
        rho, phi = _disc_cells(shape.radius_m)
        points = (
            shape.center + (rho * np.cos(phi))[:, None] * e1 + (rho * np.sin(phi))[:, None] * e2
        )
        facet = np.zeros(points.shape[0], dtype=np.int64)
    else:
        phi = 2.0 * math.pi * (np.arange(N_SECTORS) + 0.5) / N_SECTORS  # (12,)
        along = ((np.arange(CYL_AXIAL) + 0.5) / CYL_AXIAL - 0.5) * shape.length_m  # (3,)
        radial = _radial(shape.axis, phi)  # np.ndarray[float64, (12, 3)]
        points = (
            shape.center
            + shape.radius_m * np.repeat(radial, CYL_AXIAL, axis=0)
            + np.tile(along, N_SECTORS)[:, None] * shape.axis
        )
        facet = np.repeat(np.arange(N_SECTORS, dtype=np.int64), CYL_AXIAL)
    if surface.holes:
        keep = ~in_any_hole(surface, points)  # np.ndarray[bool, (P,)]
        points, facet = points[keep], facet[keep]
    return MapPoints(
        points=points, point_facet=facet, facet_normals=facet_normals, facet_shares=facet_shares
    )
