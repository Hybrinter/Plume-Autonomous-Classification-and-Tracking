"""Overlap of coplanar flat surfaces and extreme points of shapes (rules G2, G3, G4, K4).

Overlap areas are measured on a fixed grid of 48 x 48 cell centres of the first shape (a
disc: 48 equal-area rings x 48 azimuths), dropping centres in its holes and counting
those strictly inside the second shape and not in its holes; both orders are measured
and the larger is used. ``counts`` makes an overlap count above 1e-3 of the smaller area
and 1e-8 m^2, so shapes that only share an edge never count (cell centres are interior).
Coplanar same-facing: normals within 1e-9 (cosine) and plane offset within 1e-9 of the
larger size plus 1e-12 m.

Functions: grid_points, one_way, overlap_area, counts, coplanar_same_side, corner_points.

Satisfies: spec 5.14 rules G2, G3 (support).
"""

import math

import numpy as np

from ..types import FloatArray
from .holes import in_any_hole, inside_flat
from .shapes import (
    FlatShape,
    ShapeKind,
    Surface,
    shape_area,
    shape_center,
    shape_normal,
    shape_size,
)
from .shapes import Shape as KernelShape

GRID: int = 48


def grid_points(shape: FlatShape) -> tuple[FloatArray, float]:
    """Cell centres of the overlap grid and the area of one cell.

    Inputs: shape (Rect or Disc). Outputs: (FloatArray (GRID^2, 3), float m^2).
    """
    c = (np.arange(GRID) + 0.5) / GRID  # np.ndarray[float64, (G,)]
    if shape.kind is ShapeKind.RECT:
        uu, vv = np.meshgrid(c, c, indexing="ij")
        pts: FloatArray = (
            shape.corner + uu.reshape(-1, 1) * shape.edge_u + vv.reshape(-1, 1) * shape.edge_v
        )
        return pts, shape_area(shape) / GRID**2
    e1 = np.cross(shape.normal, [1.0, 0.0, 0.0])
    if float(np.linalg.norm(e1)) < 0.1:
        e1 = np.cross(shape.normal, [0.0, 1.0, 0.0])
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(shape.normal, e1)  # np.ndarray[float64, (3,)]
    rr, pp = np.meshgrid(shape.radius_m * np.sqrt(c), 2.0 * math.pi * c, indexing="ij")
    rho, phi = rr.reshape(-1, 1), pp.reshape(-1, 1)
    pts = shape.center + rho * np.cos(phi) * e1 + rho * np.sin(phi) * e2
    return pts, shape_area(shape) / GRID**2


def one_way(a: Surface, b: Surface) -> float:
    """Area of flat surface a (after holes) strictly inside flat surface b (after holes).

    Inputs: a, b (Surface) with flat shapes. Outputs: float, m^2.
    """
    if a.shape.kind is ShapeKind.CYLINDER or b.shape.kind is ShapeKind.CYLINDER:
        return 0.0
    pts, cell = grid_points(a.shape)
    keep = ~in_any_hole(a, pts) & inside_flat(b.shape, pts, strict=True) & ~in_any_hole(b, pts)
    return float(np.count_nonzero(keep)) * cell


def overlap_area(a: Surface, b: Surface) -> float:
    """Overlap of two coplanar flat surfaces after holes (both orders, the larger).

    Inputs: a, b (Surface). Outputs: float, m^2 (approximate, see module notes).
    """
    return max(one_way(a, b), one_way(b, a))


def counts(area: float, a: float, b: float) -> bool:
    """Whether an overlap area counts. Inputs: area, a, b (m^2). Outputs: bool."""
    return area > max(1e-8, 1e-3 * min(a, b))


def coplanar_same_side(a: KernelShape, b: KernelShape) -> bool:
    """Two flat shapes in one plane facing the same way.

    Inputs: a, b (kernel Shape). Outputs: bool (False for a cylinder).
    """
    if a.kind is ShapeKind.CYLINDER or b.kind is ShapeKind.CYLINDER:
        return False
    na, nb = shape_normal(a), shape_normal(b)
    if float(np.dot(na, nb)) < 1.0 - 1e-9:
        return False
    offset = abs(float(np.dot(shape_center(b) - shape_center(a), na)))
    return offset <= 1e-9 * max(shape_size(a), shape_size(b)) + 1e-12


def corner_points(shape: KernelShape) -> FloatArray:
    """Extreme points of a shape (corners, rim or end-rim samples).

    Inputs: shape (kernel Shape). Outputs: FloatArray (M, 3).
    """
    if shape.kind is ShapeKind.RECT:
        c, u, v = shape.corner, shape.edge_u, shape.edge_v
        return np.array([c, c + u, c + v, c + u + v])
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)  # np.ndarray[float64, (16,)]
    axis = shape.normal if shape.kind is ShapeKind.DISC else shape.axis
    e1 = np.cross(axis, [1.0, 0.0, 0.0])
    if float(np.linalg.norm(e1)) < 0.1:
        e1 = np.cross(axis, [0.0, 1.0, 0.0])
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(axis, e1)
    rim = shape.radius_m * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    if shape.kind is ShapeKind.DISC:
        out: FloatArray = shape.center + rim
        return out
    half = 0.5 * shape.length_m * shape.axis  # np.ndarray[float64, (3,)]
    return np.concatenate([shape.center + half + rim, shape.center - half + rim])
