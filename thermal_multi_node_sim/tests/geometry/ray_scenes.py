"""Synthetic scenes and rays for comparing the compiled ray kernels with ``cast``.

Every shape kind, holes on emitters and on targets, parts set into holes, two faces in
one plane back to back, tiles that share an edge, cylinders of both sides (the bore
sees itself), sizes from 1e-3 m to 30 m, turned and moved copies, and rays that lie in
a target plane (zero denominator) or end on a shared edge or a hole rim. For the pruning
of the visibility map: a closed box and targets set on the thresholds of its tests.
"""

import math

import numpy as np
from tcs.geometry.sampling import cosine_directions, sample_starts
from tcs.geometry.shapes import (
    CylinderSide,
    FlatShape,
    Rect,
    Shape,
    ShapeKind,
    Surface,
    make_cylinder,
    make_disc,
    make_rect,
)
from tcs.geometry.transform import rotation_about_axis, transform_surface

Z = np.array([0.0, 0.0, 1.0])


def rect(c: tuple[float, ...], u: tuple[float, ...], v: tuple[float, ...]) -> Rect:
    """Rectangle from three tuples."""
    return make_rect(np.array(c, dtype=float), np.array(u, dtype=float), np.array(v, dtype=float))


def box_with_parts() -> tuple[Surface, ...]:
    """Inward unit box; the floor has a rectangular and a disc hole with parts set into
    them; the lid has an open disc hole (a hole on a target)."""
    r_hole = rect((0.3, 0.2, 0.0), (0.4, 0, 0), (0, 0.3, 0))
    d_hole = make_disc(np.array([0.5, 0.75, 0.0]), Z, 0.15)
    lid_hole = make_disc(np.array([0.4, 0.6, 1.0]), -Z, 0.2)
    out = [
        Surface("floor", rect((0, 0, 0), (1, 0, 0), (0, 1, 0)), holes=(r_hole, d_hole)),
        Surface("part_r", r_hole),
        Surface("part_d", d_hole),
        Surface("lid", rect((0, 0, 1), (0, 1, 0), (1, 0, 0)), holes=(lid_hole,)),
        Surface("x0", rect((0, 0, 0), (0, 1, 0), (0, 0, 1))),
        Surface("x1", rect((1, 0, 0), (0, 0, 1), (0, 1, 0))),
        Surface("y0", rect((0, 0, 0), (0, 0, 1), (1, 0, 0))),
        Surface("y1", rect((0, 1, 0), (1, 0, 0), (0, 0, 1))),
    ]
    return tuple(out)


def back_to_back() -> tuple[Surface, ...]:
    """A zero-thickness plate (two faces in one plane) between two plates."""
    return (
        Surface("lo", rect((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("mid_down", rect((0, 0, 0.5), (0, 1, 0), (1, 0, 0))),
        Surface("mid_up", rect((0, 0, 0.5), (1, 0, 0), (0, 1, 0))),
        Surface("hi", rect((0, 0, 1.0), (0, 1, 0), (1, 0, 0))),
        Surface("small_up", rect((0.2, 0.2, 0.5), (0.3, 0, 0), (0, 0.3, 0))),
    )


def tiles() -> tuple[Surface, ...]:
    """Four tiles in one plane sharing edges, a wall sharing an edge with two of them, a
    facing plate and a disc tile with a hole."""
    out = []
    for a in range(2):
        for b in range(2):
            out.append(Surface(f"t{a}{b}", rect((0.5 * a, 0.5 * b, 0), (0.5, 0, 0), (0, 0.5, 0))))
    hole = make_disc(np.array([1.5, 0.5, 0.0]), Z, 0.1)
    out.append(Surface("dtile", make_disc(np.array([1.5, 0.5, 0.0]), Z, 0.3), holes=(hole,)))
    out.append(Surface("wall", rect((0, 0, 0), (0, 1, 0), (0, 0, 0.6))))
    out.append(Surface("roof", rect((0, 0, 0.7), (0, 1, 0), (2, 0, 0))))
    return tuple(out)


def cylinders() -> tuple[Surface, ...]:
    """A bore (side IN) closed by two end discs, one with a hole; a barrel (side OUT)
    beside it; a plate with a rectangular hole across the barrel."""
    rad, length = 0.2, 0.5
    end_hole = make_disc(np.array([0.05, 0.0, 0.25]), -Z, 0.08)
    plate_hole = rect((0.6, -0.1, -0.3), (0.2, 0, 0), (0, 0.2, 0))
    return (
        Surface("bore", make_cylinder(np.zeros(3), Z, rad, length, CylinderSide.IN)),
        Surface("lo", make_disc(np.array([0, 0, -0.25]), Z, rad)),
        Surface("hi", make_disc(np.array([0, 0, 0.25]), -Z, rad), holes=(end_hole,)),
        Surface(
            "barrel",
            make_cylinder(
                np.array([0.7, 0.0, 0.0]), np.array([0, 1.0, 0]), 0.1, 0.6, CylinderSide.OUT
            ),
        ),
        Surface("plate", rect((0.4, -0.5, -0.3), (0, 1, 0), (0.6, 0, 0)), holes=(plate_hole,)),
        Surface("shelf", rect((0.4, -0.5, 0.3), (0.6, 0, 0), (0, 1, 0))),
    )


def mixed_sizes() -> tuple[Surface, ...]:
    """A 30 m plate with millimetre parts on and above it, a 30 m wall and a small rod."""
    return (
        Surface("deck", rect((-15, -15, 0), (30, 0, 0), (0, 30, 0))),
        Surface("chip", rect((0.0, 0.0, 1e-3), (1e-3, 0, 0), (0, 1e-3, 0))),
        Surface("chip_under", rect((0.0, 0.0, 1e-3), (0, 1e-3, 0), (1e-3, 0, 0))),
        Surface("dot", make_disc(np.array([0.003, 0.0, 2e-3]), -Z, 1e-3)),
        Surface(
            "rod",
            make_cylinder(
                np.array([0.0, 0.004, 1e-3]), np.array([1.0, 0, 0]), 5e-4, 4e-3, CylinderSide.OUT
            ),
        ),
        Surface("wall", rect((-15, 15, 0), (0, 0, 30), (30, 0, 0))),
    )


def moved(
    surfaces: tuple[Surface, ...], angle: float, shift: tuple[float, float, float]
) -> tuple[Surface, ...]:
    """The scene turned about a skew axis and moved."""
    rot = rotation_about_axis(np.array([1.0, -2.0, 0.7]), angle)
    t = np.array(shift, dtype=float)
    return tuple(transform_surface(s, rot, t) for s in surfaces)


def scaled(surfaces: tuple[Surface, ...], factor: float) -> tuple[Surface, ...]:
    """The scene scaled about the origin (shapes rebuilt, holes scaled too)."""

    def one(shape: Shape) -> Shape:
        if shape.kind is ShapeKind.RECT:
            return make_rect(factor * shape.corner, factor * shape.edge_u, factor * shape.edge_v)
        if shape.kind is ShapeKind.DISC:
            return make_disc(factor * shape.center, shape.normal, factor * shape.radius_m)
        return make_cylinder(
            factor * shape.center,
            shape.axis,
            factor * shape.radius_m,
            factor * shape.length_m,
            shape.side,
        )

    def flat(shape: Shape) -> FlatShape:
        assert shape.kind is not ShapeKind.CYLINDER
        return shape

    return tuple(
        Surface(
            s.id,
            one(s.shape),
            holes=tuple(flat(one(h)) for h in s.holes),
            receive_only=s.receive_only,
        )
        for s in surfaces
    )


def all_scenes() -> list[tuple[str, tuple[Surface, ...]]]:
    """Every synthetic scene by name: the base scenes, turned and moved, and scaled."""
    base = [
        ("box_with_parts", box_with_parts()),
        ("back_to_back", back_to_back()),
        ("tiles", tiles()),
        ("cylinders", cylinders()),
        ("mixed_sizes", mixed_sizes()),
    ]
    out = list(base)
    for name, surfs in base:
        out.append((f"{name}_moved", moved(surfs, 0.7, (0.3, -1.2, 2.1))))
    out.append(("box_1mm", scaled(box_with_parts(), 1e-3)))
    out.append(("tiles_30m", scaled(tiles(), 30.0)))
    out.append(("cylinders_1mm_moved", moved(scaled(cylinders(), 1e-3), 2.2, (0.01, 0.0, -0.02))))
    return out


def closed_box() -> tuple[Surface, ...]:
    """Closed inward unit box with a plate, a disc and a shelf inside: every ray from
    every surface strikes something."""
    return (
        Surface("floor", rect((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("lid", rect((0, 0, 1), (0, 1, 0), (1, 0, 0))),
        Surface("x0", rect((0, 0, 0), (0, 1, 0), (0, 0, 1))),
        Surface("x1", rect((1, 0, 0), (0, 0, 1), (0, 1, 0))),
        Surface("y0", rect((0, 0, 0), (0, 0, 1), (1, 0, 0))),
        Surface("y1", rect((0, 1, 0), (1, 0, 0), (0, 0, 1))),
        Surface("plate", rect((0.3, 0.3, 0.4), (0.4, 0, 0), (0, 0.4, 0))),
        Surface("disc", make_disc(np.array([0.5, 0.5, 0.7]), -Z, 0.2)),
        Surface("shelf", rect((0.0, 0.0, 0.5), (0.3, 0, 0), (0, 1.0, 0))),
    )


def threshold_scene() -> tuple[Surface, ...]:
    """Targets on the thresholds of the pruning tests for the unit plate ``base``: a
    plate whose edges the base corners reach exactly along ``(1, 0, 1) / sqrt 2``, a
    coplanar plate and a wall that touch the base along an edge, a disc whose rim is
    above a base edge, and a plate with a hole above the base."""
    hole = rect((0.25, 0.25, 0.6), (0.5, 0, 0), (0, 0.5, 0))
    return (
        Surface("base", rect((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("edge_on", rect((1, 0, 1), (0, 1, 0), (1, 0, 0))),
        Surface("beside", rect((-1, 0, 0), (1, 0, 0), (0, 1, 0))),
        Surface("wall", rect((0, 1, 0), (1, 0, 0), (0, 0, 1))),
        Surface("rim", make_disc(np.array([-0.5, 0.5, 1.0]), -Z, 0.5)),
        Surface("holed", rect((0, 0, 0.6), (0, 1, 0), (1, 0, 0)), holes=(hole,)),
        Surface("under", rect((0, 0, -0.5), (1, 0, 0), (0, 1, 0))),
    )


def threshold_directions() -> np.ndarray:
    """Directions that put corners of ``threshold_scene``'s base on target edges, and
    directions in the base plane."""
    d = np.array(
        [
            (1, 0, 1),
            (0, 0, 1),
            (-1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
            (-1, 0, 0),
            (1, 0, 0),
            (0, -1, 1),
            (1, 0, 0.4),
            (0, 1, -1),
        ],
        dtype=float,
    )
    out: np.ndarray = d / np.linalg.norm(d, axis=1, keepdims=True)
    return out


def prune_scenes() -> list[tuple[str, tuple[Surface, ...]]]:
    """Scenes for the pruning: every scene of ``all_scenes``, the closed box, the
    threshold scene, and the base scenes scaled by 1e-3 and by 30."""
    extra = [("closed_box", closed_box()), ("threshold", threshold_scene())]
    base = [*all_scenes()[:5], *extra]
    out = [*all_scenes(), *extra, ("threshold_moved", moved(threshold_scene(), 0.7, (0, 1, 2)))]
    for factor, tag in ((1e-3, "x1e-3"), (30.0, "x30")):
        out += [(f"{name}_{tag}", scaled(surfs, factor)) for name, surfs in base]
    return out


def emitter_rays(
    surfaces: tuple[Surface, ...], i: int, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rays from surface i: half diffuse about its normal, half uniform on the sphere."""
    rng = np.random.default_rng([seed, i])
    points, normals = sample_starts(surfaces[i], n, rng)
    dirs = cosine_directions(normals, rng.random((n, 2)))
    half = n // 2
    g = rng.normal(size=(n - half, 3))
    dirs[half:] = g / np.linalg.norm(g, axis=1, keepdims=True)
    return points, dirs


def diffuse_rays(
    surfaces: tuple[Surface, ...], i: int, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Production-like rays of surface i: starts, normals and the uniforms of the directions."""
    rng = np.random.default_rng([seed, i])
    points, normals = sample_starts(surfaces[i], n, rng)
    return points, normals, rng.random((n, 2))


def free_rays(surfaces: tuple[Surface, ...], n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rays from random points in the bounding box of the scene, uniform directions."""
    rng = np.random.default_rng(seed)
    anchors = []
    for s in surfaces:
        sh = s.shape
        anchors.append(sh.corner if sh.kind is ShapeKind.RECT else sh.center)
    a = np.array(anchors)
    lo, hi = a.min(axis=0) - 0.5, a.max(axis=0) + 0.5
    points = lo + (hi - lo) * rng.random((n, 3))
    g = rng.normal(size=(n, 3))
    return points, g / np.linalg.norm(g, axis=1, keepdims=True)


def edge_rays() -> tuple[tuple[Surface, ...], np.ndarray, np.ndarray]:
    """The tiles scene with rays that lie in the tile plane (zero denominator), end on a
    shared tile edge or corner, graze the wall, or end on the rim of the disc hole."""
    pts = []
    dirs = []
    for x in (0.25, 0.5, 0.75):
        pts.append((x, -0.5, 0.0))
        dirs.append((0.0, 1.0, 0.0))
        pts.append((x, 0.25, 0.3))
        dirs.append((0.0, 0.0, -1.0))
    for y in (0.0, 0.5, 1.0):
        pts.append((0.5, y, 0.4))
        dirs.append((0.0, 0.0, -1.0))
    pts.append((0.5, 0.5, 0.4))
    dirs.append((0.0, 0.0, 1.0))
    for ang in np.linspace(0.0, 2.0 * math.pi, 9):
        pts.append((1.5 + 0.1 * math.cos(ang), 0.5 + 0.1 * math.sin(ang), 0.2))
        dirs.append((0.0, 0.0, -1.0))
        pts.append((1.5 + 0.3 * math.cos(ang), 0.5 + 0.3 * math.sin(ang), 0.2))
        dirs.append((0.0, 0.0, -1.0))
    pts.append((0.3, 0.3, 0.6))
    dirs.append((-1.0, 0.0, 0.0))
    pts.append((-0.5, 0.5, 0.0))
    dirs.append((1.0, 0.0, 0.0))
    return tiles(), np.array(pts, dtype=float), np.array(dirs, dtype=float)
