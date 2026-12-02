"""Tests of tcs.geometry.holes: in-plane tests and the hole fit test."""

import numpy as np
from tcs.geometry.holes import hole_problem, in_any_hole, inside_flat
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect

PLATE = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))


def test_inside_flat_rect_strict_and_inclusive() -> None:
    """Edge points are inside only for the inclusive test."""
    pts = np.array([[0.5, 0.5, 0], [0.0, 0.5, 0], [1.2, 0.5, 0]])
    assert inside_flat(PLATE, pts, strict=False).tolist() == [True, True, False]
    assert inside_flat(PLATE, pts, strict=True).tolist() == [True, False, False]


def test_inside_flat_disc() -> None:
    """Disc test uses the in-plane radius."""
    d = make_disc(np.zeros(3), np.array([0, 0, 1.0]), 0.25)
    pts = np.array([[0.0, 0.0, 0], [0.25, 0.0, 0], [0.26, 0.0, 0]])
    assert inside_flat(d, pts, strict=False).tolist() == [True, True, False]
    assert inside_flat(d, pts, strict=True).tolist() == [True, False, False]


def test_in_any_hole() -> None:
    """Points in any of several holes are flagged."""
    h1 = make_disc(np.array([0.25, 0.25, 0]), np.array([0, 0, 1.0]), 0.1)
    h2 = make_rect(np.array([0.6, 0.6, 0]), np.array([0.2, 0, 0]), np.array([0, 0.2, 0]))
    s = Surface("p", PLATE, holes=(h1, h2))
    pts = np.array([[0.25, 0.25, 0], [0.7, 0.7, 0], [0.5, 0.5, 0]])
    assert in_any_hole(s, pts).tolist() == [True, True, False]


def test_hole_problem() -> None:
    """A hole must be coplanar and inside; cylinders take no holes."""
    good = make_disc(np.array([0.5, 0.5, 0]), np.array([0, 0, -1.0]), 0.2)
    off_plane = make_disc(np.array([0.5, 0.5, 0.01]), np.array([0, 0, 1.0]), 0.2)
    outside = make_rect(np.array([0.9, 0.9, 0]), np.array([0.2, 0, 0]), np.array([0, 0.2, 0]))
    assert hole_problem(PLATE, good) is None
    assert hole_problem(PLATE, off_plane) is not None
    assert hole_problem(PLATE, outside) is not None
    cyl = make_cylinder(np.zeros(3), np.array([1.0, 0, 0]), 0.1, 1.0, CylinderSide.OUT)
    assert hole_problem(cyl, good) is not None
