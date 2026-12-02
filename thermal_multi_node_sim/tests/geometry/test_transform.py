"""Tests of tcs.geometry.transform: rigid moves, axis rotations, pivots."""

import math

import numpy as np
import pytest
from tcs.geometry.shapes import (
    CylinderSide,
    Surface,
    make_cylinder,
    make_disc,
    make_rect,
    shape_area,
    shape_normal,
    surface_area,
)
from tcs.geometry.transform import (
    rotation_about_axis,
    transform_shape,
    transform_surface,
    translation_for_pivot,
)


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation about an axis."""
    out: np.ndarray = rotation_about_axis(axis, angle)
    return out


def test_rotation_about_axis() -> None:
    """A quarter turn about +z takes +x to +y; the matrix is proper."""
    r = rotation_about_axis(np.array([0, 0, 2.0]), math.pi / 2)
    assert np.allclose(r @ [1, 0, 0], [0, 1, 0])
    assert np.isclose(np.linalg.det(r), 1.0) and np.allclose(r @ r.T, np.eye(3))


def test_pivot_point_stays_fixed() -> None:
    """Turning about a pivot leaves the pivot where it is."""
    r = rotation_about_axis(np.array([0, 1.0, 0]), 0.9)
    p = np.array([0.00625, 0.0, 0.075])
    t = translation_for_pivot(r, p)
    assert np.allclose(r @ p + t, p)


def test_transform_preserves_area_and_rotates_normal() -> None:
    """A rigid move keeps the area and turns the normal."""
    rot = _rot(np.array([1.0, 2.0, 3.0]), 0.7)
    r = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 2.0, 0]))
    moved = transform_shape(r, rot, np.array([1.0, -2.0, 0.5]))
    assert shape_area(moved) == pytest.approx(2.0)
    assert moved.kind is r.kind
    assert np.allclose(shape_normal(moved), rot @ np.array([0, 0, 1.0]))
    cyl = make_cylinder(np.zeros(3), np.array([0, 0, 1.0]), 0.1, 1.0, CylinderSide.OUT)
    moved_c = transform_shape(cyl, rot, np.zeros(3))
    assert moved_c.kind is cyl.kind
    assert np.allclose(moved_c.axis, rot[:, 2])


def test_transform_surface_moves_holes() -> None:
    """Holes move with their surface."""
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_disc(np.array([0.5, 0.5, 0.0]), np.array([0, 0, 1.0]), 0.1)
    s = Surface("p", plate, holes=(hole,), receive_only=True)
    m = transform_surface(s, _rot(np.array([0, 1.0, 0]), 0.3), np.array([0, 0, 2.0]))
    assert m.receive_only and m.id == "p"
    assert surface_area(m) == pytest.approx(surface_area(s))
    assert np.allclose(m.holes[0].center, m.shape.corner + 0.5 * (m.shape.edge_u + m.shape.edge_v))


def test_transform_rejects_reflection() -> None:
    """A reflection is not a rotation."""
    r = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    with pytest.raises(ValueError):
        transform_shape(r, np.diag([1.0, 1.0, -1.0]), np.zeros(3))
