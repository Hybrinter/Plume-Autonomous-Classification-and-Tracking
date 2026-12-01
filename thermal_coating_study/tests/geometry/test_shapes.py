"""Tests of tcs.geometry.shapes: constructors, measures, rigid moves."""

import math

import numpy as np
import pytest
from tcs.geometry.shapes import (
    CylinderSide,
    Surface,
    axis_vector,
    make_axis_rect,
    make_cylinder,
    make_disc,
    make_rect,
    perpendicular_basis,
    shape_area,
    shape_normal,
    shape_problem,
    surface_area,
)


def test_rect_area_and_normal() -> None:
    """Rectangle area is |u x v| and the normal is u x v."""
    r = make_rect(np.zeros(3), np.array([2.0, 0, 0]), np.array([0, 3.0, 0]))
    assert shape_area(r) == pytest.approx(6.0)
    assert np.allclose(shape_normal(r), [0, 0, 1])


def test_rect_rejects_non_perpendicular_edges() -> None:
    """Edges that are not perpendicular raise."""
    with pytest.raises(ValueError):
        make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0.1, 1.0, 0]))


def test_disc_and_cylinder_area() -> None:
    """Disc and cylinder areas follow the closed forms."""
    d = make_disc(np.zeros(3), np.array([0, 0, 5.0]), 0.5)
    c = make_cylinder(np.zeros(3), np.array([1.0, 0, 0]), 0.2, 0.7, CylinderSide.IN)
    assert shape_area(d) == pytest.approx(math.pi * 0.25)
    assert shape_area(c) == pytest.approx(2 * math.pi * 0.2 * 0.7)
    assert np.allclose(d.normal, [0, 0, 1])
    assert shape_problem(d) is None and shape_problem(c) is None


def test_surface_area_subtracts_holes() -> None:
    """Surface area is the shape area minus its holes."""
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_disc(np.array([0.5, 0.5, 0.0]), np.array([0, 0, 1.0]), 0.1)
    s = Surface("p", plate, holes=(hole,))
    assert surface_area(s) == pytest.approx(1.0 - math.pi * 0.01)


def test_axis_vector() -> None:
    """Axis names map to unit vectors; others raise."""
    assert np.allclose(axis_vector("-z"), [0, 0, -1])
    with pytest.raises(ValueError):
        axis_vector("z")


def test_perpendicular_basis_is_right_handed() -> None:
    """e1 x e2 equals the normal for arbitrary normals."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        e1, e2 = perpendicular_basis(n)
        assert np.allclose(np.cross(e1, e2), n)
        assert abs(np.dot(e1, n)) < 1e-12


def test_axis_rect_normal_and_extent() -> None:
    """The aligned file form gives the stated normal, plane and spans."""
    r = make_axis_rect("-y", (-0.1, 0.1), -0.075, (0.0, 0.15))
    assert np.allclose(shape_normal(r), [0, -1, 0])
    assert shape_area(r) == pytest.approx(0.03)
    assert np.isclose(r.corner[1], -0.075)
    r = make_axis_rect("+x", 0.1, (-0.05, 0.05), (0.05, 0.1))
    assert np.allclose(shape_normal(r), [1, 0, 0]) and np.isclose(r.corner[0], 0.1)
    with pytest.raises(ValueError):
        make_axis_rect("+z", (0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
    with pytest.raises(ValueError):
        make_axis_rect("+z", (1.0, 0.0), (0.0, 1.0), 0.0)
