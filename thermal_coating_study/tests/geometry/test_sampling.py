"""Tests of tcs.geometry.sampling: ray starts, diffuse directions, facets, map points."""

import math

import numpy as np
from tcs.geometry.holes import in_any_hole
from tcs.geometry.sampling import (
    cosine_directions,
    flux_facets,
    sample_starts,
    sample_uniform,
    visibility_points,
)
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect

N = 40_000


def test_disc_samples_are_area_uniform() -> None:
    """Mean squared radius of a uniform disc sample is R^2 / 2 (5 sigma)."""
    d = make_disc(np.zeros(3), np.array([0, 0, 1.0]), 2.0)
    pts, nrm = sample_uniform(d, np.random.default_rng(1).random((N, 2)))
    r2 = np.sum(pts**2, axis=1)
    sigma = np.std(r2) / math.sqrt(N)
    assert abs(np.mean(r2) - 2.0) < 5 * sigma
    assert np.allclose(nrm, [0, 0, 1])


def test_cylinder_sample_normals() -> None:
    """Cylinder normals are radial: outward for OUT, inward for IN."""
    for side, sign in ((CylinderSide.OUT, 1.0), (CylinderSide.IN, -1.0)):
        c = make_cylinder(np.zeros(3), np.array([0, 0, 1.0]), 0.5, 2.0, side)
        pts, nrm = sample_uniform(c, np.random.default_rng(2).random((1000, 2)))
        radial = pts.copy()
        radial[:, 2] = 0.0
        assert np.allclose(np.linalg.norm(radial, axis=1), 0.5)
        assert np.allclose(nrm, sign * radial / 0.5)
        assert np.all(np.abs(pts[:, 2]) <= 1.0)


def test_cosine_directions_mean_cosine() -> None:
    """Diffuse directions have mean cosine 2/3 about their normal (5 sigma)."""
    n = np.tile(np.array([[0.6, 0.0, 0.8]]), (N, 1))
    d = cosine_directions(n, np.random.default_rng(4).random((N, 2)))
    cos = d @ np.array([0.6, 0.0, 0.8])
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.all(cos >= 0.0)
    assert abs(np.mean(cos) - 2.0 / 3.0) < 5 * np.std(cos) / math.sqrt(N)


def test_starts_avoid_holes_and_are_deterministic() -> None:
    """No start lies in a hole; same generator state gives the same starts."""
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_disc(np.array([0.5, 0.5, 0]), np.array([0, 0, 1.0]), 0.4)
    s = Surface("p", plate, holes=(hole,))
    p1, _ = sample_starts(s, 5000, np.random.default_rng(9))
    p2, _ = sample_starts(s, 5000, np.random.default_rng(9))
    assert p1.shape == (5000, 3)
    assert not np.any(in_any_hole(s, p1))
    assert np.array_equal(p1, p2)


def test_flux_facets() -> None:
    """Flat shapes have one facet; cylinders twelve radial facets with equal shares."""
    plate = make_rect(np.zeros(3), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    n, s = flux_facets(Surface("p", plate))
    assert np.allclose(n, [[0, 0, -1]]) and np.allclose(s, [1.0])
    cyl = make_cylinder(np.zeros(3), np.array([1.0, 0, 0]), 0.1, 1.0, CylinderSide.IN)
    n, s = flux_facets(Surface("c", cyl))
    assert n.shape == (12, 3) and np.allclose(s, 1 / 12) and math.isclose(s.sum(), 1.0)
    assert np.allclose(n[:, 0], 0.0) and np.allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.allclose(n.sum(axis=0), 0.0, atol=1e-12)


def test_visibility_points_layout() -> None:
    """36 points per shape; disc points average to the centre; holes drop points."""
    disc = make_disc(np.array([1.0, 2.0, 3.0]), np.array([0, 1.0, 0]), 0.3)
    mp = visibility_points(Surface("d", disc))
    assert mp.points.shape == (36, 3)
    assert np.allclose(mp.points.mean(axis=0), [1.0, 2.0, 3.0])
    cyl = make_cylinder(np.zeros(3), np.array([0, 0, 1.0]), 0.1, 0.6, CylinderSide.OUT)
    mp = visibility_points(Surface("c", cyl))
    assert mp.points.shape == (36, 3) and np.bincount(mp.point_facet).tolist() == [3] * 12
    radial = mp.points[:, :2] / 0.1
    assert np.allclose(np.sum(radial * mp.facet_normals[mp.point_facet][:, :2], axis=1), 1.0)
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_rect(np.zeros(3), np.array([0.5, 0, 0]), np.array([0, 0.5, 0]))
    mp = visibility_points(Surface("p", plate, holes=(hole,)))
    assert mp.points.shape == (27, 3)
