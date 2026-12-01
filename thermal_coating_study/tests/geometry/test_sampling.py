"""Tests of tcs.geometry.sampling: ray starts, diffuse directions, facets, map points."""

import math

import numpy as np
import pytest
from tcs.geometry.holes import in_any_hole
from tcs.geometry.sampling import (
    cosine_directions,
    flux_facets,
    refine_factor,
    sample_starts,
    sample_uniform,
    visibility_points,
)
from tcs.geometry.shapes import (
    CylinderSide,
    Surface,
    make_cylinder,
    make_disc,
    make_rect,
    perpendicular_basis,
)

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
    mp = visibility_points(Surface("d", disc), 1)
    assert mp.points.shape == (36, 3)
    assert np.allclose(mp.points.mean(axis=0), [1.0, 2.0, 3.0])
    cyl = make_cylinder(np.zeros(3), np.array([0, 0, 1.0]), 0.1, 0.6, CylinderSide.OUT)
    mp = visibility_points(Surface("c", cyl), 1)
    assert mp.points.shape == (36, 3) and np.bincount(mp.point_facet).tolist() == [3] * 12
    radial = mp.points[:, :2] / 0.1
    assert np.allclose(np.sum(radial * mp.facet_normals[mp.point_facet][:, :2], axis=1), 1.0)
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_rect(np.zeros(3), np.array([0.5, 0, 0]), np.array([0, 0.5, 0]))
    mp = visibility_points(Surface("p", plate, holes=(hole,)), 1)
    assert mp.points.shape == (27, 3)


PLATE = make_rect(np.array([0.1, -0.2, 0.3]), np.array([0.7, 0.1, 0]), np.array([-0.1, 0.7, 0.9]))
DISC = make_disc(np.array([1.0, 2.0, 3.0]), np.array([0.6, 0.0, 0.8]), 0.3)
CYL = make_cylinder(np.array([0.5, 0, 1]), np.array([0, 0.6, 0.8]), 0.1, 0.6, CylinderSide.IN)


def _old_rect(corner: np.ndarray, eu: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """The 36 rectangle points as written before the refinement setting existed."""
    c = (np.arange(6) + 0.5) / 6
    uu, vv = np.meshgrid(c, c, indexing="ij")
    out: np.ndarray = corner + uu.reshape(-1, 1) * eu + vv.reshape(-1, 1) * ev
    return out


def test_k1_rect_and_hole_match_old_points() -> None:
    """Refinement 1 gives the old rectangle points bit for bit, also with a hole."""
    mp = visibility_points(Surface("p", PLATE), 1)
    assert np.array_equal(mp.points, _old_rect(PLATE.corner, PLATE.edge_u, PLATE.edge_v))
    assert np.array_equal(mp.point_facet, np.zeros(36, dtype=np.int64))
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    hole = make_disc(np.array([0.4, 0.55, 0]), np.array([0, 0, 1.0]), 0.3)
    s = Surface("p", plate, holes=(hole,))
    old = _old_rect(plate.corner, plate.edge_u, plate.edge_v)
    old = old[~in_any_hole(s, old)]
    mp = visibility_points(s, 1)
    assert 0 < old.shape[0] < 36 and np.array_equal(mp.points, old)


def test_k1_disc_matches_old_points() -> None:
    """Refinement 1 gives the old disc points bit for bit."""
    dphi = 2.0 * math.pi / 12
    edges = DISC.radius_m * np.sqrt(np.arange(4) / 3)
    r1, r2 = edges[:-1], edges[1:]
    rho_ring = 2.0 * (r2**3 - r1**3) / (3.0 * (r2**2 - r1**2)) * math.sin(dphi / 2) / (dphi / 2)
    rho = np.repeat(rho_ring, 12)
    phi = np.tile(dphi * (np.arange(12) + 0.5), 3)
    e1, e2 = perpendicular_basis(DISC.normal)
    old = DISC.center + (rho * np.cos(phi))[:, None] * e1 + (rho * np.sin(phi))[:, None] * e2
    mp = visibility_points(Surface("d", DISC), 1)
    assert np.array_equal(mp.points, old)


def test_k1_cylinder_matches_old_points() -> None:
    """Refinement 1 gives the old cylinder points and facets bit for bit."""
    phi = 2.0 * math.pi * (np.arange(12) + 0.5) / 12
    along = ((np.arange(3) + 0.5) / 3 - 0.5) * CYL.length_m
    e1, e2 = perpendicular_basis(CYL.axis)
    radial = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    old = (
        CYL.center
        + CYL.radius_m * np.repeat(radial, 3, axis=0)
        + np.tile(along, 12)[:, None] * CYL.axis
    )
    mp = visibility_points(Surface("c", CYL), 1)
    assert np.array_equal(mp.points, old)
    assert np.array_equal(mp.point_facet, np.repeat(np.arange(12), 3))


def test_k2_counts_and_centres() -> None:
    """Refinement 2 gives 144 points; rectangle and disc points average to the centre."""
    mp = visibility_points(Surface("p", PLATE), 2)
    assert mp.points.shape == (144, 3)
    centre = PLATE.corner + 0.5 * PLATE.edge_u + 0.5 * PLATE.edge_v
    assert np.allclose(mp.points.mean(axis=0), centre, atol=1e-12)
    mp = visibility_points(Surface("d", DISC), 2)
    assert mp.points.shape == (144, 3)
    assert np.allclose(mp.points.mean(axis=0), DISC.center, atol=1e-12)
    mp = visibility_points(Surface("c", CYL), 2)
    assert mp.points.shape == (144, 3)
    assert np.bincount(mp.point_facet).tolist() == [12] * 12


def test_k2_disc_rings_are_equal_area() -> None:
    """Six rings of 24 points each; ring radii follow the equal-area centroid rule."""
    mp = visibility_points(Surface("d", DISC), 2)
    rho = np.linalg.norm(mp.points - DISC.center, axis=1)
    rings = np.unique(np.round(rho, 12))
    assert rings.size == 6
    assert [int(np.sum(np.isclose(rho, r))) for r in rings] == [24] * 6
    edges = DISC.radius_m * np.sqrt(np.arange(7) / 6)
    assert np.allclose(np.diff(edges**2), DISC.radius_m**2 / 6)
    r1, r2 = edges[:-1], edges[1:]
    half = math.pi / 24
    expect = 2.0 * (r2**3 - r1**3) / (3.0 * (r2**2 - r1**2)) * math.sin(half) / half
    assert np.allclose(rings, expect)


def test_k2_cylinder_points_stay_in_their_facet() -> None:
    """Each cylinder point lies within 15 deg of its facet normal, two per facet angle."""
    mp = visibility_points(Surface("c", CYL), 2)
    radial = mp.points - CYL.center
    radial -= np.outer(radial @ CYL.axis, CYL.axis)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    cos = np.abs(np.sum(radial * mp.facet_normals[mp.point_facet], axis=1))
    assert np.allclose(cos, math.cos(math.radians(7.5)))
    assert np.unique(np.round(mp.points @ CYL.axis, 12)).size == 6


def test_refine_factor() -> None:
    """36 k^2 gives k; other counts raise."""
    assert [refine_factor(n) for n in (36, 144, 324, 576)] == [1, 2, 3, 4]
    for bad in (0, 35, 72, 100):
        with pytest.raises(ValueError, match="36 k"):
            refine_factor(bad)
