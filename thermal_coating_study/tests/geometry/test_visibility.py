"""Tests of tcs.geometry.visibility: map values, escaped fraction, lookup.

The map is deterministic, so its tolerances come from the discretisation, not from
Monte Carlo: 36 sample points per surface and a Fibonacci set of D directions. Measured
errors are quoted next to each bound.
"""

import math

import numpy as np
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect
from tcs.geometry.visibility import (
    DirectionLookup,
    compute_visibility,
    fibonacci_directions,
    map_escaped_fraction,
    surface_facets,
)
from tcs.radiation import parallel_rect_view_factor

D = 2000
Z = np.array([0.0, 0.0, 1.0])


def _plate(z: float, up: bool, sid: str, receive_only: bool = False) -> Surface:
    """Unit square centred on the z axis at height z."""
    u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    if not up:
        u, v = v, u
    return Surface(sid, make_rect(np.array([-0.5, -0.5, z]), u, v), receive_only=receive_only)


def test_fibonacci_directions_are_unit_and_balanced() -> None:
    """Directions are unit vectors with a near-zero mean."""
    d = fibonacci_directions(D)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.all(np.abs(d.mean(axis=0)) < 1e-3)


def test_isolated_plate_sees_its_whole_hemisphere() -> None:
    """Visibility 1 above the horizon, 0 below; escaped fraction 1."""
    vm = compute_visibility((_plate(0.0, True, "a"),), D)
    up = vm.directions @ Z > 0.0
    assert np.all(vm.vis[0, up] == 1.0) and np.all(vm.vis[0, ~up] == 0.0)
    assert abs(map_escaped_fraction(vm)[0] - 1.0) < 1e-12
    quadrature = 4.0 / D * float(np.sum(np.maximum(vm.directions @ Z, 0.0)))
    assert abs(quadrature - 1.0) < 1e-4  # exact for +z: Fibonacci z is a midpoint rule


def test_blocker_hides_its_directions() -> None:
    """Behind a parallel plate the map escape is 1 minus the closed-form view factor."""
    vm = compute_visibility((_plate(0.0, True, "a"), _plate(1.0, False, "b", True)), D)
    look = DirectionLookup(vm.directions)
    zenith = int(look.nearest(Z[None, :])[0])
    assert vm.vis[0, zenith] == 0.0
    expect = 1.0 - parallel_rect_view_factor(1.0, 1.0, 1.0)
    got = map_escaped_fraction(vm)
    assert abs(got[0] - expect) < 0.005  # measured -0.0013 (36 points, 2000 directions)
    assert abs(got[1] - expect) < 0.005  # measured -0.0021


def test_cylinder_facets() -> None:
    """Cylinder facets have radial normals and equal shares; a lone barrel sees all."""
    cyl = make_cylinder(np.zeros(3), np.array([1.0, 0, 0]), 0.1, 0.4, CylinderSide.OUT)
    vm = compute_visibility((Surface("c", cyl),), D)
    normals, shares, vis = surface_facets(vm, 0)
    assert normals.shape == (12, 3) and np.allclose(shares, 1.0 / 12.0)
    assert np.allclose(normals[:, 0], 0.0) and np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert abs(map_escaped_fraction(vm)[0] - 1.0) < 1e-12
    assert np.all(vm.points_used == 3)


def test_bore_escape_against_closed_form() -> None:
    """A tube bore escapes through its two ends: 2 r (1 - F_dd) / (2 L).

    Closed form from Incropera Table 13.2 (coaxial discs) by summation and reciprocity.
    """
    rad, length = 0.2, 0.5
    bore = make_cylinder(np.zeros(3), Z, rad, length, CylinderSide.IN)
    vm = compute_visibility((Surface("b", bore),), 4000)
    a = rad / length
    s = 2.0 + 1.0 / (a * a)
    f_dd = 0.5 * (s - math.sqrt(s * s - 4.0))
    expect = rad * (1.0 - f_dd) / length
    assert abs(map_escaped_fraction(vm)[0] - expect) < 0.03  # measured -0.011 (3 axial points)


def test_lookup_returns_nearest() -> None:
    """Slightly perturbed map directions look up their own index."""
    d = fibonacci_directions(500)
    look = DirectionLookup(d)
    q = 3.0 * (d + 1e-4 * np.random.default_rng(1).normal(size=d.shape))
    assert np.array_equal(look.nearest(q), np.arange(500))


def test_disc_map_has_one_facet() -> None:
    """A disc has one facet with 36 points."""
    vm = compute_visibility((Surface("d", make_disc(np.zeros(3), -Z, 0.1)),), 200)
    assert vm.facet_normals.shape == (1, 3) and vm.points_used[0] == 36
    assert np.allclose(vm.facet_normals[0], -Z)
