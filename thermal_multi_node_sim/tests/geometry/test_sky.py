"""Tests of tcs.geometry.sky: region membership, ownership, shares, the escaped split.

Closed forms (Nusselt unit-sphere analogy: the factor from a plane element to a set of
directions is the projection of that set onto the element's plane, divided by pi):
- face looking at the centre of a cap of half angle h: the cap projects to a disc of
  radius sin h, so the share is sin^2 h;
- face at right angles to the cap axis: the visible half of the cap projects to a
  circular segment of area h - sin h cos h, so the share is (h - sin h cos h) / pi
  (h <= 90 deg).
These give the reading aid of the spec: 0.25 / 0.50 / 0.75 / 0.93 / 1.00 and
0.03 / 0.09 / 0.20 / 0.34 / 0.50 for 30 / 45 / 60 / 75 / 90 deg.
The map is deterministic; its error is the discretisation of the cap edge by D map
directions: worst measured 0.0013 for D = 10,000 (0.0049 for D = 2,000). Bound: 0.004.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from tcs.geometry.shapes import Surface, make_disc, make_rect
from tcs.geometry.sky import (
    SkyRegion,
    in_region,
    make_cap,
    make_patch,
    overlap_shares,
    owner_index,
    raw_shares,
    region_problem,
    sphere_shares,
    split_all,
    split_escaped,
)
from tcs.geometry.transform import transform_surface
from tcs.geometry.visibility import surface_facets
from tests.geometry.serial import visibility_of

D = 10_000
TOL = 0.004
HALF_DEG = (30.0, 45.0, 60.0, 75.0, 90.0)
X, Y, Z = np.eye(3)


def _lone_split(
    normal: np.ndarray, regions: tuple[SkyRegion, ...], rot: np.ndarray = np.eye(3)
) -> np.ndarray:
    """Split of a lone disc facing ``normal``."""
    vm = visibility_of((Surface("p", make_disc(np.zeros(3), normal, 0.1)),), D)
    n, s, v = surface_facets(vm, 0)
    out: np.ndarray = split_escaped(n, s, v, vm.directions, rot, regions)
    return out


@pytest.mark.parametrize("half", HALF_DEG)
def test_face_toward_cap_centre(half: float) -> None:
    """A face looking at the cap centre has sin^2(h) of its view in it."""
    h = math.radians(half)
    split = _lone_split(Y, (make_cap(Y, h),))
    assert abs(split[1] - math.sin(h) ** 2) < TOL
    assert math.isclose(float(split.sum()), 1.0)


@pytest.mark.parametrize("half", HALF_DEG)
def test_face_at_right_angles_to_cap(half: float) -> None:
    """A face at right angles to the cap axis has (h - sin h cos h) / pi in it."""
    h = math.radians(half)
    split = _lone_split(X, (make_cap(Y, h),))
    assert abs(split[1] - (h - math.sin(h) * math.cos(h)) / math.pi) < TOL


def test_reading_aid_values() -> None:
    """The two closed forms reproduce the rounded values of the spec."""
    hs = [math.radians(a) for a in HALF_DEG]
    assert [round(math.sin(h) ** 2, 2) for h in hs] == [0.25, 0.5, 0.75, 0.93, 1.0]
    perp = [round((h - math.sin(h) * math.cos(h)) / math.pi, 2) for h in hs]
    assert perp == [0.03, 0.09, 0.2, 0.34, 0.5]


@pytest.mark.parametrize("half", HALF_DEG)
def test_cap_share_of_sphere(half: float) -> None:
    """A lone cap owns (1 - cos h) / 2 of the sphere, also by dense count."""
    h = math.radians(half)
    cap = make_cap(-Z, h)
    assert math.isclose(sphere_shares((cap,))[0], (1.0 - math.cos(h)) / 2.0)
    assert abs(overlap_shares((cap,))[0, 0] - (1.0 - math.cos(h)) / 2.0) < 1e-4


def test_first_listed_region_owns_overlap() -> None:
    """Directions in two regions belong to the first; shares follow."""
    big, small = make_cap(Y, math.radians(60.0)), make_cap(Y, math.radians(30.0))
    dirs = np.array([Y, (Y + X) / math.sqrt(2.0), -Y])
    assert owner_index((small, big), dirs).tolist() == [0, 1, -1]
    assert owner_index((big, small), dirs).tolist() == [0, 0, -1]
    shares = sphere_shares((small, big))
    assert math.isclose(shares[0], 0.5 * (1 - math.cos(math.radians(30.0))))
    expect_big = 0.5 * (math.cos(math.radians(30.0)) - math.cos(math.radians(60.0)))
    assert abs(shares[1] - expect_big) < 1e-4
    assert sphere_shares((big, small))[1] == 0.0
    assert abs(overlap_shares((small, big))[0, 1] - shares[0]) < 1e-4


def test_patch_wrapping_through_360() -> None:
    """A patch from 350 to 10 deg equals one from 350 to 370 deg and wraps through ram."""
    el = (math.radians(-10.0), math.radians(40.0))
    wrap_a = make_patch((math.radians(350.0), math.radians(10.0)), el)
    wrap_b = make_patch((math.radians(350.0), math.radians(370.0)), el)
    dirs = np.array([X, -X, [math.cos(0.1), math.sin(0.1), 0.0], [math.cos(0.2), -0.5, 0]])
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    assert in_region(wrap_a, dirs).tolist() == [True, False, True, False]
    assert in_region(wrap_b, dirs).tolist() == [True, False, True, False]
    expect = 20.0 / 360.0 * 0.5 * (math.sin(el[1]) - math.sin(el[0]))
    assert math.isclose(raw_shares((wrap_a,))[0], expect)
    assert abs(overlap_shares((wrap_a,))[0, 0] - expect) < 1e-4


def test_patch_elevation_positive_toward_zenith() -> None:
    """Elevation is positive toward -z (zenith); azimuth runs from +x toward +y."""
    up = make_patch((0.0, 2.0 * math.pi), (math.radians(80.0), math.radians(90.0)))
    stbd = make_patch((math.radians(80.0), math.radians(100.0)), (-0.1, 0.1))
    assert in_region(up, -Z[None, :]).tolist() == [True]
    assert in_region(up, Z[None, :]).tolist() == [False]
    assert in_region(stbd, np.array([Y, -Y])).tolist() == [True, False]


def test_region_problem() -> None:
    """Malformed regions are reported."""
    assert region_problem(make_cap(Y, 0.0)) is not None
    assert region_problem(make_cap(Y, 1.0)) is None
    assert region_problem(make_patch((0.0, 1.0), (0.5, 0.2))) is not None
    assert region_problem(make_patch((1.0, 1.0), (0.0, 0.2))) is not None


def test_rotating_surface_and_regions_together_changes_nothing() -> None:
    """Turning the face and the regions by one rotation leaves the split unchanged."""
    q = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    plate = Surface("p", make_rect(np.zeros(3), 0.1 * X, 0.1 * Y))
    regions = (make_cap(np.array([0.2, 0.3, 0.9]), 0.7), make_cap(X, 1.0))
    turned = tuple(make_cap(q @ r.toward, r.half_angle_rad) for r in regions)
    vm0 = visibility_of((plate,), D)
    vm1 = visibility_of((transform_surface(plate, q, np.zeros(3)),), D)
    s0 = split_all(vm0, np.eye(3), regions)
    s1 = split_all(vm1, np.eye(3), turned)
    s2 = split_all(vm0, q, turned)
    assert np.max(np.abs(s0 - s1)) < TOL
    assert np.array_equal(s0, s2)


def test_frame_rule_turns_site_into_station() -> None:
    """A site +x face turned onto station +y sees a starboard hemisphere cap fully."""
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    split = _lone_split(X, (make_cap(Y, math.radians(90.0)),), rot)
    assert split[1] == pytest.approx(1.0) and split[0] == pytest.approx(0.0)


def test_blind_map_falls_back_to_unblocked_hemisphere() -> None:
    """An all-zero map splits like an unblocked surface; a full-sphere region takes all."""
    vm = visibility_of((Surface("p", make_disc(np.zeros(3), Y, 0.1)),), 2000)
    blind = replace(vm, vis=np.zeros_like(vm.vis))
    cone = (make_cap(Y, math.radians(60.0)),)
    assert np.array_equal(split_all(blind, np.eye(3), cone), split_all(vm, np.eye(3), cone))
    whole = (make_cap(Z, math.pi),)
    assert split_all(blind, np.eye(3), whole).tolist() == [[0.0, 1.0]]
    n, s, v = surface_facets(blind, 0)
    assert split_escaped(n, s, v, blind.directions, np.eye(3), whole).tolist() == [0.0, 1.0]
