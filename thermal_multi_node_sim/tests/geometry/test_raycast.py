"""Tests of tcs.geometry.raycast: hit distances, sides, holes, ties."""

import numpy as np
from tcs.geometry.raycast import build_scene, cast, hit_distances
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect

UP = np.array([[0.0, 0.0, 1.0]])
DOWN = np.array([[0.0, 0.0, -1.0]])


def _plate(z: float, up: bool, sid: str) -> Surface:
    """Unit square at height z centred on the origin, facing +z or -z."""
    u, v = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    if not up:
        u, v = v, u
    return Surface(sid, make_rect(np.array([-0.5, -0.5, z]), u, v))


def test_rect_front_and_back() -> None:
    """A ray against the normal strikes the front; along it, the back."""
    scene = build_scene((_plate(1.0, False, "a"),))
    t, back = hit_distances(scene, np.zeros((1, 3)), UP)
    assert np.isclose(t[0, 0], 1.0) and not back[0, 0]
    scene = build_scene((_plate(1.0, True, "a"),))
    hit, front = cast(scene, np.zeros((1, 3)), UP, -1)
    assert hit[0] == 0 and not front[0]


def test_coincident_opposite_faces_front_wins() -> None:
    """Of two faces in one plane the one struck on its front wins, in any order."""
    a, b = _plate(1.0, True, "a"), _plate(1.0, False, "b")
    for surfs, expect in (((a, b), 1), ((b, a), 0)):
        hit, front = cast(build_scene(surfs), np.zeros((1, 3)), UP, -1)
        assert hit[0] == expect and front[0]
        hit, front = cast(build_scene(surfs), np.array([[0.0, 0.0, 2.0]]), DOWN, -1)
        assert hit[0] == 1 - expect and front[0]


def test_disc_radius() -> None:
    """Disc hits inside the radius only."""
    d = Surface("d", make_disc(np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), 0.3))
    pts = np.array([[0.0, 0, 0], [0.29, 0, 0], [0.31, 0, 0]])
    hit, front = cast(build_scene((d,)), pts, np.repeat(UP, 3, axis=0), -1)
    assert hit.tolist() == [0, 0, -1] and front[:2].all()


def test_cylinder_sides_and_self_hit() -> None:
    """OUT is struck on its front from outside; IN from inside, including by itself."""
    axis = np.array([1.0, 0, 0])
    out = Surface("o", make_cylinder(np.zeros(3), axis, 0.5, 2.0, CylinderSide.OUT))
    inn = Surface("i", make_cylinder(np.zeros(3), axis, 0.5, 2.0, CylinderSide.IN))
    start = np.array([[0.0, 0.0, -2.0]])
    t, back = hit_distances(build_scene((out,)), start, UP)
    assert np.isclose(t[0, 0], 1.5) and not back[0, 0]
    hit, front = cast(build_scene((inn,)), start, UP, -1)
    assert hit[0] == 0 and not front[0]
    hit, front = cast(build_scene((inn,)), np.array([[0.0, 0.0, -0.5]]), UP, 0)
    assert hit[0] == 0 and front[0]
    t, _ = hit_distances(build_scene((inn,)), np.array([[0.0, 0.0, -0.5]]), UP)
    assert np.isclose(t[0, 0], 1.0)
    hit, _ = cast(build_scene((out,)), np.array([[0.0, 0.0, 0.5]]), UP, 0)
    assert hit[0] == -1
    hit, _ = cast(build_scene((out,)), np.array([[-3.0, 0.1, 0.0]]), axis[None, :], -1)
    assert hit[0] == -1


def test_hole_lets_ray_meet_the_part() -> None:
    """Inside a hole the plate is skipped and the part set into it is struck."""
    plate = make_rect(np.array([-0.5, -0.5, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    part = make_disc(np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), 0.2)
    pts = np.array([[0.0, 0, 0], [0.4, 0, 0]])
    dirs = np.repeat(UP, 2, axis=0)
    hit, front = cast(build_scene((Surface("p", plate, holes=(part,)),)), pts, dirs, -1)
    assert hit.tolist() == [-1, 0]
    surfs = (Surface("p", plate, holes=(part,)), Surface("lens", part))
    hit, front = cast(build_scene(surfs), pts, dirs, -1)
    assert hit.tolist() == [1, 0] and front.all()
