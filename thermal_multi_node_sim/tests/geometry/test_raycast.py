"""Tests of tcs.geometry.raycast: hit distances, sides, holes, ties."""

import numpy as np
import pytest
from tcs import accel
from tcs.geometry.packed import pack_scene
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


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_compiled_kernel_on_these_cases() -> None:
    """The compiled first-hit and any-hit kernels give cast's results on the cases above."""
    from tcs.geometry import kernels

    axis = np.array([1.0, 0, 0])
    plate = make_rect(np.array([-0.5, -0.5, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    part = make_disc(np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), 0.2)
    cases = [
        ((_plate(1.0, True, "a"), _plate(1.0, False, "b")), -1),
        ((_plate(1.0, False, "b"), _plate(1.0, True, "a")), -1),
        ((Surface("d", make_disc(np.array([0, 0, 1.0]), np.array([0, 0, -1.0]), 0.3)),), -1),
        ((Surface("o", make_cylinder(np.zeros(3), axis, 0.5, 2.0, CylinderSide.OUT)),), -1),
        ((Surface("i", make_cylinder(np.zeros(3), axis, 0.5, 2.0, CylinderSide.IN)),), 0),
        ((Surface("p", plate, holes=(part,)), Surface("lens", part)), -1),
    ]
    pts = np.array([[0.0, 0, 0], [0.29, 0, 0], [0.31, 0, 0], [0.4, 0, 0], [0.0, 0.0, -0.5]])
    pts = np.concatenate([pts, pts + 2.0 * UP])
    dirs = np.concatenate([np.repeat(UP, 5, axis=0), np.repeat(DOWN, 5, axis=0)])
    for surfs, emitter in cases:
        scene = build_scene(surfs)
        every = np.arange(len(surfs), dtype=np.int64)
        hit, front = cast(scene, pts, dirs, emitter)
        k_hit, k_front, _ = kernels.cast_rays(pack_scene(scene), pts, dirs, every, emitter, None)
        assert np.array_equal(hit, k_hit) and np.array_equal(front, k_front)
        esc = kernels.cast_any(pack_scene(scene), pts, dirs, every, emitter, kernels.NO_CORNERS)
        assert np.array_equal(np.diag(esc), hit < 0)
