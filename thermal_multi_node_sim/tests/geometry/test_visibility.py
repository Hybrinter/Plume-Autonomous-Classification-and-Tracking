"""Tests of tcs.geometry.visibility: map values, escaped fraction, lookup.

The map is deterministic, so its tolerances come from the discretisation, not from
Monte Carlo: 36 sample points per surface and a Fibonacci set of D directions. Measured
errors are quoted next to each bound.
"""

import dataclasses
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from tcs import accel
from tcs.geometry.raycast import build_scene, cast
from tcs.geometry.sampling import POINTS_PER_SURFACE, refine_factor, visibility_points
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect
from tcs.geometry.visibility import (
    DirectionLookup,
    VisibilityMap,
    VisibilityRow,
    assemble_visibility,
    compute_visibility,
    fibonacci_directions,
    map_escaped_fraction,
    point_blocks,
    prepare_visibility,
    surface_facets,
    visibility_candidates,
    visibility_row,
    visibility_row_compiled,
    visibility_row_numpy,
)
from tcs.radiation import parallel_rect_view_factor
from tests.geometry import ray_scenes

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


def test_isolated_plate_sees_its_whole_hemisphere(kernel: str) -> None:
    """Visibility 1 above the horizon, 0 below; escaped fraction 1."""
    vm = compute_visibility((_plate(0.0, True, "a"),), D)
    up = vm.directions @ Z > 0.0
    assert np.all(vm.vis[0, up] == 1.0) and np.all(vm.vis[0, ~up] == 0.0)
    assert abs(map_escaped_fraction(vm)[0] - 1.0) < 1e-12
    quadrature = 4.0 / D * float(np.sum(np.maximum(vm.directions @ Z, 0.0)))
    assert abs(quadrature - 1.0) < 1e-4  # exact for +z: Fibonacci z is a midpoint rule


def test_blocker_hides_its_directions(kernel: str) -> None:
    """Behind a parallel plate the map escape is 1 minus the closed-form view factor."""
    vm = compute_visibility((_plate(0.0, True, "a"), _plate(1.0, False, "b", True)), D)
    look = DirectionLookup(vm.directions)
    zenith = int(look.nearest(Z[None, :])[0])
    assert vm.vis[0, zenith] == 0.0
    expect = 1.0 - parallel_rect_view_factor(1.0, 1.0, 1.0)
    got = map_escaped_fraction(vm)
    assert abs(got[0] - expect) < 0.005  # measured -0.0013 (36 points, 2000 directions)
    assert abs(got[1] - expect) < 0.005  # measured -0.0021


def test_cylinder_facets(kernel: str) -> None:
    """Cylinder facets have radial normals and equal shares; a lone barrel sees all."""
    cyl = make_cylinder(np.zeros(3), np.array([1.0, 0, 0]), 0.1, 0.4, CylinderSide.OUT)
    vm = compute_visibility((Surface("c", cyl),), D)
    normals, shares, vis = surface_facets(vm, 0)
    assert normals.shape == (12, 3) and np.allclose(shares, 1.0 / 12.0)
    assert np.allclose(normals[:, 0], 0.0) and np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert abs(map_escaped_fraction(vm)[0] - 1.0) < 1e-12
    assert np.all(vm.points_used == 3)


def test_bore_escape_against_closed_form(kernel: str) -> None:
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


def test_disc_map_has_one_facet(kernel: str) -> None:
    """A disc has one facet with 36 points."""
    vm = compute_visibility((Surface("d", make_disc(np.zeros(3), -Z, 0.1)),), 200)
    assert vm.facet_normals.shape == (1, 3) and vm.points_used[0] == 36
    assert np.allclose(vm.facet_normals[0], -Z)


def _clip(poly: list[np.ndarray], w: np.ndarray, c: float) -> list[np.ndarray]:
    """Part of a convex polygon (2D) with w . p <= c (Sutherland-Hodgman)."""
    out: list[np.ndarray] = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        fp, fq = float(w @ p) - c, float(w @ q) - c
        if fp <= 0.0:
            out.append(p)
        if fp * fq < 0.0:
            out.append(p + fp / (fp - fq) * (q - p))
    return out


def _area(poly: list[np.ndarray]) -> float:
    """Shoelace area of a 2D polygon."""
    x, y = np.array([p[0] for p in poly]), np.array([p[1] for p in poly])
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_shadow_edge_converges_with_points(kernel: str) -> None:
    """A half-plane blocker's oblique shadow edge: 144 points beat 36; 576 within 0.002.

    The blocker is a 20 m square 1 m above the unit plate, its edge at 0.3 rad to x,
    placed so that along map direction 5 of 50 the shadow edge passes through
    (0.47, 0.53). The exact visible share is the clipped area of the unit square.
    Measured errors: 0.0115 (36), -0.0024 (144), -0.0007 (576).
    """
    a, j = 0.3, 5
    d = fibonacci_directions(50)[j]
    shift = d[:2] / d[2]
    u = np.array([math.cos(a), math.sin(a), 0.0])
    w = np.array([math.sin(a), -math.cos(a), 0.0])
    b = np.array([0.47 + shift[0], 0.53 + shift[1], 1.0])
    plate = Surface("e", make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])))
    blocker = Surface("b", make_rect(b - 10 * u, 20 * u, 20 * w), receive_only=True)
    square = [np.array(p, dtype=float) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
    exact = _area(_clip(square, w[:2], float(w[:2] @ (b[:2] - shift))))
    err = {
        n: abs(float(compute_visibility((plate, blocker), 50, n).vis[0, j]) - exact)
        for n in (36, 144, 576)
    }
    assert 0.3 < exact < 0.7
    assert err[144] < err[36]
    assert err[576] < 0.002


def test_map_does_not_depend_on_chunking(kernel: str) -> None:
    """144 points: one ray per cast and 8192 rays per cast give the same map."""
    faces = (_plate(0.0, True, "a"), _plate(0.7, False, "b"))
    vm1 = compute_visibility(faces, 100, 144, chunk_rays=1)
    vm2 = compute_visibility(faces, 100, 144, chunk_rays=8192)
    assert np.array_equal(vm1.vis, vm2.vis)
    assert vm1.points_used.tolist() == [144, 144]


def test_point_blocks_bound_rays() -> None:
    """Blocks cover all points in order with at most chunk rays (or one point) each."""
    rays = np.array([3, 2, 5, 9, 1, 1, 4], dtype=np.int64)
    blocks = point_blocks(rays, 6)
    assert blocks == [(0, 2), (2, 3), (3, 4), (4, 7)]
    assert point_blocks(np.zeros(0, dtype=np.int64), 6) == []


def _old_compute_visibility(
    surfaces: tuple[Surface, ...],
    n_directions: int,
    points_per_surface: int = POINTS_PER_SURFACE,
    chunk_rays: int = 8192,
) -> VisibilityMap:
    """The map before the row split, copied verbatim (the reference of the numpy rows)."""
    if chunk_rays < 1:
        raise ValueError("chunk_rays must be >= 1")
    refine = refine_factor(points_per_surface)
    scene = build_scene(surfaces)
    dirs = fibonacci_directions(n_directions)  # np.ndarray[float64, (D, 3)]
    n_d = dirs.shape[0]
    starts = [0]
    normals: list[np.ndarray] = []
    shares: list[np.ndarray] = []
    vis_blocks: list[np.ndarray] = []
    used_blocks: list[np.ndarray] = []
    for i, surf in enumerate(surfaces):
        mp = visibility_points(surf, refine)
        n_f = mp.facet_normals.shape[0]
        facet_up = (mp.facet_normals @ dirs.T) > 0.0  # np.ndarray[bool, (F, D)]
        per_point = np.count_nonzero(facet_up, axis=1)[mp.point_facet]  # (P,) int64
        tally = np.zeros(n_f * n_d, dtype=np.int64)  # np.ndarray[int64, (F * D,)]
        for lo, hi in point_blocks(per_point.astype(np.int64), chunk_rays):
            p_idx, d_idx = np.nonzero(facet_up[mp.point_facet[lo:hi]])  # (R,) each
            p_idx += lo
            for a in range(0, p_idx.size, chunk_rays):
                b = min(p_idx.size, a + chunk_rays)
                hit, _ = cast(scene, mp.points[p_idx[a:b]], dirs[d_idx[a:b]], i)
                esc = hit < 0  # np.ndarray[bool, (b - a,)]
                flat = mp.point_facet[p_idx[a:b][esc]] * n_d + d_idx[a:b][esc]  # (E,)
                tally += np.bincount(flat, minlength=n_f * n_d)
        used = np.bincount(mp.point_facet, minlength=n_f).astype(np.int64)  # (F,)
        vis = tally.reshape(n_f, n_d) / np.maximum(used, 1)[:, None]  # (F, D)
        normals.append(mp.facet_normals)
        shares.append(mp.facet_shares)
        vis_blocks.append(vis)
        used_blocks.append(used)
        starts.append(starts[-1] + n_f)
    return VisibilityMap(
        ids=tuple(s.id for s in surfaces),
        directions=dirs,
        facet_start=np.array(starts, dtype=np.int64),
        facet_normals=np.concatenate(normals),
        facet_shares=np.concatenate(shares),
        vis=np.concatenate(vis_blocks),
        points_used=np.concatenate(used_blocks),
    )


def _same_map(a: VisibilityMap, b: VisibilityMap) -> bool:
    """Every field of two maps is equal."""
    fields = ("directions", "facet_start", "facet_normals", "facet_shares", "vis", "points_used")
    return a.ids == b.ids and all(np.array_equal(getattr(a, f), getattr(b, f)) for f in fields)


def test_numpy_rows_equal_the_old_loop() -> None:
    """The numpy rows in index order give the map before the row split."""
    for name, surfs in ray_scenes.all_scenes()[:5]:
        for chunk in (8192, 37):
            plan = prepare_visibility(surfs, 120, 144, chunk)
            rows = [visibility_row_numpy(plan, i) for i in range(len(surfs))]
            old = _old_compute_visibility(surfs, 120, 144, chunk)
            assert _same_map(assemble_visibility(plan, rows), old), name


def test_compute_visibility_equals_the_old_loop(kernel: str) -> None:
    """compute_visibility under either kernel set gives the old map on these scenes."""
    for name, surfs in ray_scenes.all_scenes()[:5]:
        assert _same_map(compute_visibility(surfs, 150), _old_compute_visibility(surfs, 150)), name


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_compiled_rows_equal_numpy_rows() -> None:
    """On small geometries the compiled rows give the numpy rows' integer tallies."""
    for name, surfs in ray_scenes.all_scenes():
        plan = prepare_visibility(surfs, 300, 144)
        for i in range(len(surfs)):
            a, b = visibility_row_numpy(plan, i), visibility_row_compiled(plan, i)
            assert a.tally.dtype == np.int64 and b.tally.dtype == np.int64
            assert np.array_equal(a.tally, b.tally), (name, i)
            assert np.array_equal(a.points_used, b.points_used)
            assert np.array_equal(a.facet_normals, b.facet_normals)
            assert np.array_equal(a.facet_shares, b.facet_shares)


def _same_row(a: VisibilityRow, b: VisibilityRow) -> bool:
    """Every field of two rows is equal."""
    fields = ("facet_normals", "facet_shares", "tally", "points_used")
    return all(np.array_equal(getattr(a, f), getattr(b, f)) for f in fields)


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_pruned_rows_equal_unpruned_rows() -> None:
    """Compiled rows with and without pruning are equal on every pruning scene (with
    cylinders, a closed box, threshold cases, sizes 1e-3 m and 30 m)."""
    for name, surfs in ray_scenes.prune_scenes():
        plan = prepare_visibility(surfs, 300, 144)
        assert plan.prune
        off = dataclasses.replace(plan, prune=False)
        for i in range(len(surfs)):
            assert _same_row(visibility_row_compiled(plan, i), visibility_row_compiled(off, i))


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_pruned_rows_equal_numpy_rows() -> None:
    """Pruned compiled rows equal the numpy rows on the scenes added for the pruning;
    in the closed box no point sees out."""
    scenes = ray_scenes.prune_scenes()
    for name, surfs in scenes[len(ray_scenes.all_scenes()) :]:
        plan = prepare_visibility(surfs, 200, 36)
        for i in range(len(surfs)):
            row = visibility_row_compiled(plan, i)
            assert _same_row(row, visibility_row_numpy(plan, i)), (name, i)
            if name.startswith("closed_box"):
                assert not np.any(row.tally), (name, i)


def test_rows_from_two_threads_equal_rows_in_order(kernel: str) -> None:
    """Rows computed by two threads in any order equal the rows computed in order."""
    surfs = ray_scenes.cylinders()
    plan = prepare_visibility(surfs, 400, 144)
    order = sorted(range(len(surfs)), key=lambda i: -visibility_candidates(plan, i))
    in_order = [visibility_row(plan, i) for i in range(len(surfs))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = dict(zip(order, pool.map(lambda i: visibility_row(plan, i), order), strict=True))
    for i, row in enumerate(in_order):
        assert np.array_equal(rows[i].tally, row.tally)
    one = assemble_visibility(plan, in_order)
    assert _same_map(one, assemble_visibility(plan, [rows[i] for i in range(len(surfs))]))


def test_prepare_raises_the_errors_of_the_map() -> None:
    """prepare_visibility raises the ValueErrors of compute_visibility."""
    faces = (_plate(0.0, True, "a"),)
    with pytest.raises(ValueError, match="chunk_rays"):
        prepare_visibility(faces, 10, 36, 0)
    with pytest.raises(ValueError, match="36 k"):
        prepare_visibility(faces, 10, 40)
    with pytest.raises(ValueError, match="at least 1"):
        prepare_visibility(faces, 0)
