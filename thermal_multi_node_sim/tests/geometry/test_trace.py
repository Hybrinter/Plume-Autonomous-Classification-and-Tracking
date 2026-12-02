"""Tests of tcs.geometry.trace against closed-form view factors.

Tolerances are 5 Monte Carlo standard errors, ``5 sqrt(F (1 - F) / n)`` for n rays.

Closed forms used here:
- Coaxial parallel discs (Incropera, DeWitt, Bergman, Lavine, Fundamentals of Heat and
  Mass Transfer, Table 13.2): ``R_i = r_i / L``, ``R_j = r_j / L``,
  ``S = 1 + (1 + R_j^2) / R_i^2``, ``F_ij = (S - sqrt(S^2 - 4 (r_j / r_i)^2)) / 2``.
- Bore of a cylinder to one end disc: from the disc-to-disc factor ``F_dd`` of the two end
  discs by summation (``F_d,bore = 1 - F_dd``) and reciprocity:
  ``F_bore,d = r (1 - F_dd) / (2 L)``; the bore to itself ``1 - 2 F_bore,d``.
- Disc to a coaxial annulus ``r_in..r_out``: superposition of two coaxial disc factors,
  ``F(r_out) - F(r_in)`` (same table).
- Rectangles: ``parallel_rect_view_factor`` and ``perpendicular_rect_view_factor`` of the
  kept ``tcs.radiation`` (Incropera Table 13.2).
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from tcs import accel
from tcs.geometry import trace as trace_mod
from tcs.geometry.raycast import build_scene, cast
from tcs.geometry.sampling import cosine_directions, sample_starts, sample_uniform
from tcs.geometry.shapes import (
    CylinderSide,
    Surface,
    make_cylinder,
    make_disc,
    make_rect,
    surface_area,
)
from tcs.geometry.trace import (
    TraceResult,
    TraceSettings,
    assemble_trace,
    close_view_factors,
    prepare_trace,
    surface_seed_word,
    trace_candidates,
    trace_row,
    trace_row_compiled,
    trace_row_numpy,
)
from tcs.radiation import parallel_rect_view_factor, perpendicular_rect_view_factor
from tests.geometry import ray_scenes
from tests.geometry.serial import trace_of

N = 50_000
SET = TraceSettings(rays_per_surface=N, seed=11)
Z = np.array([0.0, 0.0, 1.0])


def _tol(f: float, n: int = N) -> float:
    """Five Monte Carlo standard errors."""
    return 5.0 * math.sqrt(max(f * (1.0 - f), 1e-12) / n)


def _disc_f(ri: float, rj: float, gap: float) -> float:
    """Coaxial parallel discs, Incropera Table 13.2."""
    a, b = ri / gap, rj / gap
    s = 1.0 + (1.0 + b * b) / (a * a)
    return 0.5 * (s - math.sqrt(s * s - 4.0 * (rj / ri) ** 2))


def _rect(c: list[float], u: list[float], v: list[float]) -> object:
    """Rectangle from lists."""
    return make_rect(np.array(c), np.array(u), np.array(v))


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    a = axis / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    out: np.ndarray = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k
    return out


def _parallel_pair() -> tuple[Surface, Surface]:
    """1 x 2 rectangles 0.5 apart, facing each other."""
    a = Surface("a", make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 2.0, 0])))
    b = Surface("b", make_rect(np.array([0, 0, 0.5]), np.array([0, 2.0, 0]), np.array([1.0, 0, 0])))
    return a, b


def test_parallel_rectangles(kernel: str) -> None:
    """Directly opposed rectangles match the closed form, raw and final."""
    f = parallel_rect_view_factor(1.0, 2.0, 0.5)
    r = trace_of(_parallel_pair(), SET)
    assert abs(r.raw[0, 1] - f) < _tol(f)
    assert abs(r.raw[1, 0] - f) < _tol(f)
    assert abs(r.final[0, 1] - f) < _tol(f)
    assert r.row_sum_error < 1e-12 and r.reciprocity_error < 1e-12


def test_perpendicular_rectangles(kernel: str) -> None:
    """Rectangles with a common edge match the closed form in both directions."""
    i = Surface("i", make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0.5, 0])))
    j = Surface("j", make_rect(np.zeros(3), np.array([0, 0, 2.0]), np.array([1.0, 0, 0])))
    r = trace_of((i, j), SET)
    f_ij = perpendicular_rect_view_factor(1.0, 0.5, 2.0)
    f_ji = perpendicular_rect_view_factor(1.0, 2.0, 0.5)
    assert abs(r.raw[0, 1] - f_ij) < _tol(f_ij)
    assert abs(r.raw[1, 0] - f_ji) < _tol(f_ji)


def test_tilted_pair_same_factor(kernel: str) -> None:
    """The parallel pair turned and moved gives the same factor."""
    rot, shift = _rot(np.array([1.0, -2.0, 0.5]), 1.1), np.array([3.0, -1.0, 2.0])
    moved = []
    for s in _parallel_pair():
        sh = s.shape
        rect = make_rect(rot @ sh.corner + shift, rot @ sh.edge_u, rot @ sh.edge_v)
        moved.append(Surface(s.id, rect))
    f = parallel_rect_view_factor(1.0, 2.0, 0.5)
    r0 = trace_of(_parallel_pair(), SET)
    r1 = trace_of(tuple(moved), SET)
    assert abs(r1.raw[0, 1] - f) < _tol(f)
    assert abs(r1.raw[0, 1] - r0.raw[0, 1]) < math.sqrt(2.0) * _tol(f)


def test_coaxial_discs(kernel: str) -> None:
    """Coaxial parallel discs of radii 0.5 and 0.3 at 0.4 m."""
    a = Surface("a", make_disc(np.zeros(3), Z, 0.5))
    b = Surface("b", make_disc(np.array([0, 0, 0.4]), -Z, 0.3))
    r = trace_of((a, b), SET)
    f_ab, f_ba = _disc_f(0.5, 0.3, 0.4), _disc_f(0.3, 0.5, 0.4)
    assert abs(r.raw[0, 1] - f_ab) < _tol(f_ab)
    assert abs(r.raw[1, 0] - f_ba) < _tol(f_ba)


def test_bore_to_end_discs_and_itself(kernel: str) -> None:
    """A closed tube: bore to each end disc and to itself; nothing escapes."""
    rad, length = 0.2, 0.5
    bore = Surface("bore", make_cylinder(np.zeros(3), Z, rad, length, CylinderSide.IN))
    lo = Surface("lo", make_disc(np.array([0, 0, -length / 2]), Z, rad))
    hi = Surface("hi", make_disc(np.array([0, 0, length / 2]), -Z, rad))
    r = trace_of((bore, lo, hi), SET)
    f_dd = _disc_f(rad, rad, length)
    f_bd = rad * (1.0 - f_dd) / (2.0 * length)
    f_bb = 1.0 - 2.0 * f_bd
    assert abs(r.raw[0, 1] - f_bd) < _tol(f_bd)
    assert abs(r.raw[0, 2] - f_bd) < _tol(f_bd)
    assert abs(r.raw[0, 0] - f_bb) < _tol(f_bb)
    assert abs(r.raw[1, 2] - f_dd) < _tol(f_dd)
    assert np.max(r.raw[:, -1]) == 0.0 and np.max(r.back_hit) == 0.0
    assert r.row_sum_error < 1e-9 and r.reciprocity_error < 1e-9
    alone = trace_of((bore,), SET)
    assert abs(alone.raw[0, 0] - f_bb) < _tol(f_bb)
    assert abs(alone.raw[0, 1] - 2.0 * f_bd) < _tol(2.0 * f_bd)


def test_disc_to_coaxial_annulus(kernel: str) -> None:
    """A disc to a ring built as a disc with a hole: difference of two disc factors."""
    src = Surface("src", make_disc(np.zeros(3), Z, 0.3))
    hole = make_disc(np.array([0, 0, 0.5]), -Z, 0.25)
    ring = Surface("ring", make_disc(np.array([0, 0, 0.5]), -Z, 0.6), holes=(hole,))
    r = trace_of((src, ring), SET)
    f = _disc_f(0.3, 0.6, 0.5) - _disc_f(0.3, 0.25, 0.5)
    assert abs(r.raw[0, 1] - f) < _tol(f)
    assert math.isclose(r.areas_m2[1], math.pi * (0.36 - 0.0625))


def test_plate_with_parts_in_holes_equals_whole_plate(kernel: str) -> None:
    """A plate with two holes plus the parts filling them sees like the whole plate."""
    rect_hole = _rect([0.3, 0.2, 0.0], [0.4, 0, 0], [0, 0.3, 0])
    disc_hole = make_disc(np.array([0.5, 0.75, 0.0]), Z, 0.15)
    plate = Surface("plate", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]), holes=(rect_hole, disc_hole))
    parts = (Surface("part_r", rect_hole), Surface("part_d", disc_hole))
    opp = Surface("opp", _rect([0, 0, 0.5], [0, 1, 0], [1, 0, 0]))
    r = trace_of((plate, *parts, opp), SET)
    f = parallel_rect_view_factor(1.0, 1.0, 0.5)
    assert math.isclose(float(np.sum(r.areas_m2[:3])), 1.0)
    assert abs(float(np.sum(r.raw[3, :3])) - f) < _tol(f)
    seen = float(np.sum(r.areas_m2[:3] * r.raw[:3, 3]))
    assert abs(seen - f) < _tol(f)
    assert np.max(r.back_hit) == 0.0


def _box(inward: bool) -> tuple[Surface, ...]:
    """Unit cube faces, normals in or out."""
    out = []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        for sign in (-1, 1):
            e = np.eye(3)
            corner = 0.5 * sign * e[k] - 0.5 * e[i] - 0.5 * e[j]
            u, v = (e[i], e[j]) if (sign > 0) != inward else (e[j], e[i])
            out.append(Surface(f"f{k}{sign}", make_rect(corner, u, v)))
    return tuple(out)


def test_closed_box_rows_sum_to_one(kernel: str) -> None:
    """Inside a closed box nothing escapes and every row sums to 1."""
    r = trace_of(_box(inward=True), TraceSettings(20_000, 3))
    assert np.max(r.raw[:, -1]) == 0.0 and np.max(r.back_hit) == 0.0
    assert np.allclose(np.sum(r.final, axis=1), 1.0, atol=1e-9)
    assert r.reciprocity_error < 1e-9
    f = parallel_rect_view_factor(1.0, 1.0, 1.0)
    assert abs(r.final[0, 1] - f) < _tol(f, 20_000)


def test_convex_body_sees_only_escaped(kernel: str) -> None:
    """An outward box alone sends everything to the escaped column."""
    r = trace_of(_box(inward=False), TraceSettings(5_000, 3))
    expect = np.zeros_like(r.final)
    expect[:, -1] = 1.0
    assert np.array_equal(r.final, expect) and np.array_equal(r.raw, expect)


def test_deterministic_and_chunk_independent(kernel: str) -> None:
    """Same seed gives the same bytes; the chunk size does not matter."""
    a = trace_of(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=8192))
    b = trace_of(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=8192))
    c = trace_of(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=999))
    d = trace_of(_box(inward=True), TraceSettings(7_000, 6))
    assert a.raw.tobytes() == b.raw.tobytes() and a.final.tobytes() == b.final.tobytes()
    assert np.array_equal(a.raw, c.raw) and np.array_equal(a.final, c.final)
    assert not np.array_equal(a.raw, d.raw)


def test_back_hits_name_the_struck_surface(kernel: str) -> None:
    """A plate with its lower face missing collects back hits from the plate below."""
    low = Surface("low", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]))
    top = Surface("top_upper_face", _rect([0, 0, 1.0], [1, 0, 0], [0, 1, 0]))
    other = Surface("away", _rect([3, 0, 0], [0, 1, 0], [1, 0, 0]))
    r = trace_of((low, top, other), SET)
    f = parallel_rect_view_factor(1.0, 1.0, 1.0)
    assert abs(r.back_hit_pairs[0, 1] - f) < _tol(f)
    assert r.worst_back_hit[0] == 1 and r.worst_back_hit[2] == -1
    assert r.raw[0, 1] == 0.0 and r.back_hit[1] == 0.0
    assert abs(float(np.sum(r.raw[0])) - (1.0 - r.back_hit[0])) < 1e-12
    assert r.row_sum_error < 1e-12


def test_receive_only_rows_by_reciprocity(kernel: str) -> None:
    """A large receive-only disc sees a small emitting one as A_small F / A_large."""
    small = Surface("small", make_disc(np.zeros(3), Z, 0.1))
    large = Surface("large", make_disc(np.array([0, 0, 0.3]), -Z, 1.0), receive_only=True)
    r = trace_of((small, large), SET)
    f = _disc_f(0.1, 1.0, 0.3)
    assert abs(r.final[0, 1] - f) < _tol(f)
    a_s, a_l = r.areas_m2
    assert math.isclose(r.final[1, 0], a_s * r.final[0, 1] / a_l, rel_tol=1e-12)
    assert r.final[1, 1] == 0.0
    assert math.isclose(r.final[1, 2], 1.0 - r.final[1, 0], rel_tol=1e-12)
    assert r.row_sum_error < 1e-12 and r.reciprocity_error < 1e-15


def test_closure_clips_negative_near_escape() -> None:
    """A near row that would need a negative escaped share is clipped and renormalised."""
    raw = np.array([[0.0, 0.5, 0.5], [0.0, 0.0, 0.0]])
    c = close_view_factors(raw, np.array([1.0, 0.1]), np.array([False, True]))
    assert math.isclose(c.near_escape_raw[1], 1.0 - 5.0)
    assert np.allclose(c.final[1], [1.0, 0.0, 0.0])
    assert math.isclose(c.raw[1, 0], 5.0)


def test_zero_thickness_plate_between_two_plates(kernel: str) -> None:
    """Two opposite faces in one plane each see only their own side; no back hits."""
    lo = Surface("lo", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]))
    mid_down = Surface("mid_down", _rect([0, 0, 0.5], [0, 1, 0], [1, 0, 0]))
    mid_up = Surface("mid_up", _rect([0, 0, 0.5], [1, 0, 0], [0, 1, 0]))
    hi = Surface("hi", _rect([0, 0, 1.0], [0, 1, 0], [1, 0, 0]))
    r = trace_of((lo, mid_down, mid_up, hi), SET)
    f = parallel_rect_view_factor(1.0, 1.0, 0.5)
    assert np.max(r.back_hit) == 0.0
    assert abs(r.raw[1, 0] - f) < _tol(f) and abs(r.raw[2, 3] - f) < _tol(f)
    assert r.raw[1, 3] == 0.0 and r.raw[2, 0] == 0.0 and r.raw[0, 3] == 0.0
    assert r.raw[1, 2] == 0.0 and r.raw[2, 1] == 0.0


def test_weighted_closure_moves_small_plate_less(kernel: str) -> None:
    """Area ratio 13: the weighted closure moves the small factor less than a plain average.

    With x = A_s F_s and y = A_l F_l the weighted move is |y - x| / (A_s + A_l) and the
    plain one |y - x| / (2 A_s): their ratio 2 A_s / (A_s + A_l) = 0.145 is fixed by the
    areas. The weighted move is also bounded by 5 standard errors of |y - x| / (A_s + A_l).
    """
    small = Surface("small", _rect([0.36, 0.36, 0.0], [0.28, 0, 0], [0, 0.28, 0]))
    large = Surface("large", _rect([0, 0, 0.3], [0, 1, 0], [1, 0, 0]))
    n = 20_000
    r = trace_of((small, large), TraceSettings(n, 21))
    raw, areas = r.raw, r.areas_m2
    g_plain = 0.5 * (areas[0] * raw[0, 1] + areas[1] * raw[1, 0])
    move_plain = abs(g_plain / areas[0] - raw[0, 1])
    move_weighted = abs(r.final[0, 1] - raw[0, 1])
    c = close_view_factors(raw, areas, r.receive_only)
    assert np.array_equal(c.final, r.final)
    assert math.isclose(areas[1] / areas[0], 12.755, rel_tol=1e-3)
    var_x = areas[0] ** 2 * raw[0, 1] * (1.0 - raw[0, 1]) / n
    var_y = areas[1] ** 2 * raw[1, 0] * (1.0 - raw[1, 0]) / n
    assert math.isclose(move_weighted / move_plain, 2.0 * areas[0] / areas.sum(), rel_tol=1e-9)
    assert move_weighted < move_plain / 3.0
    assert move_weighted < 5.0 * math.sqrt(var_x + var_y) / areas.sum()
    assert math.isclose(areas[0] * r.final[0, 1], areas[1] * r.final[1, 0], rel_tol=1e-12)


def _old_trace(surfaces: tuple[Surface, ...], settings: TraceSettings) -> TraceResult:
    """The trace before the row split, copied verbatim (the reference of the numpy rows)."""
    ids = tuple(s.id for s in surfaces)
    if len(set(ids)) != len(ids):
        raise ValueError("surface ids must be unique")
    if settings.rays_per_surface < 1 or settings.chunk_rays < 1 or settings.seed < 0:
        raise ValueError("trace settings: rays and chunk must be >= 1 and seed >= 0")
    areas = np.array([surface_area(s) for s in surfaces], dtype=np.float64)  # (S,)
    bad = [s.id for s, a in zip(surfaces, areas, strict=True) if not a > 0.0]
    if bad:
        raise ValueError(f"surfaces with no area left after holes: {', '.join(bad)}")
    receive_only = np.array([s.receive_only for s in surfaces], dtype=np.bool_)  # (S,)
    if bool(np.all(receive_only)):
        raise ValueError("geometry has no emitting surface")
    scene = build_scene(surfaces)
    n_s = len(surfaces)
    n = settings.rays_per_surface
    counts = np.zeros((n_s, n_s + 1), dtype=np.float64)  # np.ndarray[float64, (S, S + 1)]
    backs = np.zeros((n_s, n_s), dtype=np.float64)  # np.ndarray[float64, (S, S)]
    for i, surf in enumerate(surfaces):
        if surf.receive_only:
            continue
        rng = np.random.default_rng([settings.seed, surface_seed_word(surf.id)])
        points, normals = sample_starts(surf, n, rng)
        dirs = cosine_directions(normals, rng.random((n, 2)))  # np.ndarray[float64, (n, 3)]
        for start in range(0, n, settings.chunk_rays):
            stop = min(n, start + settings.chunk_rays)
            hit, front = cast(scene, points[start:stop], dirs[start:stop], i)
            target = np.where(front, hit, n_s)[(hit < 0) | front]  # escaped or front
            counts[i] += np.bincount(target, minlength=n_s + 1)
            backs[i] += np.bincount(hit[(hit >= 0) & ~front], minlength=n_s)
    raw = counts / float(n)  # np.ndarray[float64, (S, S + 1)]
    back_pairs = backs / float(n)  # np.ndarray[float64, (S, S)]
    back_total = np.sum(back_pairs, axis=1)  # np.ndarray[float64, (S,)]
    worst = np.where(back_total > 0.0, np.argmax(back_pairs, axis=1), -1).astype(np.int64)
    closure = close_view_factors(raw, areas, receive_only)
    return TraceResult(
        ids=ids,
        areas_m2=areas,
        receive_only=receive_only,
        raw=closure.raw,
        final=closure.final,
        back_hit_pairs=back_pairs,
        back_hit=back_total,
        worst_back_hit=worst,
        near_escape_raw=closure.near_escape_raw,
        largest_move_from_raw=closure.largest_move_from_raw,
        row_sum_error=closure.row_sum_error,
        reciprocity_error=closure.reciprocity_error,
        rays_per_surface=n,
        seed=settings.seed,
    )


def _same_result(a: TraceResult, b: TraceResult) -> bool:
    """Every field of two trace results is equal (NaN equal to NaN)."""
    arrays = ("areas_m2", "receive_only", "raw", "final", "back_hit_pairs", "back_hit")
    return (
        a.ids == b.ids
        and all(np.array_equal(getattr(a, f), getattr(b, f)) for f in arrays)
        and np.array_equal(a.worst_back_hit, b.worst_back_hit)
        and np.array_equal(a.near_escape_raw, b.near_escape_raw, equal_nan=True)
        and a.largest_move_from_raw == b.largest_move_from_raw
        and a.row_sum_error == b.row_sum_error
        and a.reciprocity_error == b.reciprocity_error
        and (a.rays_per_surface, a.seed) == (b.rays_per_surface, b.seed)
    )


def _with_near(surfs: tuple[Surface, ...]) -> tuple[Surface, ...]:
    """The scene with its last surface made receive-only."""
    last = surfs[-1]
    return (*surfs[:-1], Surface(last.id, last.shape, last.holes, receive_only=True))


def test_numpy_rows_equal_the_old_loop() -> None:
    """The numpy rows in index order give the arrays of the trace before the row split."""
    settings = TraceSettings(rays_per_surface=3000, seed=8, chunk_rays=1000)
    for name, surfs in ray_scenes.all_scenes()[:5]:
        for scene in (surfs, _with_near(surfs)):
            plan = prepare_trace(scene, settings)
            rows = [trace_row_numpy(plan, i) for i in range(len(scene))]
            assert _same_result(assemble_trace(plan, rows), _old_trace(scene, settings)), name


def test_trace_with_numpy_kernel_equals_the_old_loop(kernel: str) -> None:
    """trace_of() under the numpy kernel set is the old trace; under the compiled set its
    counts equal it on these scenes."""
    settings = TraceSettings(rays_per_surface=4000, seed=2)
    for name, surfs in ray_scenes.all_scenes()[:5]:
        new, old = trace_of(surfs, settings), _old_trace(surfs, settings)
        if kernel == "numpy":
            assert _same_result(new, old), name
        assert np.array_equal(new.raw, old.raw) and np.array_equal(
            new.back_hit_pairs, old.back_hit_pairs
        )


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_compiled_rows_equal_numpy_rows() -> None:
    """On small geometries the compiled rows give the numpy rows' integer counts."""
    settings = TraceSettings(rays_per_surface=20_000, seed=6)
    for name, surfs in ray_scenes.all_scenes():
        plan = prepare_trace(_with_near(surfs), settings)
        for i in range(len(surfs)):
            a, b = trace_row_numpy(plan, i), trace_row_compiled(plan, i)
            assert a.counts.dtype == np.int64 and b.counts.dtype == np.int64
            assert np.array_equal(a.counts, b.counts) and np.array_equal(a.backs, b.backs), (
                name,
                i,
            )
        assert trace_candidates(plan, len(surfs) - 1) == 0


@pytest.mark.skipif(not accel.numba_available(), reason="Numba is not available")
def test_compiled_rows_in_many_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows drawn and cast in many small blocks equal the numpy rows."""
    monkeypatch.setattr(trace_mod, "_BLOCK", 997)
    settings = TraceSettings(rays_per_surface=12_001, seed=9)
    for name, surfs in ray_scenes.all_scenes()[:5]:
        plan = prepare_trace(surfs, settings)
        for i in range(len(surfs)):
            a, b = trace_row_numpy(plan, i), trace_row_compiled(plan, i)
            assert np.array_equal(a.counts, b.counts) and np.array_equal(a.backs, b.backs), (
                name,
                i,
            )


@pytest.mark.parametrize("block", [5, 64, 997, 65536])
def test_kept_start_uniforms_follow_sample_starts(
    monkeypatch: pytest.MonkeyPatch, block: int
) -> None:
    """The kept numbers give sample_starts' starts and leave the generator in its state."""
    monkeypatch.setattr(trace_mod, "_BLOCK", block)
    for _name, surfs in ray_scenes.all_scenes()[:5]:
        for s in surfs:
            for n in (1, 63, 2000):
                rng_a, rng_b = np.random.default_rng([4, n]), np.random.default_rng([4, n])
                points, normals = sample_starts(s, n, rng_a)
                kept = trace_mod.kept_start_uniforms(s, n, rng_b)
                again, again_n = sample_uniform(s.shape, kept)
                assert np.array_equal(points, again) and np.array_equal(normals, again_n)
                assert np.array_equal(rng_a.random(5), rng_b.random(5))


def test_blocks_have_no_single_row() -> None:
    """Blocks cover the range in order and none has one row (unless the range has one)."""
    for total in (0, 1, 2, 65536, 65537, 65538, 3 * 65536 + 1):
        blocks = trace_mod._blocks(total)
        assert [lo for lo, _ in blocks[1:]] == [hi for _, hi in blocks[:-1]]
        assert (blocks[-1][1] if blocks else 0) == total
        assert all(hi - lo >= 2 for lo, hi in blocks) or total < 2


def test_rows_from_two_threads_equal_rows_in_order(kernel: str) -> None:
    """Rows computed by two threads in any order equal the rows computed in order."""
    surfs = ray_scenes.cylinders()
    plan = prepare_trace(surfs, TraceSettings(rays_per_surface=20_000, seed=3))
    order = sorted(range(len(surfs)), key=lambda i: -trace_candidates(plan, i))
    in_order = [trace_row(plan, i) for i in range(len(surfs))]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = dict(zip(order, pool.map(lambda i: trace_row(plan, i), order), strict=True))
    for i, row in enumerate(in_order):
        assert np.array_equal(rows[i].counts, row.counts)
        assert np.array_equal(rows[i].backs, row.backs)
    one = assemble_trace(plan, in_order)
    two = assemble_trace(plan, [rows[i] for i in range(len(surfs))])
    assert _same_result(one, two)


def test_prepare_raises_the_errors_of_trace() -> None:
    """prepare_trace raises the ValueErrors of trace."""
    a, b = _parallel_pair()
    with pytest.raises(ValueError, match="unique"):
        prepare_trace((a, Surface("a", b.shape)), SET)
    with pytest.raises(ValueError, match="emitting"):
        prepare_trace((Surface("a", a.shape, receive_only=True),), SET)
    with pytest.raises(ValueError, match="settings"):
        prepare_trace((a, b), TraceSettings(0, 1))
