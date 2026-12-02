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

import numpy as np
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect
from tcs.geometry.trace import TraceSettings, close_view_factors, trace
from tcs.radiation import parallel_rect_view_factor, perpendicular_rect_view_factor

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


def test_parallel_rectangles() -> None:
    """Directly opposed rectangles match the closed form, raw and final."""
    f = parallel_rect_view_factor(1.0, 2.0, 0.5)
    r = trace(_parallel_pair(), SET)
    assert abs(r.raw[0, 1] - f) < _tol(f)
    assert abs(r.raw[1, 0] - f) < _tol(f)
    assert abs(r.final[0, 1] - f) < _tol(f)
    assert r.row_sum_error < 1e-12 and r.reciprocity_error < 1e-12


def test_perpendicular_rectangles() -> None:
    """Rectangles with a common edge match the closed form in both directions."""
    i = Surface("i", make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 0.5, 0])))
    j = Surface("j", make_rect(np.zeros(3), np.array([0, 0, 2.0]), np.array([1.0, 0, 0])))
    r = trace((i, j), SET)
    f_ij = perpendicular_rect_view_factor(1.0, 0.5, 2.0)
    f_ji = perpendicular_rect_view_factor(1.0, 2.0, 0.5)
    assert abs(r.raw[0, 1] - f_ij) < _tol(f_ij)
    assert abs(r.raw[1, 0] - f_ji) < _tol(f_ji)


def test_tilted_pair_same_factor() -> None:
    """The parallel pair turned and moved gives the same factor."""
    rot, shift = _rot(np.array([1.0, -2.0, 0.5]), 1.1), np.array([3.0, -1.0, 2.0])
    moved = []
    for s in _parallel_pair():
        sh = s.shape
        rect = make_rect(rot @ sh.corner + shift, rot @ sh.edge_u, rot @ sh.edge_v)
        moved.append(Surface(s.id, rect))
    f = parallel_rect_view_factor(1.0, 2.0, 0.5)
    r0 = trace(_parallel_pair(), SET)
    r1 = trace(tuple(moved), SET)
    assert abs(r1.raw[0, 1] - f) < _tol(f)
    assert abs(r1.raw[0, 1] - r0.raw[0, 1]) < math.sqrt(2.0) * _tol(f)


def test_coaxial_discs() -> None:
    """Coaxial parallel discs of radii 0.5 and 0.3 at 0.4 m."""
    a = Surface("a", make_disc(np.zeros(3), Z, 0.5))
    b = Surface("b", make_disc(np.array([0, 0, 0.4]), -Z, 0.3))
    r = trace((a, b), SET)
    f_ab, f_ba = _disc_f(0.5, 0.3, 0.4), _disc_f(0.3, 0.5, 0.4)
    assert abs(r.raw[0, 1] - f_ab) < _tol(f_ab)
    assert abs(r.raw[1, 0] - f_ba) < _tol(f_ba)


def test_bore_to_end_discs_and_itself() -> None:
    """A closed tube: bore to each end disc and to itself; nothing escapes."""
    rad, length = 0.2, 0.5
    bore = Surface("bore", make_cylinder(np.zeros(3), Z, rad, length, CylinderSide.IN))
    lo = Surface("lo", make_disc(np.array([0, 0, -length / 2]), Z, rad))
    hi = Surface("hi", make_disc(np.array([0, 0, length / 2]), -Z, rad))
    r = trace((bore, lo, hi), SET)
    f_dd = _disc_f(rad, rad, length)
    f_bd = rad * (1.0 - f_dd) / (2.0 * length)
    f_bb = 1.0 - 2.0 * f_bd
    assert abs(r.raw[0, 1] - f_bd) < _tol(f_bd)
    assert abs(r.raw[0, 2] - f_bd) < _tol(f_bd)
    assert abs(r.raw[0, 0] - f_bb) < _tol(f_bb)
    assert abs(r.raw[1, 2] - f_dd) < _tol(f_dd)
    assert np.max(r.raw[:, -1]) == 0.0 and np.max(r.back_hit) == 0.0
    assert r.row_sum_error < 1e-9 and r.reciprocity_error < 1e-9
    alone = trace((bore,), SET)
    assert abs(alone.raw[0, 0] - f_bb) < _tol(f_bb)
    assert abs(alone.raw[0, 1] - 2.0 * f_bd) < _tol(2.0 * f_bd)


def test_disc_to_coaxial_annulus() -> None:
    """A disc to a ring built as a disc with a hole: difference of two disc factors."""
    src = Surface("src", make_disc(np.zeros(3), Z, 0.3))
    hole = make_disc(np.array([0, 0, 0.5]), -Z, 0.25)
    ring = Surface("ring", make_disc(np.array([0, 0, 0.5]), -Z, 0.6), holes=(hole,))
    r = trace((src, ring), SET)
    f = _disc_f(0.3, 0.6, 0.5) - _disc_f(0.3, 0.25, 0.5)
    assert abs(r.raw[0, 1] - f) < _tol(f)
    assert math.isclose(r.areas_m2[1], math.pi * (0.36 - 0.0625))


def test_plate_with_parts_in_holes_equals_whole_plate() -> None:
    """A plate with two holes plus the parts filling them sees like the whole plate."""
    rect_hole = _rect([0.3, 0.2, 0.0], [0.4, 0, 0], [0, 0.3, 0])
    disc_hole = make_disc(np.array([0.5, 0.75, 0.0]), Z, 0.15)
    plate = Surface("plate", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]), holes=(rect_hole, disc_hole))
    parts = (Surface("part_r", rect_hole), Surface("part_d", disc_hole))
    opp = Surface("opp", _rect([0, 0, 0.5], [0, 1, 0], [1, 0, 0]))
    r = trace((plate, *parts, opp), SET)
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


def test_closed_box_rows_sum_to_one() -> None:
    """Inside a closed box nothing escapes and every row sums to 1."""
    r = trace(_box(inward=True), TraceSettings(20_000, 3))
    assert np.max(r.raw[:, -1]) == 0.0 and np.max(r.back_hit) == 0.0
    assert np.allclose(np.sum(r.final, axis=1), 1.0, atol=1e-9)
    assert r.reciprocity_error < 1e-9
    f = parallel_rect_view_factor(1.0, 1.0, 1.0)
    assert abs(r.final[0, 1] - f) < _tol(f, 20_000)


def test_convex_body_sees_only_escaped() -> None:
    """An outward box alone sends everything to the escaped column."""
    r = trace(_box(inward=False), TraceSettings(5_000, 3))
    expect = np.zeros_like(r.final)
    expect[:, -1] = 1.0
    assert np.array_equal(r.final, expect) and np.array_equal(r.raw, expect)


def test_deterministic_and_chunk_independent() -> None:
    """Same seed gives the same bytes; the chunk size does not matter."""
    a = trace(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=8192))
    b = trace(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=8192))
    c = trace(_box(inward=True), TraceSettings(7_000, 5, chunk_rays=999))
    d = trace(_box(inward=True), TraceSettings(7_000, 6))
    assert a.raw.tobytes() == b.raw.tobytes() and a.final.tobytes() == b.final.tobytes()
    assert np.array_equal(a.raw, c.raw) and np.array_equal(a.final, c.final)
    assert not np.array_equal(a.raw, d.raw)


def test_back_hits_name_the_struck_surface() -> None:
    """A plate with its lower face missing collects back hits from the plate below."""
    low = Surface("low", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]))
    top = Surface("top_upper_face", _rect([0, 0, 1.0], [1, 0, 0], [0, 1, 0]))
    other = Surface("away", _rect([3, 0, 0], [0, 1, 0], [1, 0, 0]))
    r = trace((low, top, other), SET)
    f = parallel_rect_view_factor(1.0, 1.0, 1.0)
    assert abs(r.back_hit_pairs[0, 1] - f) < _tol(f)
    assert r.worst_back_hit[0] == 1 and r.worst_back_hit[2] == -1
    assert r.raw[0, 1] == 0.0 and r.back_hit[1] == 0.0
    assert abs(float(np.sum(r.raw[0])) - (1.0 - r.back_hit[0])) < 1e-12
    assert r.row_sum_error < 1e-12


def test_receive_only_rows_by_reciprocity() -> None:
    """A large receive-only disc sees a small emitting one as A_small F / A_large."""
    small = Surface("small", make_disc(np.zeros(3), Z, 0.1))
    large = Surface("large", make_disc(np.array([0, 0, 0.3]), -Z, 1.0), receive_only=True)
    r = trace((small, large), SET)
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


def test_zero_thickness_plate_between_two_plates() -> None:
    """Two opposite faces in one plane each see only their own side; no back hits."""
    lo = Surface("lo", _rect([0, 0, 0], [1, 0, 0], [0, 1, 0]))
    mid_down = Surface("mid_down", _rect([0, 0, 0.5], [0, 1, 0], [1, 0, 0]))
    mid_up = Surface("mid_up", _rect([0, 0, 0.5], [1, 0, 0], [0, 1, 0]))
    hi = Surface("hi", _rect([0, 0, 1.0], [0, 1, 0], [1, 0, 0]))
    r = trace((lo, mid_down, mid_up, hi), SET)
    f = parallel_rect_view_factor(1.0, 1.0, 0.5)
    assert np.max(r.back_hit) == 0.0
    assert abs(r.raw[1, 0] - f) < _tol(f) and abs(r.raw[2, 3] - f) < _tol(f)
    assert r.raw[1, 3] == 0.0 and r.raw[2, 0] == 0.0 and r.raw[0, 3] == 0.0
    assert r.raw[1, 2] == 0.0 and r.raw[2, 1] == 0.0


def test_weighted_closure_moves_small_plate_less() -> None:
    """Area ratio 13: the weighted closure moves the small factor less than a plain average.

    With x = A_s F_s and y = A_l F_l the weighted move is |y - x| / (A_s + A_l) and the
    plain one |y - x| / (2 A_s): their ratio 2 A_s / (A_s + A_l) = 0.145 is fixed by the
    areas. The weighted move is also bounded by 5 standard errors of |y - x| / (A_s + A_l).
    """
    small = Surface("small", _rect([0.36, 0.36, 0.0], [0.28, 0, 0], [0, 0.28, 0]))
    large = Surface("large", _rect([0, 0, 0.3], [0, 1, 0], [1, 0, 0]))
    n = 20_000
    r = trace((small, large), TraceSettings(n, 21))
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
