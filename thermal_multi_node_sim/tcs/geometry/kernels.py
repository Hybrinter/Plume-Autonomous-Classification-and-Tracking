"""Compiled ray kernels of the trace and of the visibility map (imported lazily).

Functions
---------
trace_rays (compiled)
    Builds the diffuse direction of every ray of one emitting surface (and, for a
    rectangle, its start), finds its first hit among the candidate surfaces and tallies
    it (front hit, back hit, escaped).
visibility_facet (compiled)
    For the sample points of one facet and every map direction above its horizon,
    counts the rays that strike nothing.
run_trace_rays, run_trace_rect, run_visibility_facet
    Python wrappers that unpack a PackedScene into the compiled calls; they return the
    counts of decisions taken on the exact path.
cast_rays, cast_any, built_directions
    Per-ray test entry points: they call the same compiled kernels as production with
    the optional per-ray output arrays switched on (first hit, side and key; escapes;
    built directions).

Non-obvious behaviour:
- Same results as numpy, ray by ray. Every decision of a kernel (a hit beyond
  ``t_min``, an edge coordinate inside the slack, a point in a hole, which of two hits
  is nearer, which side is struck) is the decision that ``raycast.py`` takes. A
  decision is first taken in plain arithmetic, and kept only when an error bound proves
  it: ``_SCREEN`` = 1e-13 relative, about 900 times the largest difference between the
  plain order and the BLAS order of a three-term dot product, propagated through the
  distance, the edge coordinates, the disc radius and the hole tests. A first hit is
  kept as an interval of its key; two hits are ordered only when their intervals do
  not overlap. The tally needs the winner and its side, never the key value.
- Exact path. When a bound does not prove a decision, the ray (trace) or the test
  (map) is redone with numpy's own arithmetic: ``_fma`` reproduces a fused
  multiply-add exactly (Dekker's error-free product plus Knuth's error-free sum,
  wrong only when an intermediate sum is within about 2^-50 of a rounding midpoint),
  and ``_dot`` applies the order of the BLAS routine numpy uses (see ``packed.py``).
  The sums over three components (``np.sum(..., axis=1)``) are plain left-to-right
  sums. ``math.cos`` and ``math.sin`` give the same values as numpy's on the measured
  machine. On the baseline no ray takes the exact path; cylinders always do.
- Known limits of the reproduction: numpy uses yet another order for a cast of a single
  ray, and for a hole test when only one ray of a chunk struck the owner surface; the
  exact path always uses the order of two or more rays. A difference needs a value
  within rounding of a threshold (an edge, ``t_min``, a tie of two distances).
- First hit (``trace_rays``): a back-side hit takes ``t_min`` more in the comparison
  only. Of two hits with equal keys the one of the lower surface index wins, the tie
  rule of ``numpy.argmin``. The flat candidates are tested in the order of the hits of
  the earlier calls of the same row (most first; ascending index in the first call),
  so that the nearest hit is usually found first and the other candidates end at the
  distance test; the tie rule is applied with the surface index, so the order does not
  change the result. The exact path tests every candidate in ascending index.
- Any hit (``visibility_facet``): the test of a point and direction stops at the first
  candidate struck (front or back); the order of the candidates is free. The dot
  products of a direction with every candidate and of every point with every candidate
  are computed once per call, exactly, into arrays allocated once per call. Per
  direction, the rectangles without holes are tested for all points at once (candidate
  by candidate, without branches); the other candidates, and every point whose
  rectangle test was not proven, go through the scalar test. The targets of a
  direction are listed in ``active`` before the point loops, after the pruning.
- Pruning (``visibility_facet`` with ``corners``, a flat emitter and a flat target).
  For one direction, the distance ``T(p) = (an - p.n) / (d.n)`` and the edge
  coordinates ``S(p) = ((p.u - c.u) + T(p) d.u) / (u.u)`` are affine in the start
  point, so over the rectangle of the four corners their extremes are at the corners.
  Every sample point lies in that rectangle: the emitter rectangle itself, or for a
  disc the square ``centre +- r e1 +- r e2`` with the ``e1``, ``e2`` of its points;
  holes of the emitter only remove points. All miss: ``T <= t_min`` at every corner,
  or one coordinate of a rectangle target outside ``[_EDGE_LO, _EDGE_HI]`` on the same
  side at every corner; the target leaves the list of the direction. A hole of the
  target only removes hits, so this holds with holes; a disc target takes the distance
  test only. All hit: a rectangle target without holes with ``T > t_min`` and both
  coordinates inside at every corner; every point is blocked and the direction is
  skipped (tally 0, no ray). The emitter is excluded before the tests (a flat surface
  never strikes itself), and any side counts as a hit in the map, so the back-face rule
  does not enter. Cylinder emitters (no corners) and cylinder targets are not pruned.
- Margin of the pruning: every comparison is widened by ``_PRUNE`` = 1e-9 times the
  magnitude of what it compares, so that a value within rounding of a threshold is
  not pruned. Distance: ``1e-9 ((|an| + p_max) / |d.n| + max |T|)``, with ``p_max``
  the largest 1-norm of a point or corner; coordinate: ``1e-9 (((|c.u| + p_max
  sum|u|) + |d.u| T_scale) / (u.u) + 1)``. These bound the terms summed in ``T`` and
  ``S`` (unit normal, |p.u| <= p_max sum|u|), so the rounding of a point's value
  (numpy's or this kernel's, a few ulp of them), the rounding of the corners and a
  point that lies outside the rectangle by rounding together stay about 1e6 times
  below the margin. Being relative, the margin keeps that ratio at every scene size
  and position; the ``+ 1`` keeps at least 1e-9 on a unit coordinate. With the margin
  every point's computed decision is the corner decision, so the pruned rows equal the
  rows without pruning. A non-finite corner value prunes nothing (the comparisons are
  False).
- Holes: a hit strictly inside a hole of the struck surface is removed, with the test
  of ``holes.inside_flat(strict=True)`` on the hit point ``p + t d``.
- Division guards as in numpy (``denom != 0``, ``q != 0``); the jit uses the numpy error
  model, so no division raises.
- The hit test is written inside the loops of each kernel; only the scalar ``_fma`` and
  ``_dot`` are shared, and LLVM inlines them. No array is allocated per ray.

Satisfies: speed-up spec 4.1 item 2, 4.2 items 4, 5 and 6; 4.3; 9.1, 9.2 items 1 and 2.
"""

import math

import numpy as np
import numpy.typing as npt

from .. import accel
from ..types import BoolArray, FloatArray
from .packed import PackedScene

IntArray = npt.NDArray[np.int64]

_EDGE_LO: float = -1e-12
_EDGE_HI: float = 1.0 + 1e-12
_SPLIT: float = 134217729.0
_TWO_PI: float = 2.0 * math.pi
_SCREEN: float = 1e-13  # error factor of the plain-arithmetic screen (about 900 ulp)
_PRUNE: float = 1e-9  # relative margin of the pruning tests (about 9e6 ulp)


@accel.jit
def _fma(a: float, ah: float, al: float, b: float, bh: float, bl: float, c: float) -> float:
    """Fused multiply-add ``a b + c`` with one rounding, from Dekker halves.

    Inputs: a, b (float), the factors; ah, al, bh, bl (float), their Dekker halves;
    c (float), the addend.
    Outputs: float, ``a b + c`` rounded once (see the module notes on the exactness).
    """
    m = a * b
    e = al * bl - (((m - ah * bh) - al * bh) - ah * bl)
    s = m + c
    bb = s - m
    err = (m - (s - bb)) + (c - bb)
    return s + (err + e)


@accel.jit
def _dot(
    x0: float,
    x1: float,
    x2: float,
    xh0: float,
    xh1: float,
    xh2: float,
    xl0: float,
    xl1: float,
    xl2: float,
    vec: FloatArray,
    hi: FloatArray,
    lo: FloatArray,
    row: int,
    slot: int,
    first: int,
) -> float:
    """Dot product of a 3-vector with a packed vector, in the order of BLAS.

    Inputs: x0, x1, x2 (float), the vector; xh*, xl* (float), its Dekker halves; vec,
    hi, lo (FloatArray, (K, 4, 3)), packed vectors and halves; row, slot (int), the
    packed vector; first (int), 0 for ``fma(x2, y2, fma(x1, y1, x0 y0))`` (matrix
    product), 1 for ``fma(x2, y2, fma(x0, y0, x1 y1))`` (matrix-vector product).
    Outputs: float.
    """
    if first == 0:
        acc = x0 * vec[row, slot, 0]
        acc = _fma(x1, xh1, xl1, vec[row, slot, 1], hi[row, slot, 1], lo[row, slot, 1], acc)
    else:
        acc = x1 * vec[row, slot, 1]
        acc = _fma(x0, xh0, xl0, vec[row, slot, 0], hi[row, slot, 0], lo[row, slot, 0], acc)
    return _fma(x2, xh2, xl2, vec[row, slot, 2], hi[row, slot, 2], lo[row, slot, 2], acc)


@accel.jit
def trace_rays(
    points: FloatArray,
    normals: FloatArray,
    frame: FloatArray,
    pt_uniforms: FloatArray,
    uniforms: FloatArray,
    dirs_in: FloatArray,
    cand: IntArray,
    emitter: int,
    kind: IntArray,
    first: IntArray,
    vec: FloatArray,
    hi: FloatArray,
    lo: FloatArray,
    sc: FloatArray,
    self_hit: BoolArray,
    inner: BoolArray,
    hole_start: IntArray,
    hole_kind: IntArray,
    hole_vec: FloatArray,
    hole_hi: FloatArray,
    hole_lo: FloatArray,
    hole_sc: FloatArray,
    t_min: float,
    counts: IntArray,
    backs: IntArray,
    ray_hit: IntArray,
    ray_front: BoolArray,
    ray_key: FloatArray,
    ray_dir: FloatArray,
    stats: IntArray,
) -> None:
    """Cast the rays of one emitting surface (or a block of them) and tally first hits.

    Inputs:
        points, normals (FloatArray, (n, 3) or (0, 3)): ray starts and emitting
            normals (``sample_uniform``), used when ``frame`` is empty; frame
            (FloatArray, (4, 3) or (0, 3)): corner, edge u, edge v and unit normal of a
            rectangular emitter, whose starts are then built here from pt_uniforms
            (FloatArray, (n, 2)) as ``(corner + r0 u) + r1 v``, the operations of
            ``sample_uniform``; uniforms (FloatArray, (n, 2)): the numbers of the
            directions (``rng.random``); dirs_in (FloatArray, (n, 3) or (0, 3)): given directions
            that replace the built ones (tests), empty in production.
        cand (IntArray, (C,)): candidate surfaces, ascending; emitter (int): surface the
            rays start on (excluded unless ``self_hit``), or -1.
        kind ... hole_sc, t_min: the fields of a PackedScene.
        counts (IntArray, (S + 1,)), backs (IntArray, (S,)): tallies, added to.
        ray_hit (IntArray), ray_front (BoolArray), ray_key (FloatArray), each (n,) or
            (0,); ray_dir (FloatArray, (n, 3) or (0, 3)): per-ray outputs (tests), filled
            when not empty: struck surface or -1, front side, exact key of the hit (inf
            for none), direction.
        stats (IntArray, (2,)): added to: rays redone on the exact path; candidates and
            hole tests evaluated with the exact emulation.
    Outputs: None (writes counts, backs, the per-ray outputs and stats).
    Notes: the direction follows ``tangent_frames`` and ``cosine_directions`` operation
    by operation. Pass 0 decides each ray in plain arithmetic with error bounds for
    the flat candidates (rectangles, discs and their holes, in the order of the hits
    so far, read from ``counts`` and ``backs`` at the start of the call) and with the
    exact emulation for cylinders; a ray with any unproven decision is redone in pass
    1, all exact, in ascending index. With ``ray_hit`` given, pass 1 runs for every ray
    to give the exact key, while the hit and side recorded are those of the production
    decision.
    """
    n = uniforms.shape[0]
    built = frame.shape[0] > 0
    n_s = kind.shape[0]
    n_c = cand.shape[0]
    given = dirs_in.shape[0] > 0
    record = ray_hit.shape[0] > 0
    keep_dir = ray_dir.shape[0] > 0
    n_pl = 0
    for ci in range(n_c):
        j = cand[ci]
        if kind[j] != 2 and j != emitter:
            n_pl += 1
    hits = np.zeros(n_pl, dtype=np.int64)  # first hits so far of each plain candidate
    pl_j = np.zeros(n_pl, dtype=np.int64)  # plain candidates (flat, not the emitter)
    ex_j = np.zeros(n_c - n_pl, dtype=np.int64)  # the other candidates, ascending
    a = 0
    b = 0
    for ci in range(n_c):
        j = cand[ci]
        if kind[j] != 2 and j != emitter:
            pl_j[a] = j
            hits[a] = -(counts[j] + backs[j])
            a += 1
        else:
            ex_j[b] = j
            b += 1
    pl_j = pl_j[np.argsort(hits, kind="mergesort")]
    pl = np.zeros((n_pl, 27), dtype=np.float64)  # gathered plain candidates, per call
    for a in range(n_pl):
        j = pl_j[a]
        for m in range(3):
            pl[a, m] = vec[j, 1, m]
            pl[a, 3 + m] = vec[j, 2, m]
            pl[a, 6 + m] = vec[j, 3, m]
            pl[a, 19 + m] = vec[j, 0, m]
        pl[a, 9] = sc[j, 0]
        pl[a, 10] = abs(sc[j, 0])
        pl[a, 11] = sc[j, 1]
        pl[a, 12] = abs(sc[j, 1])
        pl[a, 13] = sc[j, 2]
        pl[a, 14] = abs(sc[j, 2])
        pl[a, 15] = sc[j, 11]
        pl[a, 16] = sc[j, 12]
        pl[a, 17] = sc[j, 9]
        pl[a, 18] = sc[j, 10]
        pl[a, 22] = (abs(vec[j, 0, 0]) + abs(vec[j, 0, 1])) + abs(vec[j, 0, 2])
        pl[a, 23] = sc[j, 5]
        pl[a, 24] = sc[j, 7]
        pl[a, 25] = float(kind[j])
        pl[a, 26] = 1.0 if hole_start[j + 1] > hole_start[j] else 0.0
    for k in range(n):
        if built:
            r0 = pt_uniforms[k, 0]
            r1 = pt_uniforms[k, 1]
            p0 = (frame[0, 0] + r0 * frame[1, 0]) + r1 * frame[2, 0]
            p1 = (frame[0, 1] + r0 * frame[1, 1]) + r1 * frame[2, 1]
            p2 = (frame[0, 2] + r0 * frame[1, 2]) + r1 * frame[2, 2]
        else:
            p0 = points[k, 0]
            p1 = points[k, 1]
            p2 = points[k, 2]
        if given:
            d0 = dirs_in[k, 0]
            d1 = dirs_in[k, 1]
            d2 = dirs_in[k, 2]
        else:
            if built:
                nx = frame[3, 0]
                ny = frame[3, 1]
                nz = frame[3, 2]
            else:
                nx = normals[k, 0]
                ny = normals[k, 1]
                nz = normals[k, 2]
            if abs(nx) > 0.9:
                s0 = 0.0
                s1 = 1.0
            else:
                s0 = 1.0
                s1 = 0.0
            sn = (s0 * nx + s1 * ny) + 0.0 * nz
            a0 = s0 - sn * nx
            a1 = s1 - sn * ny
            a2 = 0.0 - sn * nz
            norm = math.sqrt((a0 * a0 + a1 * a1) + a2 * a2)
            a0 = a0 / norm
            a1 = a1 / norm
            a2 = a2 / norm
            b0 = ny * a2 - nz * a1
            b1 = nz * a0 - nx * a2
            b2 = nx * a1 - ny * a0
            r0 = uniforms[k, 0]
            sin_t = math.sqrt(r0)
            cos_t = math.sqrt(1.0 - r0)
            phi = _TWO_PI * uniforms[k, 1]
            ca = sin_t * math.cos(phi)
            sa = sin_t * math.sin(phi)
            d0 = (ca * a0 + sa * b0) + cos_t * nx
            d1 = (ca * a1 + sa * b1) + cos_t * ny
            d2 = (ca * a2 + sa * b2) + cos_t * nz
        if keep_dir:
            ray_dir[k, 0] = d0
            ray_dir[k, 1] = d1
            ray_dir[k, 2] = d2
        pp = (p0 * p0 + p1 * p1) + p2 * p2
        pd = (p0 * d0 + p1 * d1) + p2 * d2
        e_p = _SCREEN * ((abs(p0) + abs(p1)) + abs(p2))
        e_d = _SCREEN * ((abs(d0) + abs(d1)) + abs(d2))
        e_d2 = 2.0 * e_d
        e_pp = (abs(p0) + abs(p1)) + abs(p2)
        e_dd = (abs(d0) + abs(d1)) + abs(d2)
        have_split = False
        ph0 = ph1 = ph2 = pl0 = pl1 = pl2 = 0.0
        dh0 = dh1 = dh2 = dl0 = dl1 = dl2 = 0.0
        res_j = -2
        res_back = False
        exact_key = np.inf
        attempt = 0
        while True:
            unsure = False
            best_lo = np.inf
            best_hi = np.inf
            best_j = -1
            best_back = False
            if attempt == 0:
                for ai in range(n_pl):
                    jj = pl_j[ai]
                    n0 = pl[ai, 0]
                    n1 = pl[ai, 1]
                    n2 = pl[ai, 2]
                    dn_a = (d0 * n0 + d1 * n1) + d2 * n2
                    if not (abs(dn_a) > e_d2):
                        unsure = True
                        break
                    pn_a = (p0 * n0 + p1 * n1) + p2 * n2
                    inv_dn = 1.0 / dn_a
                    t_a = (pl[ai, 9] - pn_a) * inv_dn
                    e_num = e_p + _SCREEN * (pl[ai, 10] + abs(pn_a))
                    e_t = 2.0 * (e_num + abs(t_a) * e_d) * abs(inv_dn) + _SCREEN * abs(t_a)
                    t_lo = t_a - e_t
                    t_hi = t_a + e_t
                    if t_hi <= t_min or t_lo > best_hi or (t_lo == best_hi and jj > best_j):
                        continue
                    if not (t_lo > t_min and t_hi < np.inf):
                        unsure = True
                        break
                    e_pd = e_p + t_hi * e_d
                    if pl[ai, 25] == 0.0:
                        u0 = pl[ai, 3]
                        u1 = pl[ai, 4]
                        u2 = pl[ai, 5]
                        pu_a = (p0 * u0 + p1 * u1) + p2 * u2
                        du_a = (d0 * u0 + d1 * u1) + d2 * u2
                        s_a = ((pu_a - pl[ai, 11]) + t_a * du_a) * pl[ai, 15]
                        e_s = (
                            e_pd * pl[ai, 17]
                            + e_t * abs(du_a)
                            + _SCREEN * ((abs(pu_a) + pl[ai, 12]) + abs(t_a * du_a))
                        ) * pl[ai, 15] + _SCREEN * abs(s_a)
                        if s_a + e_s < _EDGE_LO or s_a - e_s > _EDGE_HI:
                            continue
                        if not (s_a - e_s >= _EDGE_LO and s_a + e_s <= _EDGE_HI):
                            unsure = True
                            break
                        v0 = pl[ai, 6]
                        v1 = pl[ai, 7]
                        v2 = pl[ai, 8]
                        pv_a = (p0 * v0 + p1 * v1) + p2 * v2
                        dv_a = (d0 * v0 + d1 * v1) + d2 * v2
                        s_a = ((pv_a - pl[ai, 13]) + t_a * dv_a) * pl[ai, 16]
                        e_s = (
                            e_pd * pl[ai, 18]
                            + e_t * abs(dv_a)
                            + _SCREEN * ((abs(pv_a) + pl[ai, 14]) + abs(t_a * dv_a))
                        ) * pl[ai, 16] + _SCREEN * abs(s_a)
                        if s_a + e_s < _EDGE_LO or s_a - e_s > _EDGE_HI:
                            continue
                        if not (s_a - e_s >= _EDGE_LO and s_a + e_s <= _EDGE_HI):
                            unsure = True
                            break
                    else:
                        c0 = pl[ai, 19]
                        c1 = pl[ai, 20]
                        c2 = pl[ai, 21]
                        pc_a = (p0 * c0 + p1 * c1) + p2 * c2
                        dc_a = (d0 * c0 + d1 * c1) + d2 * c2
                        ww_a = (pp - 2.0 * pc_a) + pl[ai, 23]
                        wd_a = pd - dc_a
                        e_ww = 2.0 * e_p * pl[ai, 22] + _SCREEN * (
                            (pp + 2.0 * abs(pc_a)) + abs(pl[ai, 23])
                        )
                        e_wd = e_d * pl[ai, 22] + _SCREEN * (abs(pd) + abs(dc_a))
                        rr_a = ww_a + t_a * (2.0 * wd_a + t_a)
                        e_rr = (
                            e_ww
                            + 2.0 * t_hi * e_wd
                            + e_t * (2.0 * (abs(wd_a) + e_wd) + 2.0 * t_hi)
                            + _SCREEN * (abs(ww_a) + t_hi * (2.0 * abs(wd_a) + t_hi))
                        )
                        if rr_a - e_rr > pl[ai, 24]:
                            continue
                        if not (rr_a + e_rr <= pl[ai, 24]):
                            unsure = True
                            break
                    if pl[ai, 26] != 0.0:
                        e_q = e_t * e_dd + _SCREEN * (e_pp + t_hi * e_dd)
                        in_hole = False
                        for hh in range(hole_start[jj], hole_start[jj + 1]):
                            r0h = (p0 + t_a * d0) - hole_vec[hh, 0, 0]
                            r1h = (p1 + t_a * d1) - hole_vec[hh, 0, 1]
                            r2h = (p2 + t_a * d2) - hole_vec[hh, 0, 2]
                            e_r = e_q + _SCREEN * ((abs(r0h) + abs(r1h)) + abs(r2h))
                            state = 0
                            if hole_kind[hh] == 0:
                                g0 = r0h * hole_vec[hh, 2, 0]
                                g1 = r1h * hole_vec[hh, 2, 1]
                                g2 = r2h * hole_vec[hh, 2, 2]
                                ga = (abs(hole_vec[hh, 2, 0]) + abs(hole_vec[hh, 2, 1])) + abs(
                                    hole_vec[hh, 2, 2]
                                )
                                s_u = ((g0 + g1) + g2) / hole_sc[hh, 0]
                                e_u = (
                                    e_r * ga + _SCREEN * ((abs(g0) + abs(g1)) + abs(g2))
                                ) / hole_sc[hh, 0] + _SCREEN * abs(s_u)
                                g0 = r0h * hole_vec[hh, 3, 0]
                                g1 = r1h * hole_vec[hh, 3, 1]
                                g2 = r2h * hole_vec[hh, 3, 2]
                                ga = (abs(hole_vec[hh, 3, 0]) + abs(hole_vec[hh, 3, 1])) + abs(
                                    hole_vec[hh, 3, 2]
                                )
                                s_v = ((g0 + g1) + g2) / hole_sc[hh, 1]
                                e_v = (
                                    e_r * ga + _SCREEN * ((abs(g0) + abs(g1)) + abs(g2))
                                ) / hole_sc[hh, 1] + _SCREEN * abs(s_v)
                                if (
                                    s_u + e_u <= 0.0
                                    or s_u - e_u >= 1.0
                                    or s_v + e_v <= 0.0
                                    or s_v - e_v >= 1.0
                                ):
                                    state = -1
                                elif (
                                    s_u - e_u > 0.0
                                    and s_u + e_u < 1.0
                                    and s_v - e_v > 0.0
                                    and s_v + e_v < 1.0
                                ):
                                    state = 1
                            else:
                                g0 = r0h * hole_vec[hh, 1, 0]
                                g1 = r1h * hole_vec[hh, 1, 1]
                                g2 = r2h * hole_vec[hh, 1, 2]
                                ga = (abs(hole_vec[hh, 1, 0]) + abs(hole_vec[hh, 1, 1])) + abs(
                                    hole_vec[hh, 1, 2]
                                )
                                al = (g0 + g1) + g2
                                e_al = e_r * ga + _SCREEN * ((abs(g0) + abs(g1)) + abs(g2))
                                rr2 = (r0h * r0h + r1h * r1h) + r2h * r2h
                                rabs = (abs(r0h) + abs(r1h)) + abs(r2h)
                                e_rr2 = (2.0 * rabs + 3.0 * e_r) * e_r + _SCREEN * rr2
                                rad2 = rr2 - al * al
                                e_h = (
                                    e_rr2
                                    + (2.0 * abs(al) + e_al) * e_al
                                    + _SCREEN * (rr2 + al * al)
                                )
                                if rad2 + e_h < hole_sc[hh, 2]:
                                    state = 1
                                elif rad2 - e_h >= hole_sc[hh, 2]:
                                    state = -1
                            if state == 0:
                                unsure = True
                                break
                            if state == 1:
                                in_hole = True
                                break
                        if unsure:
                            break
                        if in_hole:
                            continue
                    back = dn_a > 0.0
                    if back:
                        k_lo = (t_lo + t_min) * (1.0 - _SCREEN)
                        k_hi = (t_hi + t_min) * (1.0 + _SCREEN)
                    else:
                        k_lo = t_lo
                        k_hi = t_hi
                    if k_hi < best_lo:
                        best_lo = k_lo
                        best_hi = k_hi
                        best_j = jj
                        best_back = back
                    elif not (k_lo > best_hi or (k_lo == best_hi and jj > best_j)):
                        unsure = True
                        break
            n_ex = n_c if attempt == 1 else n_c - n_pl
            if unsure:
                n_ex = 0
            if n_ex > 0 and not have_split:
                have_split = True
                c = _SPLIT * p0
                ph0 = c - (c - p0)
                pl0 = p0 - ph0
                c = _SPLIT * p1
                ph1 = c - (c - p1)
                pl1 = p1 - ph1
                c = _SPLIT * p2
                ph2 = c - (c - p2)
                pl2 = p2 - ph2
                c = _SPLIT * d0
                dh0 = c - (c - d0)
                dl0 = d0 - dh0
                c = _SPLIT * d1
                dh1 = c - (c - d1)
                dl1 = d1 - dh1
                c = _SPLIT * d2
                dh2 = c - (c - d2)
                dl2 = d2 - dh2
            for ci in range(n_ex):
                j = cand[ci] if attempt == 1 else ex_j[ci]
                if j == emitter and not self_hit[j]:
                    continue
                kj = kind[j]
                f = first[j]
                n0 = vec[j, 1, 0]
                n1 = vec[j, 1, 1]
                n2 = vec[j, 1, 2]
                stats[1] += 1
                back = False
                t = np.inf
                if kj != 2:
                    dn_a = (d0 * n0 + d1 * n1) + d2 * n2
                    if abs(dn_a) > 2.0 * e_d:
                        pn_a = (p0 * n0 + p1 * n1) + p2 * n2
                        inv_dn = 1.0 / dn_a
                        t_a = (sc[j, 0] - pn_a) * inv_dn
                        e_num = e_p + _SCREEN * (abs(sc[j, 0]) + abs(pn_a))
                        e_t = 2.0 * (e_num + abs(t_a) * e_d) * abs(inv_dn) + _SCREEN * abs(t_a)
                        if t_a + e_t <= t_min or t_a - e_t > best_hi:
                            continue
                    dn = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 1, f)
                    if dn == 0.0:
                        continue
                    pn = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 1, f)
                    t = (sc[j, 0] - pn) / dn
                    if not (t > t_min) or t == np.inf or t > best_hi:
                        continue
                    if kj == 0:
                        pu = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 2, f)
                        du = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 2, f)
                        su = ((pu - sc[j, 1]) + t * du) / sc[j, 3]
                        if not (su >= _EDGE_LO and su <= _EDGE_HI):
                            continue
                        pv = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 3, f)
                        dv = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 3, f)
                        sv = ((pv - sc[j, 2]) + t * dv) / sc[j, 4]
                        if not (sv >= _EDGE_LO and sv <= _EDGE_HI):
                            continue
                    else:
                        pc = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 0, f)
                        dc = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 0, f)
                        ww = (pp - 2.0 * pc) + sc[j, 5]
                        wd = pd - dc
                        rr = ww + t * (2.0 * wd + t)
                        if not (rr <= sc[j, 7]):
                            continue
                    back = dn > 0.0
                else:
                    pc = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 0, f)
                    ww = (pp - 2.0 * pc) + sc[j, 5]
                    pa = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 1, f)
                    wa = pa - sc[j, 6]
                    da = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 1, f)
                    dc = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 0, f)
                    wd = pd - dc
                    aa = 1.0 - da * da
                    h = wd - wa * da
                    cq = (ww - wa * wa) - sc[j, 7]
                    disc = h * h - aa * cq
                    if not (aa > 1e-12 and disc >= 0.0):
                        continue
                    sq = math.sqrt(disc)
                    if h >= 0.0:
                        q = -(h + sq)
                    else:
                        q = -(h + -sq)
                    r_a = q / aa
                    r_b = cq / q if q != 0.0 else r_a
                    t_near = r_a if r_a <= r_b else r_b
                    t_far = r_b if r_a <= r_b else r_a
                    lim = sc[j, 8]
                    ok_near = t_near > t_min and abs(wa + t_near * da) <= lim
                    ok_far = t_far > t_min and abs(wa + t_far * da) <= lim
                    if ok_near:
                        t = t_near
                    elif ok_far:
                        t = t_far
                    else:
                        continue
                    if t > best_hi:
                        continue
                    back = ok_near if inner[j] else not ok_near
                in_hole = False
                for hh in range(hole_start[j], hole_start[j + 1]):
                    r0h = (p0 + t * d0) - hole_vec[hh, 0, 0]
                    r1h = (p1 + t * d1) - hole_vec[hh, 0, 1]
                    r2h = (p2 + t * d2) - hole_vec[hh, 0, 2]
                    state = 0
                    if hole_kind[hh] == 0:
                        g0 = r0h * hole_vec[hh, 2, 0]
                        g1 = r1h * hole_vec[hh, 2, 1]
                        g2 = r2h * hole_vec[hh, 2, 2]
                        s_u = ((g0 + g1) + g2) / hole_sc[hh, 0]
                        e_u = _SCREEN * (
                            ((abs(g0) + abs(g1)) + abs(g2)) / hole_sc[hh, 0] + abs(s_u)
                        )
                        g0 = r0h * hole_vec[hh, 3, 0]
                        g1 = r1h * hole_vec[hh, 3, 1]
                        g2 = r2h * hole_vec[hh, 3, 2]
                        s_v = ((g0 + g1) + g2) / hole_sc[hh, 1]
                        e_v = _SCREEN * (
                            ((abs(g0) + abs(g1)) + abs(g2)) / hole_sc[hh, 1] + abs(s_v)
                        )
                        if (
                            s_u + e_u <= 0.0
                            or s_u - e_u >= 1.0
                            or s_v + e_v <= 0.0
                            or s_v - e_v >= 1.0
                        ):
                            state = -1
                        elif (
                            s_u - e_u > 0.0
                            and s_u + e_u < 1.0
                            and s_v - e_v > 0.0
                            and s_v + e_v < 1.0
                        ):
                            state = 1
                    else:
                        g0 = r0h * hole_vec[hh, 1, 0]
                        g1 = r1h * hole_vec[hh, 1, 1]
                        g2 = r2h * hole_vec[hh, 1, 2]
                        al = (g0 + g1) + g2
                        e_al = _SCREEN * ((abs(g0) + abs(g1)) + abs(g2))
                        rr2 = (r0h * r0h + r1h * r1h) + r2h * r2h
                        rad2 = rr2 - al * al
                        e_r = (2.0 * abs(al) + e_al) * e_al + _SCREEN * (rr2 + al * al)
                        if rad2 + e_r < hole_sc[hh, 2]:
                            state = 1
                        elif rad2 - e_r >= hole_sc[hh, 2]:
                            state = -1
                    if state == 0:
                        stats[1] += 1
                        c = _SPLIT * r0h
                        rh0 = c - (c - r0h)
                        rl0 = r0h - rh0
                        c = _SPLIT * r1h
                        rh1 = c - (c - r1h)
                        rl1 = r1h - rh1
                        c = _SPLIT * r2h
                        rh2 = c - (c - r2h)
                        rl2 = r2h - rh2
                        if hole_kind[hh] == 0:
                            hu = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 2, 1,
                            )  # fmt: skip
                            su = hu / hole_sc[hh, 0]
                            hv = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 3, 1,
                            )  # fmt: skip
                            sv = hv / hole_sc[hh, 1]
                            if su > 0.0 and su < 1.0 and sv > 0.0 and sv < 1.0:
                                state = 1
                        else:
                            along = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 1, 1,
                            )  # fmt: skip
                            rad2 = ((r0h * r0h + r1h * r1h) + r2h * r2h) - along * along
                            if rad2 < hole_sc[hh, 2]:
                                state = 1
                    if state == 1:
                        in_hole = True
                        break
                if in_hole:
                    continue
                key = t + t_min if back else t
                if key < best_lo:
                    best_lo = key
                    best_hi = key
                    best_j = j
                    best_back = back
                elif attempt == 0 and not (key > best_hi):
                    unsure = True
                    break
            if attempt == 0:
                if unsure:
                    stats[0] += 1
                    attempt = 1
                    continue
                res_j = best_j
                res_back = best_back
                if not record:
                    break
                attempt = 1
                continue
            if res_j == -2:
                res_j = best_j
                res_back = best_back
            exact_key = best_lo
            break
        if res_j < 0:
            counts[n_s] += 1
        elif res_back:
            backs[res_j] += 1
        else:
            counts[res_j] += 1
        if record:
            ray_hit[k] = res_j
            ray_front[k] = res_j >= 0 and not res_back
            ray_key[k] = exact_key


@accel.jit
def visibility_facet(
    points: FloatArray,
    dirs: FloatArray,
    up: BoolArray,
    cand: IntArray,
    emitter: int,
    corners: FloatArray,
    kind: IntArray,
    first: IntArray,
    vec: FloatArray,
    hi: FloatArray,
    lo: FloatArray,
    sc: FloatArray,
    self_hit: BoolArray,
    hole_start: IntArray,
    hole_kind: IntArray,
    hole_vec: FloatArray,
    hole_hi: FloatArray,
    hole_lo: FloatArray,
    hole_sc: FloatArray,
    t_min: float,
    tally: IntArray,
    escape: BoolArray,
    stats: IntArray,
) -> None:
    """Count, per map direction, the sample points of one facet that see out.

    Inputs:
        points (FloatArray, (P, 3)): sample points of the facet; dirs (FloatArray,
            (D, 3)): map directions; up (BoolArray, (D,)): horizon mask of the facet
            (``n . d > 0`` from numpy); cand (IntArray, (C,)): candidate surfaces;
            emitter (int): the surface of the facet (excluded unless ``self_hit``);
            corners (FloatArray, (4, 3) or (0, 3)): corners of a flat region of the
            emitter plane that holds every sample point, or empty for no pruning.
        kind ... hole_sc, t_min: the fields of a PackedScene (``inner`` is not needed:
            any side counts as a hit).
        tally (IntArray, (D,)): escapes per direction, added to; escape (BoolArray,
            (P, D) or (0, 0)): per-ray output (tests), True where the ray escapes.
        stats (IntArray, (4,)): added to: rectangle tests decided with the exact
            division; hole tests decided with the exact emulation; directions decided
            all blocked by the pruning; directions left with no target (with corners).
    Outputs: None.
    Notes: see the module notes. Per point and candidate it stores the point parts of
    the hit test (rectangle: ``an - p.n``, ``p.u - c.u``, ``p.v - c.v``; disc:
    ``an - p.n`` and ``|p - c|^2`` in numpy's form; cylinder: ``w.a``, ``|w|^2`` and
    ``|w|^2 - (w.a)^2 - r^2``), per direction and candidate the direction parts, all
    exact. A rectangle test then uses ``1 / (d . n)`` and ``1 / (u . u)`` in place of
    the divisions, with an error bound; a decision the bound does not prove is made
    with the divisions of numpy. The pruning with ``corners`` is described in the
    module notes.
    """
    n_p = points.shape[0]
    n_d = dirs.shape[0]
    n_c = cand.shape[0]
    record = escape.shape[0] > 0
    n_k = corners.shape[0]
    p_max = 0.0  # largest 1-norm of a sample point or a corner, m
    for pi in range(n_p):
        p_max = max(p_max, (abs(points[pi, 0]) + abs(points[pi, 1])) + abs(points[pi, 2]))
    cn = np.zeros((n_k, n_c, 3), dtype=np.float64)  # corner parts, as the point parts
    for k in range(n_k):
        x0 = corners[k, 0]
        x1 = corners[k, 1]
        x2 = corners[k, 2]
        p_max = max(p_max, (abs(x0) + abs(x1)) + abs(x2))
        for ci in range(n_c):
            j = cand[ci]
            for m in range(3):
                g = (x0 * vec[j, m + 1, 0] + x1 * vec[j, m + 1, 1]) + x2 * vec[j, m + 1, 2]
                cn[k, ci, m] = sc[j, 0] - g if m == 0 else g - sc[j, m]
    pt = np.zeros((n_p, n_c, 3), dtype=np.float64)  # point parts per candidate
    for pi in range(n_p):
        p0 = points[pi, 0]
        p1 = points[pi, 1]
        p2 = points[pi, 2]
        c = _SPLIT * p0
        ph0 = c - (c - p0)
        pl0 = p0 - ph0
        c = _SPLIT * p1
        ph1 = c - (c - p1)
        pl1 = p1 - ph1
        c = _SPLIT * p2
        ph2 = c - (c - p2)
        pl2 = p2 - ph2
        pp = (p0 * p0 + p1 * p1) + p2 * p2
        for ci in range(n_c):
            j = cand[ci]
            f = first[j]
            kj = kind[j]
            if kj == 0:
                pn = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 1, f)
                pu = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 2, f)
                pv = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 3, f)
                pt[pi, ci, 0] = sc[j, 0] - pn
                pt[pi, ci, 1] = pu - sc[j, 1]
                pt[pi, ci, 2] = pv - sc[j, 2]
            elif kj == 1:
                pn = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 1, f)
                pc = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 0, f)
                pt[pi, ci, 0] = sc[j, 0] - pn
                pt[pi, ci, 1] = (pp - 2.0 * pc) + sc[j, 5]
            else:
                pc = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 0, f)
                pa = _dot(p0, p1, p2, ph0, ph1, ph2, pl0, pl1, pl2, vec, hi, lo, j, 1, f)
                ww = (pp - 2.0 * pc) + sc[j, 5]
                wa = pa - sc[j, 6]
                pt[pi, ci, 0] = wa
                pt[pi, ci, 1] = ww
                pt[pi, ci, 2] = (ww - wa * wa) - sc[j, 7]
    qt = np.zeros((n_c, 3, n_p), dtype=np.float64)  # the point parts, candidate-major
    for pi in range(n_p):
        for ci in range(n_c):
            for m in range(3):
                qt[ci, m, pi] = pt[pi, ci, m]
    dq = np.zeros((n_c, 4), dtype=np.float64)  # direction parts per candidate
    active = np.zeros(n_c, dtype=np.int64)  # candidates tested for the direction
    act_pl = np.zeros(n_c, dtype=np.int64)  # of those, rectangles without holes
    act_ot = np.zeros(n_c, dtype=np.int64)  # and the others
    blocked = np.zeros(n_p, dtype=np.bool_)  # point proven blocked for the direction
    unsure = np.zeros(n_p, dtype=np.bool_)  # a rectangle test of the point not proven
    for di in range(n_d):
        if not up[di]:
            continue
        d0 = dirs[di, 0]
        d1 = dirs[di, 1]
        d2 = dirs[di, 2]
        c = _SPLIT * d0
        dh0 = c - (c - d0)
        dl0 = d0 - dh0
        c = _SPLIT * d1
        dh1 = c - (c - d1)
        dl1 = d1 - dh1
        c = _SPLIT * d2
        dh2 = c - (c - d2)
        dl2 = d2 - dh2
        n_act = 0
        n_pl = 0
        n_ot = 0
        full = False
        for ci in range(n_c):
            j = cand[ci]
            if j == emitter and not self_hit[j]:
                continue
            f = first[j]
            kj = kind[j]
            if kj == 0:
                dq[ci, 0] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 1, f)
                if dq[ci, 0] == 0.0:
                    continue
                dq[ci, 1] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 2, f)
                dq[ci, 2] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 3, f)
                dq[ci, 3] = 1.0 / dq[ci, 0]
            elif kj == 1:
                dq[ci, 0] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 1, f)
                if dq[ci, 0] == 0.0:
                    continue
                dq[ci, 1] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 0, f)
            else:
                da = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 1, f)
                aa = 1.0 - da * da
                if not (aa > 1e-12):
                    continue
                dq[ci, 0] = da
                dq[ci, 1] = _dot(d0, d1, d2, dh0, dh1, dh2, dl0, dl1, dl2, vec, hi, lo, j, 0, f)
                dq[ci, 2] = aa
            if n_k > 0 and kj != 2:
                dn = dq[ci, 0]
                t_lo = np.inf
                t_hi = -np.inf
                for k in range(n_k):
                    t_lo = min(t_lo, cn[k, ci, 0] / dn)
                    t_hi = max(t_hi, cn[k, ci, 0] / dn)
                t_sc = (abs(sc[j, 0]) + p_max) / abs(dn) + max(abs(t_lo), abs(t_hi))
                if t_hi + _PRUNE * t_sc <= t_min:
                    continue
                gone = False
                every = kj == 0 and t_lo - _PRUNE * t_sc > t_min and t_sc < np.inf
                every = every and hole_start[j] == hole_start[j + 1]
                for m in range(1, 3 if kj == 0 else 1):
                    s_lo = np.inf
                    s_hi = -np.inf
                    for k in range(n_k):
                        s_k = (cn[k, ci, m] + (cn[k, ci, 0] / dn) * dq[ci, m]) * sc[j, 10 + m]
                        s_lo = min(s_lo, s_k)
                        s_hi = max(s_hi, s_k)
                    m_s = _PRUNE * (
                        ((abs(sc[j, m]) + p_max * sc[j, 8 + m]) + abs(dq[ci, m]) * t_sc)
                        * sc[j, 10 + m]
                        + 1.0
                    )
                    gone = gone or s_hi + m_s < _EDGE_LO or s_lo - m_s > _EDGE_HI
                    every = every and s_lo - m_s >= _EDGE_LO and s_hi + m_s <= _EDGE_HI
                if gone:
                    continue
                if every:
                    full = True
                    break
            active[n_act] = ci
            n_act += 1
            if kj == 0 and hole_start[j] == hole_start[j + 1]:
                act_pl[n_pl] = ci
                n_pl += 1
            else:
                act_ot[n_ot] = ci
                n_ot += 1
        if full:
            stats[2] += 1
            continue
        if n_act == 0 and n_k > 0:
            stats[3] += 1
        for pi in range(n_p):
            blocked[pi] = False
            unsure[pi] = False
        for ai in range(n_pl):
            ci = act_pl[ai]
            j = cand[ci]
            inv = dq[ci, 3]
            du = dq[ci, 1]
            dv = dq[ci, 2]
            adu = abs(du)
            adv = abs(dv)
            iuu = sc[j, 11]
            ivv = sc[j, 12]
            for pi in range(n_p):
                a0 = qt[ci, 0, pi]
                a1 = qt[ci, 1, pi]
                a2 = qt[ci, 2, pi]
                t_a = a0 * inv
                e_t = _SCREEN * abs(t_a)
                s_u = (a1 + t_a * du) * iuu
                e_u = (adu * e_t + _SCREEN * (abs(a1) + abs(t_a * du))) * iuu + _SCREEN * abs(s_u)
                s_v = (a2 + t_a * dv) * ivv
                e_v = (adv * e_t + _SCREEN * (abs(a2) + abs(t_a * dv))) * ivv + _SCREEN * abs(s_v)
                hit = (
                    (t_a - e_t > t_min)
                    & (t_a + e_t < np.inf)
                    & (s_u - e_u >= _EDGE_LO)
                    & (s_u + e_u <= _EDGE_HI)
                    & (s_v - e_v >= _EDGE_LO)
                    & (s_v + e_v <= _EDGE_HI)
                )
                miss = (
                    (t_a + e_t <= t_min)
                    | (s_u + e_u < _EDGE_LO)
                    | (s_u - e_u > _EDGE_HI)
                    | (s_v + e_v < _EDGE_LO)
                    | (s_v - e_v > _EDGE_HI)
                )
                blocked[pi] = blocked[pi] | hit
                unsure[pi] = unsure[pi] | (not (hit | miss))
        for pi in range(n_p):
            if blocked[pi]:
                continue
            p0 = points[pi, 0]
            p1 = points[pi, 1]
            p2 = points[pi, 2]
            pd = (p0 * d0 + p1 * d1) + p2 * d2
            blocked_p = False
            redo = unsure[pi]
            if redo:
                stats[0] += 1
            n_loop = n_act if redo else n_ot
            for ai in range(n_loop):
                ci = active[ai] if redo else act_ot[ai]
                j = cand[ci]
                kj = kind[j]
                t = np.inf
                if kj == 0:
                    proven = False
                    t_a = pt[pi, ci, 0] * dq[ci, 3]
                    e_t = _SCREEN * abs(t_a)
                    if t_a + e_t <= t_min:
                        continue
                    if t_a - e_t > t_min and t_a + e_t < np.inf:
                        s_a = (pt[pi, ci, 1] + t_a * dq[ci, 1]) * sc[j, 11]
                        e_s = (
                            abs(dq[ci, 1]) * e_t
                            + _SCREEN * (abs(pt[pi, ci, 1]) + abs(t_a * dq[ci, 1]))
                        ) * sc[j, 11] + _SCREEN * abs(s_a)
                        if s_a + e_s < _EDGE_LO or s_a - e_s > _EDGE_HI:
                            continue
                        if s_a - e_s >= _EDGE_LO and s_a + e_s <= _EDGE_HI:
                            s_a = (pt[pi, ci, 2] + t_a * dq[ci, 2]) * sc[j, 12]
                            e_s = (
                                abs(dq[ci, 2]) * e_t
                                + _SCREEN * (abs(pt[pi, ci, 2]) + abs(t_a * dq[ci, 2]))
                            ) * sc[j, 12] + _SCREEN * abs(s_a)
                            if s_a + e_s < _EDGE_LO or s_a - e_s > _EDGE_HI:
                                continue
                            proven = s_a - e_s >= _EDGE_LO and s_a + e_s <= _EDGE_HI
                    if proven:
                        if hole_start[j] == hole_start[j + 1]:
                            blocked_p = True
                            break
                        t = pt[pi, ci, 0] / dq[ci, 0]
                    else:
                        t = pt[pi, ci, 0] / dq[ci, 0]
                        if not (t > t_min) or t == np.inf:
                            continue
                        su = (pt[pi, ci, 1] + t * dq[ci, 1]) / sc[j, 3]
                        if not (su >= _EDGE_LO and su <= _EDGE_HI):
                            continue
                        sv = (pt[pi, ci, 2] + t * dq[ci, 2]) / sc[j, 4]
                        if not (sv >= _EDGE_LO and sv <= _EDGE_HI):
                            continue
                elif kj == 1:
                    t = pt[pi, ci, 0] / dq[ci, 0]
                    if not (t > t_min) or t == np.inf:
                        continue
                    wd = pd - dq[ci, 1]
                    rr = pt[pi, ci, 1] + t * (2.0 * wd + t)
                    if not (rr <= sc[j, 7]):
                        continue
                else:
                    wa = pt[pi, ci, 0]
                    da = dq[ci, 0]
                    aa = dq[ci, 2]
                    cq = pt[pi, ci, 2]
                    wd = pd - dq[ci, 1]
                    h = wd - wa * da
                    disc = h * h - aa * cq
                    if not (disc >= 0.0):
                        continue
                    sq = math.sqrt(disc)
                    if h >= 0.0:
                        q = -(h + sq)
                    else:
                        q = -(h + -sq)
                    r_a = q / aa
                    r_b = cq / q if q != 0.0 else r_a
                    t_near = r_a if r_a <= r_b else r_b
                    t_far = r_b if r_a <= r_b else r_a
                    lim = sc[j, 8]
                    if t_near > t_min and abs(wa + t_near * da) <= lim:
                        t = t_near
                    elif t_far > t_min and abs(wa + t_far * da) <= lim:
                        t = t_far
                    else:
                        continue
                in_hole = False
                for hh in range(hole_start[j], hole_start[j + 1]):
                    r0h = (p0 + t * d0) - hole_vec[hh, 0, 0]
                    r1h = (p1 + t * d1) - hole_vec[hh, 0, 1]
                    r2h = (p2 + t * d2) - hole_vec[hh, 0, 2]
                    state = 0
                    if hole_kind[hh] == 0:
                        g0 = r0h * hole_vec[hh, 2, 0]
                        g1 = r1h * hole_vec[hh, 2, 1]
                        g2 = r2h * hole_vec[hh, 2, 2]
                        s_u = ((g0 + g1) + g2) / hole_sc[hh, 0]
                        e_u = _SCREEN * (
                            ((abs(g0) + abs(g1)) + abs(g2)) / hole_sc[hh, 0] + abs(s_u)
                        )
                        g0 = r0h * hole_vec[hh, 3, 0]
                        g1 = r1h * hole_vec[hh, 3, 1]
                        g2 = r2h * hole_vec[hh, 3, 2]
                        s_v = ((g0 + g1) + g2) / hole_sc[hh, 1]
                        e_v = _SCREEN * (
                            ((abs(g0) + abs(g1)) + abs(g2)) / hole_sc[hh, 1] + abs(s_v)
                        )
                        if (
                            s_u + e_u <= 0.0
                            or s_u - e_u >= 1.0
                            or s_v + e_v <= 0.0
                            or s_v - e_v >= 1.0
                        ):
                            state = -1
                        elif (
                            s_u - e_u > 0.0
                            and s_u + e_u < 1.0
                            and s_v - e_v > 0.0
                            and s_v + e_v < 1.0
                        ):
                            state = 1
                    else:
                        g0 = r0h * hole_vec[hh, 1, 0]
                        g1 = r1h * hole_vec[hh, 1, 1]
                        g2 = r2h * hole_vec[hh, 1, 2]
                        al = (g0 + g1) + g2
                        e_al = _SCREEN * ((abs(g0) + abs(g1)) + abs(g2))
                        rr2 = (r0h * r0h + r1h * r1h) + r2h * r2h
                        rad2 = rr2 - al * al
                        e_r = (2.0 * abs(al) + e_al) * e_al + _SCREEN * (rr2 + al * al)
                        if rad2 + e_r < hole_sc[hh, 2]:
                            state = 1
                        elif rad2 - e_r >= hole_sc[hh, 2]:
                            state = -1
                    if state == 0:
                        stats[1] += 1
                        c = _SPLIT * r0h
                        rh0 = c - (c - r0h)
                        rl0 = r0h - rh0
                        c = _SPLIT * r1h
                        rh1 = c - (c - r1h)
                        rl1 = r1h - rh1
                        c = _SPLIT * r2h
                        rh2 = c - (c - r2h)
                        rl2 = r2h - rh2
                        if hole_kind[hh] == 0:
                            hu = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 2, 1,
                            )  # fmt: skip
                            su = hu / hole_sc[hh, 0]
                            hv = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 3, 1,
                            )  # fmt: skip
                            sv = hv / hole_sc[hh, 1]
                            if su > 0.0 and su < 1.0 and sv > 0.0 and sv < 1.0:
                                state = 1
                        else:
                            along = _dot(
                                r0h, r1h, r2h, rh0, rh1, rh2, rl0, rl1, rl2,
                                hole_vec, hole_hi, hole_lo, hh, 1, 1,
                            )  # fmt: skip
                            rad2 = ((r0h * r0h + r1h * r1h) + r2h * r2h) - along * along
                            if rad2 < hole_sc[hh, 2]:
                                state = 1
                    if state == 1:
                        in_hole = True
                        break
                if in_hole:
                    continue
                blocked_p = True
                break
            if not blocked_p:
                tally[di] += 1
                if record:
                    escape[pi, di] = True


_NO_DIRS: FloatArray = np.zeros((0, 3), dtype=np.float64)  # np.ndarray[float64, (0, 3)]
_NO_INT: IntArray = np.zeros(0, dtype=np.int64)  # np.ndarray[int64, (0,)]
_NO_BOOL: BoolArray = np.zeros(0, dtype=np.bool_)  # np.ndarray[bool, (0,)]
_NO_FLOAT: FloatArray = np.zeros(0, dtype=np.float64)  # np.ndarray[float64, (0,)]
_NO_UNI: FloatArray = np.zeros((0, 2), dtype=np.float64)  # np.ndarray[float64, (0, 2)]
_NO_ESCAPE: BoolArray = np.zeros((0, 0), dtype=np.bool_)  # np.ndarray[bool, (0, 0)]
NO_CORNERS: FloatArray = np.zeros((0, 3), dtype=np.float64)  # np.ndarray[float64, (0, 3)]


def run_trace_rays(
    packed: PackedScene,
    points: FloatArray,
    normals: FloatArray,
    uniforms: FloatArray,
    cand: IntArray,
    emitter: int,
    counts: IntArray,
    backs: IntArray,
) -> IntArray:
    """Run ``trace_rays`` for rays of one emitting surface without per-ray outputs.

    Inputs: packed (PackedScene); points, normals (FloatArray, (n, 3)); uniforms
    (FloatArray, (n, 2)); cand (IntArray, (C,)); emitter (int); counts (IntArray,
    (S + 1,)), backs (IntArray, (S,)), added to.
    Outputs: IntArray, (2,): rays redone on the exact path, exact evaluations.
    Notes: the empty per-ray arrays are module constants that the kernel only reads
    the length of, so concurrent calls share them safely.
    """
    stats = np.zeros(2, dtype=np.int64)  # np.ndarray[int64, (2,)]
    trace_rays(
        points, normals, _NO_DIRS, _NO_UNI, uniforms, _NO_DIRS, cand, emitter,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.inner, packed.hole_start, packed.hole_kind,
        packed.hole_vec, packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        counts, backs, _NO_INT, _NO_BOOL, _NO_FLOAT, _NO_DIRS, stats,
    )  # fmt: skip
    return stats


def run_trace_rect(
    packed: PackedScene,
    frame: FloatArray,
    pt_uniforms: FloatArray,
    uniforms: FloatArray,
    cand: IntArray,
    emitter: int,
    counts: IntArray,
    backs: IntArray,
) -> IntArray:
    """Run ``trace_rays`` for rays of a rectangular emitter whose starts it builds.

    Inputs: packed (PackedScene); frame (FloatArray, (4, 3)), corner, edge u, edge v and
    the unit normal of ``sample_uniform``; pt_uniforms, uniforms (FloatArray, (n, 2)),
    the numbers of the kept starts and of the directions; cand (IntArray, (C,));
    emitter (int); counts (IntArray, (S + 1,)), backs (IntArray, (S,)), added to.
    Outputs: IntArray, (2,): rays redone on the exact path, exact evaluations.
    """
    stats = np.zeros(2, dtype=np.int64)  # np.ndarray[int64, (2,)]
    trace_rays(
        _NO_DIRS, _NO_DIRS, frame, pt_uniforms, uniforms, _NO_DIRS, cand, emitter,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.inner, packed.hole_start, packed.hole_kind,
        packed.hole_vec, packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        counts, backs, _NO_INT, _NO_BOOL, _NO_FLOAT, _NO_DIRS, stats,
    )  # fmt: skip
    return stats


def run_visibility_facet(
    packed: PackedScene,
    points: FloatArray,
    dirs: FloatArray,
    up: BoolArray,
    cand: IntArray,
    emitter: int,
    corners: FloatArray,
    tally: IntArray,
) -> IntArray:
    """Run ``visibility_facet`` for one facet without per-ray outputs.

    Inputs: packed (PackedScene); points (FloatArray, (P, 3)); dirs (FloatArray,
    (D, 3)); up (BoolArray, (D,)); cand (IntArray, (C,)); emitter (int); corners
    (FloatArray, (4, 3) or (0, 3)), empty for no pruning; tally (IntArray, (D,)),
    added to.
    Outputs: IntArray, (4,): rectangle tests and hole tests decided exactly, directions
    pruned as all blocked, directions left with no target.
    """
    stats = np.zeros(4, dtype=np.int64)  # np.ndarray[int64, (4,)]
    visibility_facet(
        points, dirs, up, cand, emitter, corners,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.hole_start, packed.hole_kind, packed.hole_vec,
        packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min, tally, _NO_ESCAPE,
        stats,
    )  # fmt: skip
    return stats


def cast_rays(
    packed: PackedScene,
    points: FloatArray,
    dirs: FloatArray,
    cand: IntArray,
    emitter: int,
    prior: IntArray | None = None,
) -> tuple[IntArray, BoolArray, FloatArray]:
    """First hit of given rays through the production ``trace_rays`` (test entry).

    Inputs: packed (PackedScene); points, dirs (FloatArray, (M, 3)), ``M >= 1``; cand
    (IntArray, (C,)), ascending; emitter (int), or -1; prior (IntArray, (S,)) or None:
    hits of earlier calls, which set the order in which the kernel tests the flat
    candidates (none: ascending index).
    Outputs: (hit (IntArray, (M,)), -1 for none; front (BoolArray, (M,)); key
    (FloatArray, (M,)), distance of the hit plus ``t_min`` for a back hit, inf for none).
    """
    m = points.shape[0]
    n_s = packed.kind.shape[0]
    counts = np.zeros(n_s + 1, dtype=np.int64)  # np.ndarray[int64, (S + 1,)]
    if prior is not None:
        counts[:n_s] = prior
    hit = np.full(m, -1, dtype=np.int64)  # np.ndarray[int64, (M,)]
    front = np.zeros(m, dtype=np.bool_)  # np.ndarray[bool, (M,)]
    key = np.zeros(m, dtype=np.float64)  # np.ndarray[float64, (M,)]
    pts = np.ascontiguousarray(points, dtype=np.float64)  # np.ndarray[float64, (M, 3)]
    trace_rays(
        pts, pts, _NO_DIRS, _NO_UNI, np.zeros((m, 2)),
        np.ascontiguousarray(dirs, dtype=np.float64),
        np.ascontiguousarray(cand, dtype=np.int64), emitter,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.inner, packed.hole_start, packed.hole_kind,
        packed.hole_vec, packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        counts, np.zeros(n_s, dtype=np.int64),
        hit, front, key, _NO_DIRS, np.zeros(2, dtype=np.int64),
    )  # fmt: skip
    return hit, front, key


def built_directions(packed: PackedScene, normals: FloatArray, uniforms: FloatArray) -> FloatArray:
    """Directions built by the production ``trace_rays`` (test entry).

    Inputs: packed (PackedScene); normals (FloatArray, (n, 3)), unit; uniforms
    (FloatArray, (n, 2)), in [0, 1).
    Outputs: FloatArray, (n, 3), to compare with ``cosine_directions``.
    Notes: casts the rays from the origin with no candidates.
    """
    n = normals.shape[0]
    n_s = packed.kind.shape[0]
    out = np.zeros((n, 3), dtype=np.float64)  # np.ndarray[float64, (n, 3)]
    trace_rays(
        np.zeros((n, 3)), np.ascontiguousarray(normals, dtype=np.float64), _NO_DIRS, _NO_UNI,
        np.ascontiguousarray(uniforms, dtype=np.float64), _NO_DIRS, _NO_INT, -1,
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.inner, packed.hole_start, packed.hole_kind,
        packed.hole_vec, packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        np.zeros(n_s + 1, dtype=np.int64), np.zeros(n_s, dtype=np.int64),
        _NO_INT, _NO_BOOL, _NO_FLOAT, out, np.zeros(2, dtype=np.int64),
    )  # fmt: skip
    return out


def cast_any(
    packed: PackedScene,
    points: FloatArray,
    dirs: FloatArray,
    cand: IntArray,
    emitter: int,
    corners: FloatArray = NO_CORNERS,
) -> BoolArray:
    """Escapes of every (point, direction) through the production ``visibility_facet``.

    Inputs: packed (PackedScene); points (FloatArray, (P, 3)); dirs (FloatArray,
    (D, 3)); cand (IntArray, (C,)); emitter (int); corners (FloatArray, (4, 3) or
    (0, 3)), for the pruning (default: none).
    Outputs: BoolArray, (P, D), True where the ray strikes nothing (every direction is
    tested: the horizon mask is all True).
    """
    n_p, n_d = points.shape[0], dirs.shape[0]
    escape = np.zeros((n_p, n_d), dtype=np.bool_)  # np.ndarray[bool, (P, D)]
    visibility_facet(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(dirs, dtype=np.float64), np.ones(n_d, dtype=np.bool_),
        np.ascontiguousarray(cand, dtype=np.int64), emitter,
        np.ascontiguousarray(corners, dtype=np.float64),
        packed.kind, packed.first, packed.vec, packed.hi, packed.lo, packed.sc,
        packed.self_hit, packed.hole_start, packed.hole_kind, packed.hole_vec,
        packed.hole_hi, packed.hole_lo, packed.hole_sc, packed.t_min,
        np.zeros(n_d, dtype=np.int64), escape, np.zeros(4, dtype=np.int64),
    )  # fmt: skip
    return escape
