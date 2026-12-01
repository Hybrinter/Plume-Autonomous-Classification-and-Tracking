"""Monte Carlo view factors of a placed geometry, with reciprocity and closure.

Columns of every matrix here are all surfaces in input order followed by one escaped
column (index S). Rows of receive-only surfaces (near surfaces of an environment) are not
traced; they follow from reciprocity.

Classes
-------
TraceSettings
    Rays per emitting surface, seed, chunk size. The result does not depend on the chunk
    size: each surface draws from its own generator ``default_rng([seed, word(id)])``
    (word = first 8 bytes of SHA-256 of the id), all its starts and directions are drawn
    before casting, and chunks only split the casting.
TraceResult
    Ids, areas, raw and final matrices, back hits, closure diagnostics.

Functions
---------
trace
    Casts ``rays_per_surface`` diffuse rays from area-uniform starts (starts inside holes
    rejected) of every emitting surface and tallies the first hit: front side -> that
    surface, nothing -> escaped, back side -> a back hit for the (source, struck) pair,
    credited to nothing. Then calls ``close_view_factors``.
close_view_factors
    Reciprocity and closure of the raw matrix: (a) make ``G = A_i F_ij`` symmetric over
    the emitting block with the variance-weighted mean
    ``G_ij = (w_i A_i F_ij + w_j A_j F_ji) / (w_i + w_j)``, ``w_i = n_i / A_i`` (rays per
    unit area; all emitting surfaces cast the same number of rays, so ``w_i = 1 / A_i``
    and ``G_ij = (F_ij + F_ji) / (1 / A_i + 1 / A_j)``). This is the minimum-variance
    combination for small factors: the estimate from the larger surface has a variance
    in G larger by about the area ratio, and a plain average would let it move the small
    surface's factor by Monte Carlo noise. Pairs with both raw factors 0 stay 0.
    (b) Scale the near and escaped columns of each emitting row together so the row sums
    to 1. A row without near or escaped share, or whose emitting block
    already exceeds 1, is enclosed: its open share is set to zero and the emitting block
    is iterated (weighted symmetrise, normalise the enclosed rows) to 1e-12. Near rows from
    ``F_np = A_p F_pn / A_n`` with the near-near block zero and the rest escaped; a
    negative escaped share is clipped to zero and the row renormalised, the value before
    clipping is kept for rule G6.
"""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..types import BoolArray, FloatArray
from .raycast import build_scene, cast
from .sampling import cosine_directions, sample_starts
from .shapes import Surface, surface_area

IntArray = npt.NDArray[np.int64]

TRACE_VERSION: int = 2
_RECIP_TOL: float = 1e-12
_MAX_ITER: int = 10000


@dataclass(frozen=True, slots=True)
class TraceSettings:
    """Settings of one trace.

    Fields: rays_per_surface (int), >= 1; seed (int), >= 0; chunk_rays (int), rays cast
    per array operation (memory about 1 kB per ray and surface column), >= 1.
    """

    rays_per_surface: int
    seed: int
    chunk_rays: int = 8192


@dataclass(frozen=True, slots=True, eq=False)
class TraceResult:
    """View factors of one placed geometry.

    Fields:
        ids (tuple[str, ...]), surface ids in order; areas_m2 (FloatArray, (S,));
        receive_only (BoolArray, (S,)); raw, final (FloatArray, (S, S + 1)), last column
        escaped; back_hit_pairs (FloatArray, (S, S)), fraction of the rays of row i whose
        first hit is the back of surface j; back_hit (FloatArray, (S,)), row sums of that;
        worst_back_hit (IntArray, (S,)), index of the most struck back per source, -1 if
        none; near_escape_raw (FloatArray, (S,)), escaped share of a near row before
        clipping (NaN for emitting rows); largest_move_from_raw, row_sum_error,
        reciprocity_error (float); rays_per_surface, seed (int).
    Notes: ``raw`` rows of emitting surfaces are counts over rays (they sum to 1 minus
    the back-hit fraction); raw near rows are the reciprocity of the raw emitting rows.
    ``reciprocity_error`` is ``max |A_i F_ij - A_j F_ji| / max(A_i, A_j)`` over all pairs.
    """

    ids: tuple[str, ...]
    areas_m2: FloatArray  # np.ndarray[float64, (S,)]
    receive_only: BoolArray  # np.ndarray[bool, (S,)]
    raw: FloatArray  # np.ndarray[float64, (S, S + 1)]
    final: FloatArray  # np.ndarray[float64, (S, S + 1)]
    back_hit_pairs: FloatArray  # np.ndarray[float64, (S, S)]
    back_hit: FloatArray  # np.ndarray[float64, (S,)]
    worst_back_hit: IntArray  # np.ndarray[int64, (S,)]
    near_escape_raw: FloatArray  # np.ndarray[float64, (S,)]
    largest_move_from_raw: float
    row_sum_error: float
    reciprocity_error: float
    rays_per_surface: int
    seed: int


@dataclass(frozen=True, slots=True, eq=False)
class Closure:
    """Output of ``close_view_factors``.

    Fields: raw (FloatArray, (S, S + 1)) with near rows filled by reciprocity; final
    (FloatArray, (S, S + 1)); near_escape_raw (FloatArray, (S,)); largest_move_from_raw,
    row_sum_error, reciprocity_error (float).
    """

    raw: FloatArray  # np.ndarray[float64, (S, S + 1)]
    final: FloatArray  # np.ndarray[float64, (S, S + 1)]
    near_escape_raw: FloatArray  # np.ndarray[float64, (S,)]
    largest_move_from_raw: float
    row_sum_error: float
    reciprocity_error: float


def surface_seed_word(surface_id: str) -> int:
    """Return the 64-bit word that seeds the rays of a surface together with the seed.

    Inputs: surface_id (str).
    Outputs: int, first 8 bytes of SHA-256 of the UTF-8 id, big-endian.
    """
    return int.from_bytes(hashlib.sha256(surface_id.encode("utf-8")).digest()[:8], "big")


def _symmetrise(f_pp: FloatArray, a_p: FloatArray) -> FloatArray:
    """Return the variance-weighted reciprocal factors ``G_ij / A_i``.

    Inputs: f_pp (FloatArray, (P, P)); a_p (FloatArray, (P,)), m^2.
    Outputs: FloatArray, (P, P).
    Notes: ``G_ij = (w_i A_i F_ij + w_j A_j F_ji) / (w_i + w_j)`` with ``w_i = 1 / A_i``
    (equal rays per surface), i.e. ``G_ij = (F_ij + F_ji) / (1 / A_i + 1 / A_j)``.
    """
    inv = 1.0 / a_p  # np.ndarray[float64, (P,)]
    g = (f_pp + f_pp.T) / (inv[:, None] + inv[None, :])  # np.ndarray[float64, (P, P)]
    out: FloatArray = g / a_p[:, None]
    return out


def _near_rows(f_pn: FloatArray, a_p: FloatArray, a_n: FloatArray) -> FloatArray:
    """Rows of near surfaces toward emitting surfaces by reciprocity.

    Inputs: f_pn (FloatArray, (P, N)); a_p (FloatArray, (P,)); a_n (FloatArray, (N,)).
    Outputs: FloatArray, (N, P), ``A_p F_pn / A_n`` transposed.
    """
    out: FloatArray = (a_p[:, None] * f_pn).T / a_n[:, None]
    return out


def close_view_factors(raw: FloatArray, areas: FloatArray, receive_only: BoolArray) -> Closure:
    """Impose reciprocity and unit row sums on a raw traced matrix (see module notes).

    Inputs: raw (FloatArray, (S, S + 1)), emitting rows from ray counts, near rows
    ignored; areas (FloatArray, (S,)), m^2, positive; receive_only (BoolArray, (S,)).
    Outputs: Closure.
    Notes: does not raise for poor convergence; the residuals are returned for rule G6.
    """
    n_s = areas.shape[0]
    p = np.flatnonzero(~receive_only)  # np.ndarray[int64, (P,)]
    nn = np.flatnonzero(receive_only)  # np.ndarray[int64, (N,)]
    open_cols = np.concatenate([nn, [n_s]])  # np.ndarray[int64, (N + 1,)]
    a_p, a_n = areas[p], areas[nn]
    raw_full = raw.copy()  # np.ndarray[float64, (S, S + 1)]
    raw_near = _near_rows(raw[np.ix_(p, nn)], a_p, a_n)  # np.ndarray[float64, (N, P)]
    raw_full[nn] = 0.0
    raw_full[np.ix_(nn, p)] = raw_near
    raw_full[nn, n_s] = 1.0 - np.sum(raw_near, axis=1)

    f_pp = raw[np.ix_(p, p)].copy()  # np.ndarray[float64, (P, P)]
    f_open = raw[np.ix_(p, open_cols)].copy()  # np.ndarray[float64, (P, N + 1)]
    enclosed = np.zeros(p.size, dtype=np.bool_)  # np.ndarray[bool, (P,)]
    a_max = np.maximum(a_p[:, None], a_p[None, :])  # np.ndarray[float64, (P, P)]
    for _ in range(_MAX_ITER):
        f_pp = _symmetrise(f_pp, a_p)
        need = 1.0 - np.sum(f_pp, axis=1)  # np.ndarray[float64, (P,)]
        have = np.sum(f_open, axis=1)  # np.ndarray[float64, (P,)]
        enclosed |= (have <= 0.0) | (need < 0.0)
        f_open[enclosed] = 0.0
        if not bool(np.any(enclosed)):
            break
        sums = np.sum(f_pp, axis=1)  # np.ndarray[float64, (P,)]
        fix = enclosed & (sums > 0.0)  # np.ndarray[bool, (P,)]
        f_pp[fix] = f_pp[fix] / sums[fix, None]
        g = a_p[:, None] * f_pp  # np.ndarray[float64, (P, P)]
        if float(np.max(np.abs(g - g.T) / a_max)) <= _RECIP_TOL:
            break
    need = 1.0 - np.sum(f_pp, axis=1)
    have = np.sum(f_open, axis=1)
    scale = np.where(have > 0.0, need / np.where(have > 0.0, have, 1.0), 0.0)  # (P,)
    f_open = f_open * scale[:, None]

    final = np.zeros_like(raw)  # np.ndarray[float64, (S, S + 1)]
    final[np.ix_(p, p)] = f_pp
    final[np.ix_(p, open_cols)] = f_open
    near = _near_rows(f_open[:, :-1], a_p, a_n)  # np.ndarray[float64, (N, P)]
    near_esc = 1.0 - np.sum(near, axis=1)  # np.ndarray[float64, (N,)]
    neg = near_esc < 0.0  # np.ndarray[bool, (N,)]
    near[neg] = near[neg] / np.sum(near[neg], axis=1, keepdims=True)
    final[np.ix_(nn, p)] = near
    final[nn, n_s] = np.where(neg, 0.0, near_esc)
    near_escape_raw = np.full(n_s, math.nan)  # np.ndarray[float64, (S,)]
    near_escape_raw[nn] = near_esc

    g_all = areas[:, None] * final[:, :n_s]  # np.ndarray[float64, (S, S)]
    a_all = np.maximum(areas[:, None], areas[None, :])  # np.ndarray[float64, (S, S)]
    return Closure(
        raw=raw_full,
        final=final,
        near_escape_raw=near_escape_raw,
        largest_move_from_raw=float(np.max(np.abs(final - raw_full))),
        row_sum_error=float(np.max(np.abs(np.sum(final, axis=1) - 1.0))),
        reciprocity_error=float(np.max(np.abs(g_all - g_all.T) / a_all)),
    )


def trace(surfaces: tuple[Surface, ...], settings: TraceSettings) -> TraceResult:
    """Compute the view factors of a placed geometry by Monte Carlo ray casting.

    Inputs: surfaces (tuple[Surface, ...]), unique ids, positive areas; settings
    (TraceSettings).
    Outputs: TraceResult.
    Notes: raises ValueError for duplicate ids, a non-positive area, no emitting
    surface, or bad settings. A flat surface cannot strike itself; a cylinder of side IN
    can. Deterministic for a seed and independent of ``chunk_rays``.
    """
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
