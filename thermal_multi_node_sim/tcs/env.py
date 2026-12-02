"""Incident environmental flux on flat faces: direct solar, albedo and Earth infrared.

Ports the checked method of ``research/orbital_heating.md`` and its review
(``research/reviews/orbital_heating_review.md``) to the ``tcs.types`` interface. Orbit
geometry (period, eclipse, Earth view factor, Sun direction, attitudes) lives in
``tcs.orbit``; every public name of that module is re-exported here, so
``from tcs.env import orbit_period_s`` keeps working.

Non-obvious points:
- Frames and the Earth model are those of ``tcs.orbit``: LVLH +x ram, +z nadir; Earth IR
  and albedo come from a diffuse gray sphere of radius R_E + 30 km; umbra of radius R_E.
- Direct solar of each sample is weighted by ``sunlit_fraction``, the part of its interval
  outside the umbra: the direct solar of an eclipse-edge sample is weighted by the sunlit
  fraction of its interval, so the orbit-mean direct solar has no first-order error in
  ``1 / n_steps`` from the edge. ``FluxHistory.sunlit`` stays the boolean flag at the sample.
- Earth IR is the closed-form plate-to-sphere view factor times the outgoing longwave flux.
- Albedo is the Lambertian sum over a surface grid of the visible cap. Each grid weight is
  the differential view factor, rescaled per face so that the weights sum exactly to the
  closed-form view factor. The sub-satellite shortcut is not used: the review found it wrong
  by up to 66 percent on side faces at high beta.
- The optional solar-zenith-angle albedo correction (NASA/TM-2001-211221 section 4.2.1)
  adds ``c(SZA)`` to the albedo, evaluated at the sub-satellite SZA and held at ``c(90 deg)``
  on the night side, exactly as in the checked scoping script.
- Solar constant, albedo and outgoing longwave flux are inputs (``EnvParams``); the flux
  sets of a study are entered in ``study.json``, not in code.
- ``face_fluxes`` is built from three parts, so that a caller can reuse the expensive ones:
  ``face_view`` (per face set, altitude and Earth weights: unit normals, Earth view
  factors, the rescaled and weighted cap weights), ``face_units`` (per beta and step count:
  the clipped Sun cosines, the sunlit fractions, the Sun weights, the (cap x time) albedo
  product and the SZA term) and ``scale_fluxes`` (per flux set: the three scale factors,
  applied in the operation order of the single-call form, so that every element is
  bit-for-bit the same as one ``face_fluxes`` call).
- The (cap x time) albedo product skips the dark steps (``_live_steps``) and the faces
  without an Earth weight, but keeps every cap element: the matrix product blocks the
  cap index, so dropping elements would move the block bounds and the last bits. See
  ``_cap_product`` for when the compact form is used.
- ``earth_cap`` and ``earth_cap_samples`` are cached per altitude (and sub-sample count) in
  a small LRU; their arrays are read-only, because they are shared between callers.

Every function is pure: no I/O. The only module state is the cache of the Earth cap, which
holds deterministic values.
"""

import functools
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .orbit import (
    ATMOSPHERE_HEIGHT_M,
    DEFAULT_ALTITUDE_M,
    MU_EARTH_M3_PER_S2,
    R_EARTH_M,
    R_SOURCE_M,
    attitude_matrix,
    axis_aligned_rotations,
    earth_view_factor,
    eclipse_fraction,
    orbit_period_s,
    random_rotations,
    sun_directions,
    sunlit_fraction,
)
from .types import BoolArray, EnvParams, FloatArray, FluxHistory, OrbitCase

__all__ = [
    "ATMOSPHERE_HEIGHT_M",
    "DEFAULT_ALTITUDE_M",
    "MU_EARTH_M3_PER_S2",
    "R_EARTH_M",
    "R_SOURCE_M",
    "SZA_COEFFS",
    "FaceView",
    "FluxUnits",
    "attitude_matrix",
    "axis_aligned_rotations",
    "earth_cap",
    "earth_cap_samples",
    "earth_view_factor",
    "eclipse_fraction",
    "face_fluxes",
    "face_units",
    "face_view",
    "orbit_period_s",
    "random_rotations",
    "scale_fluxes",
    "sun_directions",
    "sunlit_fraction",
]

SZA_COEFFS: tuple[float, float, float, float] = (1.3798e-3, -2.1793e-5, 6.0372e-8, 4.9115e-9)

_N_PHI: int = 100
_N_PSI: int = 144
_TIME_CHUNK: int = 120
_LIVE_CHUNK: int = 32
_CAP_CACHE: int = 4
_DARK_MARGIN_RAD: float = 1.0e-6

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class FaceView:
    """Part of ``face_fluxes`` that depends on the faces, the altitude and the Earth weights.

    Fields: altitude_m (float), m; unit_n (FloatArray, (F, 3)): unit face normals in LVLH;
    w (FloatArray, (N, F)): differential view factors of the cap elements, rescaled per
    face to the closed-form view factor and multiplied by the Earth weights; seen
    (FloatArray, (F,)): Earth view factor of each face with the Earth weights; cols
    (IntArray, (C,)): faces with a non-zero weight for at least one cap element; w_c
    (FloatArray, (N, C)): ``w`` on ``cols``, C-contiguous (``w`` itself when every face
    has a weight).
    Notes: built by ``face_view``; does not depend on beta, steps or the flux set. A
    dropped column holds only exact zeros of ``w``; every cap row is kept (see
    ``_cap_product``).
    """

    altitude_m: float
    unit_n: FloatArray  # np.ndarray[float64, (F, 3)]
    w: FloatArray  # np.ndarray[float64, (N, F)]
    seen: FloatArray  # np.ndarray[float64, (F,)]
    cols: IntArray  # np.ndarray[int64, (C,)]
    w_c: FloatArray  # np.ndarray[float64, (N, C)]


@dataclass(frozen=True, slots=True, eq=False)
class FluxUnits:
    """Part of ``face_fluxes`` that depends on the faces, beta and the steps, not the flux set.

    Fields: t_s (FloatArray, (T,)), s from orbit noon; period_s (float), s; sunlit
    (BoolArray, (T,)): umbra flag at the sample; cos_sun (FloatArray, (T, F)):
    ``max(0, s . n)``; lit (FloatArray, (T,)): ``sunlit_fraction``; sun_weight
    (FloatArray, (T, F) | None); unit_alb (FloatArray, (T, F)): albedo flux per unit solar
    constant and unit albedo; sza_term (FloatArray, (T,)): ``c(SZA)``; seen (FloatArray,
    (F,)): Earth view factor with the Earth weights.
    Notes: built by ``face_units``; ``scale_fluxes`` applies one flux set to it.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    period_s: float
    sunlit: BoolArray  # np.ndarray[bool, (T,)]
    cos_sun: FloatArray  # np.ndarray[float64, (T, F)]
    lit: FloatArray  # np.ndarray[float64, (T,)]
    sun_weight: FloatArray | None  # np.ndarray[float64, (T, F)]
    unit_alb: FloatArray  # np.ndarray[float64, (T, F)]
    sza_term: FloatArray  # np.ndarray[float64, (T,)]
    seen: FloatArray  # np.ndarray[float64, (F,)]


def _sza_correction(sza_deg: FloatArray) -> FloatArray:
    """Return the TM-2001-211221 albedo correction term for a solar zenith angle.

    Inputs: sza_deg (FloatArray, (T,)), sub-satellite solar zenith angle in deg.
    Outputs: FloatArray (T,), additive albedo correction (0.31 at 90 deg).
    Notes: the angle is clipped to [0, 90] deg, so the value is held at c(90) on the night
    side, as in the scoping script.
    """
    z = np.clip(sza_deg, 0.0, 90.0)  # np.ndarray[float64, (T,)]
    c1, c2, c3, c4 = SZA_COEFFS
    out: FloatArray = c1 * z + c2 * z**2 + c3 * z**3 + c4 * z**4
    return out


def _read_only(*arrays: FloatArray) -> None:
    """Mark arrays read-only (they are shared through a cache).

    Inputs: arrays (FloatArray): any shapes. Outputs: None.
    """
    for a in arrays:
        a.setflags(write=False)


@functools.lru_cache(maxsize=_CAP_CACHE)
def _earth_cap(altitude_m: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cached ``_earth_cap_grid`` (one entry per altitude, read-only arrays).

    Inputs: altitude_m (float), m. Outputs: as ``_earth_cap_grid``.
    """
    out = _earth_cap_grid(altitude_m)
    _read_only(*out)
    return out


def _earth_cap_grid(altitude_m: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return a surface grid of the Earth cap visible from the satellite, in LVLH.

    Inputs: altitude_m (float), altitude in m.
    Outputs: tuple of
        n_pt (FloatArray, (N, 3)): unit outward sphere normal at each grid point.
        dhat (FloatArray, (N, 3)): unit direction satellite to point.
        base_w (FloatArray, (N,)): ``cos(theta_earth) dA / (pi d^2)``, to be multiplied
            by the plate cosine to give the differential view factor.
    Notes: midpoint grid in central angle phi (0 to acos(R_s / r)) and azimuth psi on the
    R_s = R_E + 30 km sphere, as in the scoping script. Sub-satellite direction is -z.
    """
    r_sat = R_EARTH_M + altitude_m
    phi_max = math.acos(R_SOURCE_M / r_sat)
    phi = (np.arange(_N_PHI) + 0.5) * phi_max / _N_PHI  # np.ndarray[float64, (P,)]
    psi = (np.arange(_N_PSI) + 0.5) * 2.0 * math.pi / _N_PSI  # np.ndarray[float64, (Q,)]
    phi_2d, psi_2d = np.meshgrid(phi, psi, indexing="ij")
    pp = phi_2d.ravel()  # np.ndarray[float64, (N,)]
    qq = psi_2d.ravel()  # np.ndarray[float64, (N,)]
    n_pt = np.stack(
        [np.sin(pp) * np.cos(qq), np.sin(pp) * np.sin(qq), -np.cos(pp)], axis=1
    )  # np.ndarray[float64, (N, 3)]
    sat = np.array([0.0, 0.0, -r_sat])  # np.ndarray[float64, (3,)]
    d = R_SOURCE_M * n_pt - sat  # np.ndarray[float64, (N, 3)]
    dist = np.linalg.norm(d, axis=1)  # np.ndarray[float64, (N,)]
    dhat = d / dist[:, None]  # np.ndarray[float64, (N, 3)]
    d_area = R_SOURCE_M**2 * np.sin(pp) * (phi_max / _N_PHI) * (2.0 * math.pi / _N_PSI)
    cos_src = np.clip(np.einsum("ij,ij->i", n_pt, -dhat), 0.0, None)
    base_w = cos_src * d_area / (math.pi * dist**2)  # np.ndarray[float64, (N,)]
    return n_pt, dhat, base_w


def earth_cap(altitude_m: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the Earth-cap grid ``face_fluxes`` integrates albedo and Earth infrared over.

    Inputs: altitude_m (float), altitude in m.
    Outputs: tuple of n_pt (FloatArray, (N, 3)), unit outward Earth normal of each element;
        dhat (FloatArray, (N, 3)), unit direction satellite to element in LVLH;
        base_w (FloatArray, (N,)), ``cos(theta_earth) dA / (pi d^2)``.
    Notes: the differential view factor of element i from a face of unit normal n is
    ``base_w_i max(0, dhat_i . n)``; ``face_fluxes`` rescales these per face so they sum
    to ``earth_view_factor``. N = 100 x 144 elements. Computed once per altitude (cached);
    the arrays are read-only and shared by every caller.
    """
    return _earth_cap(altitude_m)


def earth_cap_samples(altitude_m: float, n_sub: int) -> tuple[FloatArray, FloatArray]:
    """Return sub-element directions of the ``earth_cap`` grid and their area weights.

    Inputs: altitude_m (float), m; n_sub (int), >= 1: sub-samples per element along each
        grid coordinate.
    Outputs: tuple of dirs (FloatArray, (N, n_sub^2, 3)) and weights (FloatArray,
        (N, n_sub^2)), as ``_cap_samples_grid``.
    Notes: computed once per (altitude, n_sub) (a small LRU); the arrays are read-only and
    shared by every caller. Raises ValueError for n_sub < 1.
    """
    if n_sub < 1:
        raise ValueError("n_sub must be >= 1")
    return _cap_samples(altitude_m, n_sub)


@functools.lru_cache(maxsize=2)
def _cap_samples(altitude_m: float, n_sub: int) -> tuple[FloatArray, FloatArray]:
    """Cached ``_cap_samples_grid`` with read-only arrays.

    Inputs: altitude_m (float), m; n_sub (int), >= 1. Outputs: as ``_cap_samples_grid``.
    """
    out = _cap_samples_grid(altitude_m, n_sub)
    _read_only(*out)
    return out


def _cap_samples_grid(altitude_m: float, n_sub: int) -> tuple[FloatArray, FloatArray]:
    """Return sub-element directions of the ``earth_cap`` grid and their area weights.

    Inputs: altitude_m (float), m; n_sub (int), >= 1: sub-samples per element along each
        grid coordinate.
    Outputs: tuple of dirs (FloatArray, (N, n_sub^2, 3)), unit LVLH directions satellite
        to the sub-element midpoints; weights (FloatArray, (N, n_sub^2)), proportional to
        the sub-element area (``sin`` of its central angle), each row summing to 1.
    Notes: element order and grid are those of ``earth_cap``. Used to test sky-region
    membership of an element to a fraction: one ring of the grid spans about 3.3 deg of
    nadir angle near nadir, too coarse for a region edge tested at element centres.
    """
    r_sat = R_EARTH_M + altitude_m
    phi_max = math.acos(R_SOURCE_M / r_sat)
    d_phi = phi_max / _N_PHI
    d_psi = 2.0 * math.pi / _N_PSI
    sub = (np.arange(n_sub) + 0.5) / n_sub  # np.ndarray[float64, (n,)]
    phi = ((np.arange(_N_PHI)[:, None] + sub[None, :]) * d_phi).reshape(-1)  # (P n,)
    psi = ((np.arange(_N_PSI)[:, None] + sub[None, :]) * d_psi).reshape(-1)  # (Q n,)
    pp = np.broadcast_to(phi.reshape(_N_PHI, 1, n_sub, 1), (_N_PHI, _N_PSI, n_sub, n_sub))
    qq = np.broadcast_to(psi.reshape(1, _N_PSI, 1, n_sub), (_N_PHI, _N_PSI, n_sub, n_sub))
    pp = pp.reshape(_N_PHI * _N_PSI, n_sub * n_sub)  # np.ndarray[float64, (N, n^2)]
    qq = qq.reshape(_N_PHI * _N_PSI, n_sub * n_sub)  # np.ndarray[float64, (N, n^2)]
    pts = np.stack(
        [R_SOURCE_M * np.sin(pp) * np.cos(qq), R_SOURCE_M * np.sin(pp) * np.sin(qq),
         r_sat - R_SOURCE_M * np.cos(pp)],
        axis=2,
    )  # fmt: skip
    dirs = pts / np.linalg.norm(pts, axis=2, keepdims=True)  # np.ndarray[float64, (N, n^2, 3)]
    area = np.sin(pp)  # np.ndarray[float64, (N, n^2)]
    weights = area / np.sum(area, axis=1, keepdims=True)  # np.ndarray[float64, (N, n^2)]
    return dirs, weights


def face_fluxes(
    normals_lvlh: FloatArray,
    orbit: OrbitCase,
    n_steps: int,
    sza_correction: bool = True,
    sun_weight: FloatArray | None = None,
    earth_weight: FloatArray | None = None,
) -> FluxHistory:
    """Return incident direct solar, albedo and Earth IR flux on flat faces over one orbit.

    Inputs:
        normals_lvlh (FloatArray, (F, 3) or (3,)): outward face normals in LVLH (need not
            be unit). The face is treated as a one-sided flat plate.
        orbit (OrbitCase): beta, altitude and environment parameters.
        n_steps (int): number of time samples per orbit (>= 1).
        sza_correction (bool): if True (default, as in the notes' HOT/COLD tables) the
            albedo is ``env.albedo + c(SZA)`` with the TM-2001-211221 polynomial at the
            sub-satellite SZA; if False the albedo is ``env.albedo`` everywhere.
        sun_weight (FloatArray, (T, F) | None): optional factor in [0, 1] on the direct
            solar flux of each face at each time step (visibility toward the Sun and sky
            regions). None is a full hemisphere view.
        earth_weight (FloatArray, (N, F) | None): optional factor in [0, 1] per Earth-cap
            element of ``earth_cap`` and face (visibility toward the element and sky
            regions). None is a full view of the cap.
    Outputs: FluxHistory with t_s = k P / n_steps (k = 0 .. n_steps - 1, orbit noon at 0)
        and (T, F) incident flux arrays in W/m^2.
    Notes:
        Direct solar is ``S max(0, n . s) sun_weight f_k`` with ``f_k`` the
        ``sunlit_fraction`` of sample k (the part of ``[u_k - pi/n, u_k + pi/n]`` outside
        the cylindrical umbra of radius R_E); an eclipse-edge sample is weighted by its
        sunlit part. Earth IR is ``OLR * earth_view_factor`` (constant over the orbit),
        times ``sum_i w_i e_i / sum_i w_i`` when ``earth_weight`` e is given. Albedo is
        ``S a(u) sum_i w_i e_i max(0, n_i . s)`` over the visible-cap grid, where w_i are
        the differential view factors rescaled so that their sum equals the closed-form
        view factor of the face. Albedo is evaluated in eclipse too; the cap is then dark.
        With weights of exactly 1 every output is bit-for-bit the unweighted result (the
        Earth IR ratio is then exactly 1). Cost is dominated by an (N_cap x T) product
        evaluated in time chunks; about 10 faces and 360 steps run in a few tens of ms.
        The single call is ``scale_fluxes(face_units(face_view(...), ...), ...)``; callers
        that need many flux sets or betas of the same faces call the parts themselves.
    """
    view = face_view(normals_lvlh, orbit.altitude_m, earth_weight)
    units = face_units(view, orbit.beta_deg, n_steps, sun_weight)
    return scale_fluxes(units, orbit.env, sza_correction)


def face_view(
    normals_lvlh: FloatArray, altitude_m: float, earth_weight: FloatArray | None = None
) -> FaceView:
    """Return the part of ``face_fluxes`` that depends on the faces only (not beta or flux).

    Inputs: normals_lvlh (FloatArray, (F, 3) or (3,)): outward normals in LVLH, non-zero;
        altitude_m (float), m; earth_weight (FloatArray, (N, F) | None): as in
        ``face_fluxes``.
    Outputs: FaceView.
    Notes: raises ValueError for a zero normal. Runs ``earth_view_factor`` once per face
    and the (N x F) cap weight product once; the operation order is that of the single-call
    ``face_fluxes``, so the arrays are bit-for-bit those it uses.
    """
    normals = np.atleast_2d(np.asarray(normals_lvlh, dtype=np.float64))  # (F, 3)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)  # np.ndarray[float64, (F, 1)]
    if np.any(lengths == 0.0):
        raise ValueError("every normal must be non-zero")
    unit_n = normals / lengths  # np.ndarray[float64, (F, 3)]
    vf = np.array(
        [earth_view_factor(n, altitude_m) for n in unit_n], dtype=np.float64
    )  # np.ndarray[float64, (F,)]
    _, dhat, base_w = _earth_cap(altitude_m)
    w = base_w[:, None] * np.clip(dhat @ unit_n.T, 0.0, None)  # np.ndarray[float64, (N, F)]
    w_sum = w.sum(axis=0)  # np.ndarray[float64, (F,)]
    scale = np.where(w_sum > 0.0, vf / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    w = w * scale[None, :]
    seen = vf  # np.ndarray[float64, (F,)]
    if earth_weight is not None:
        full = w.sum(axis=0)  # np.ndarray[float64, (F,)]
        w = w * np.asarray(earth_weight, dtype=np.float64).reshape(w.shape)
        part = w.sum(axis=0)  # np.ndarray[float64, (F,)]
        seen = vf * np.where(full > 0.0, part / np.where(full > 0.0, full, 1.0), 0.0)
    cols = np.flatnonzero((w != 0.0).any(axis=0)).astype(np.int64)  # (C,)
    return FaceView(
        altitude_m=altitude_m,
        unit_n=unit_n,
        w=w,
        seen=seen,
        cols=cols,
        w_c=w if cols.size == w.shape[1] else np.ascontiguousarray(w[:, cols]),
    )


def _live_steps(sun: FloatArray, altitude_m: float) -> IntArray:
    """Time steps in which some element of the Earth cap may face the Sun.

    Inputs: sun (FloatArray, (T, 3)): unit Sun directions in LVLH; altitude_m (float), m.
    Outputs: IntArray, (L,): step indices, ascending.
    Notes: every cap normal is within ``phi_max = acos(R_s / r)`` of nadir (-z); a step
    whose Sun is more than ``90 deg + phi_max`` from nadir has ``n_i . s < 0`` for every
    element, so its cosines all clip to exact zeros. A margin of ``_DARK_MARGIN_RAD``
    keeps the edge steps in (the dot products there are about -1e-6, far beyond
    rounding). A kept step may still be dark; it then gives exact zeros from the product.
    """
    phi_max = math.acos(R_SOURCE_M / (R_EARTH_M + altitude_m))
    limit = math.cos(0.5 * math.pi + phi_max + _DARK_MARGIN_RAD)  # cos of the angle to nadir
    out: IntArray = np.flatnonzero(-sun[:, 2] > limit).astype(np.int64)
    return out


def _cap_product(view: FaceView, sun: FloatArray) -> FloatArray:
    """Albedo flux per unit solar constant and albedo: the (cap x time) product in chunks.

    Inputs: view (FaceView); sun (FloatArray, (T, 3)): unit Sun directions in LVLH.
    Outputs: FloatArray, (T, F): ``sum_i w_if max(0, n_i . s_t)``.
    Notes: the (N x t) cosine array is formed one chunk at a time and never stored
    whole; the clip to zero is an in-place ``np.maximum``, the operation
    ``np.clip(x, 0.0, None)`` performs. Two forms:
    - Compact (T even and at least 2 weighted faces): only the weighted face columns
      (``view.w_c``) and the steps of ``_live_steps`` enter ``lam.T @ w``, in chunks of
      an even number of steps (``_LIVE_CHUNK``, a block that fits the cache; an odd last
      chunk takes one dark step more). Every dropped output is an exact +0.0 (all
      factors are >= 0). Every cap row is kept, so each output element is summed over
      the same cap index in the same order as the full form: the matrix product blocks
      the cap index, and dropping rows would move the block bounds. On the single-thread
      OpenBLAS kernel used, an output row takes the same bits in any chunk of even size
      (a test checks this); the full form's chunks of ``_TIME_CHUNK`` are even when T is.
    - Full (otherwise): chunks of ``_TIME_CHUNK`` steps from step 0 over every column.
      A lone column (a matrix-vector product) and odd chunks change the bits of a row
      with the chunk layout, so they keep the layout of the single-call form.
    """
    n_steps = sun.shape[0]
    n_f = view.unit_n.shape[0]
    n_pt, _, _ = _earth_cap(view.altitude_m)
    unit_alb = np.zeros((n_steps, n_f), dtype=np.float64)  # np.ndarray[float64, (T, F)]
    if n_steps % 2 != 0 or view.cols.size < 2:
        for start in range(0, n_steps, _TIME_CHUNK):
            stop = min(n_steps, start + _TIME_CHUNK)
            lam = n_pt @ sun[start:stop].T  # np.ndarray[float64, (N, t)]
            np.maximum(lam, 0.0, out=lam)
            unit_alb[start:stop] = lam.T @ view.w
        return unit_alb
    live = _live_steps(sun, view.altitude_m)  # np.ndarray[int64, (L,)]
    if live.size % 2 != 0:
        dark = np.setdiff1d(np.arange(n_steps, dtype=np.int64), live)  # (T - L,)
        live = np.append(live, dark[:1])
    all_cols = view.cols.size == n_f
    for start in range(0, live.size, _LIVE_CHUNK):
        idx = live[start : start + _LIVE_CHUNK]  # np.ndarray[int64, (t,)]
        lam = n_pt @ sun[idx].T  # np.ndarray[float64, (N, t)]
        np.maximum(lam, 0.0, out=lam)
        part = lam.T @ view.w_c  # np.ndarray[float64, (t, C)]
        if all_cols:
            unit_alb[idx] = part
        else:
            unit_alb[np.ix_(idx, view.cols)] = part
    return unit_alb


def face_units(
    view: FaceView, beta_deg: float, n_steps: int, sun_weight: FloatArray | None = None
) -> FluxUnits:
    """Return the part of ``face_fluxes`` that depends on beta and the steps, not the flux set.

    Inputs: view (FaceView); beta_deg (float), deg; n_steps (int), >= 1; sun_weight
        (FloatArray, (T, F) | None): as in ``face_fluxes``.
    Outputs: FluxUnits.
    Notes: raises ValueError for n_steps < 1. Holds the one (cap x time) albedo product of
    the beta; the SZA term is computed whether or not a flux set later uses it.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    altitude = view.altitude_m
    beta = math.radians(beta_deg)
    t_s, period, sun, sunlit = sun_directions(beta_deg, altitude, n_steps)
    lit = sunlit_fraction(beta_deg, altitude, n_steps)  # np.ndarray[float64, (T,)]
    u = 2.0 * math.pi * t_s / period  # np.ndarray[float64, (T,)]
    cos_sub = math.cos(beta) * np.cos(u)  # np.ndarray[float64, (T,)]
    cos_sun = np.clip(sun @ view.unit_n.T, 0.0, None)  # np.ndarray[float64, (T, F)]
    sun_w: FloatArray | None = None
    if sun_weight is not None:
        sun_w = np.asarray(sun_weight, dtype=np.float64).reshape(cos_sun.shape)  # (T, F)
    sza_deg = np.degrees(np.arccos(np.clip(cos_sub, -1.0, 1.0)))  # (T,)
    return FluxUnits(
        t_s=t_s,
        period_s=period,
        sunlit=sunlit,
        cos_sun=cos_sun,
        lit=lit,
        sun_weight=sun_w,
        unit_alb=_cap_product(view, sun),
        sza_term=_sza_correction(sza_deg),
        seen=view.seen,
    )


def scale_fluxes(units: FluxUnits, env: EnvParams, sza_correction: bool) -> FluxHistory:
    """Apply one flux set to the unit part: the incident flux history of ``face_fluxes``.

    Inputs: units (FluxUnits); env (EnvParams): solar constant, albedo, OLR;
        sza_correction (bool): as in ``face_fluxes``.
    Outputs: FluxHistory, (T, F) arrays in W/m^2.
    Notes: elementwise only, in the operation order of the single-call form:
    ``((S cos) lit) sun_weight``, ``(S a(u)) unit_alb`` with ``a(u) = albedo + c(SZA)``,
    and ``OLR seen`` tiled over time. Each element is therefore bit-for-bit the
    ``face_fluxes`` value.
    """
    n_steps = units.t_s.shape[0]
    solar = env.solar_w_per_m2 * units.cos_sun * units.lit[:, None]  # (T, F)
    if units.sun_weight is not None:
        solar = solar * units.sun_weight
    earth_ir = np.tile(env.olr_w_per_m2 * units.seen, (n_steps, 1))  # (T, F)
    albedo_u = np.full(n_steps, env.albedo, dtype=np.float64)  # np.ndarray[float64, (T,)]
    if sza_correction:
        albedo_u = albedo_u + units.sza_term
    albedo = env.solar_w_per_m2 * albedo_u[:, None] * units.unit_alb  # (T, F)
    return FluxHistory(
        t_s=units.t_s,
        period_s=units.period_s,
        sunlit=units.sunlit,
        solar_w_per_m2=solar,
        albedo_w_per_m2=albedo,
        earth_ir_w_per_m2=earth_ir,
    )
