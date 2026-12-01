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

Every function is pure: no I/O, no global mutable state.
"""

import math

import numpy as np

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
from .types import FloatArray, FluxHistory, OrbitCase

__all__ = [
    "ATMOSPHERE_HEIGHT_M",
    "DEFAULT_ALTITUDE_M",
    "MU_EARTH_M3_PER_S2",
    "R_EARTH_M",
    "R_SOURCE_M",
    "SZA_COEFFS",
    "attitude_matrix",
    "axis_aligned_rotations",
    "earth_cap",
    "earth_cap_samples",
    "earth_view_factor",
    "eclipse_fraction",
    "face_fluxes",
    "orbit_period_s",
    "random_rotations",
    "sun_directions",
    "sunlit_fraction",
]

SZA_COEFFS: tuple[float, float, float, float] = (1.3798e-3, -2.1793e-5, 6.0372e-8, 4.9115e-9)

_N_PHI: int = 100
_N_PSI: int = 144
_TIME_CHUNK: int = 120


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


def _earth_cap(altitude_m: float) -> tuple[FloatArray, FloatArray, FloatArray]:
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
    to ``earth_view_factor``. N = 100 x 144 elements.
    """
    return _earth_cap(altitude_m)


def earth_cap_samples(altitude_m: float, n_sub: int) -> tuple[FloatArray, FloatArray]:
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
    if n_sub < 1:
        raise ValueError("n_sub must be >= 1")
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
    """
    normals = np.atleast_2d(np.asarray(normals_lvlh, dtype=np.float64))  # (F, 3)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)  # np.ndarray[float64, (F, 1)]
    if np.any(lengths == 0.0):
        raise ValueError("every normal must be non-zero")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    unit_n = normals / lengths  # np.ndarray[float64, (F, 3)]
    env = orbit.env
    altitude = orbit.altitude_m
    beta = math.radians(orbit.beta_deg)
    t_s, period, sun, sunlit = sun_directions(orbit.beta_deg, altitude, n_steps)
    lit = sunlit_fraction(orbit.beta_deg, altitude, n_steps)  # np.ndarray[float64, (T,)]
    u = 2.0 * math.pi * t_s / period  # np.ndarray[float64, (T,)]
    cos_sub = math.cos(beta) * np.cos(u)  # np.ndarray[float64, (T,)]

    solar = env.solar_w_per_m2 * np.clip(sun @ unit_n.T, 0.0, None) * lit[:, None]
    if sun_weight is not None:
        solar = solar * np.asarray(sun_weight, dtype=np.float64).reshape(solar.shape)

    vf = np.array(
        [earth_view_factor(n, altitude) for n in unit_n], dtype=np.float64
    )  # np.ndarray[float64, (F,)]

    n_pt, dhat, base_w = _earth_cap(altitude)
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
    earth_ir = np.tile(env.olr_w_per_m2 * seen, (n_steps, 1))  # np.ndarray[float64, (T, F)]
    unit_alb = np.empty((n_steps, unit_n.shape[0]), dtype=np.float64)  # (T, F)
    for start in range(0, n_steps, _TIME_CHUNK):
        stop = min(n_steps, start + _TIME_CHUNK)
        lam = np.clip(n_pt @ sun[start:stop].T, 0.0, None)  # np.ndarray[float64, (N, t)]
        unit_alb[start:stop] = lam.T @ w

    albedo_u = np.full(n_steps, env.albedo, dtype=np.float64)  # np.ndarray[float64, (T,)]
    if sza_correction:
        sza_deg = np.degrees(np.arccos(np.clip(cos_sub, -1.0, 1.0)))
        albedo_u = albedo_u + _sza_correction(sza_deg)
    albedo = env.solar_w_per_m2 * albedo_u[:, None] * unit_alb

    return FluxHistory(
        t_s=t_s,
        period_s=period,
        sunlit=sunlit,
        solar_w_per_m2=solar,
        albedo_w_per_m2=albedo,
        earth_ir_w_per_m2=earth_ir,
    )
