"""Orbit, eclipse, attitude and incident environmental flux on flat faces.

Ports the checked method of ``research/orbital_heating.md`` and its review
(``research/reviews/orbital_heating_review.md``) to the ``tcs.types`` interface.

Non-obvious points:
- Frames follow ``tcs.types``: LVLH +x ram, +z nadir, +y = -(r x v). In the orbit basis of
  the notes (zenith, ram, orbit normal) the Sun is ``(cb cos u, -cb sin u, sb)``; in LVLH it
  is ``s = (-cb sin u, -sb, -cb cos u)``, with ``u`` the orbit angle from orbit noon. So a
  positive beta puts the Sun on -y LVLH (port in +XVV).
- The Earth is a diffuse gray sphere of radius R_E + 30 km for Earth IR and albedo (the TM
  "top of atmosphere" level). The umbra is a cylinder of the solid-Earth radius R_E.
  Penumbra is ignored.
- Earth IR is the closed-form plate-to-sphere view factor times the outgoing longwave flux.
- Albedo is the Lambertian sum over a surface grid of the visible cap. Each grid weight is
  the differential view factor, rescaled per face so that the weights sum exactly to the
  closed-form view factor. The sub-satellite shortcut is not used: the review found it wrong
  by up to 66 percent on side faces at high beta.
- The optional solar-zenith-angle albedo correction (NASA/TM-2001-211221 section 4.2.1)
  adds ``c(SZA)`` to the albedo, evaluated at the sub-satellite SZA and held at ``c(90 deg)``
  on the night side, exactly as in the checked scoping script.
- ``ENV_HOT`` and ``ENV_COLD`` are the notes' "envelope" sets (each component at its own
  extreme, not physically paired). The physically paired TM sets are in ``ENV_SETS``.

Every function is pure: no I/O, no global mutable state; random rotations use a local
seeded generator.
"""

import itertools
import math
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from .types import Attitude, BoolArray, EnvParams, FloatArray, FluxHistory, OrbitCase

R_EARTH_M: float = 6378.14e3
MU_EARTH_M3_PER_S2: float = 3.986004418e14
ATMOSPHERE_HEIGHT_M: float = 30.0e3
R_SOURCE_M: float = R_EARTH_M + ATMOSPHERE_HEIGHT_M
DEFAULT_ALTITUDE_M: float = 410.0e3

SZA_COEFFS: tuple[float, float, float, float] = (1.3798e-3, -2.1793e-5, 6.0372e-8, 4.9115e-9)

S_HOT_W_PER_M2: float = 1414.0
S_NOMINAL_W_PER_M2: float = 1367.0
S_COLD_W_PER_M2: float = 1322.0

_N_PHI: int = 100
_N_PSI: int = 144
_TIME_CHUNK: int = 120

ENV_HOT = EnvParams("HOT", S_HOT_W_PER_M2, 0.31, 274.0)
ENV_NOMINAL = EnvParams("NOMINAL", S_NOMINAL_W_PER_M2, 0.22, 234.0)
ENV_COLD = EnvParams("COLD", S_COLD_W_PER_M2, 0.16, 200.0)

_PAIRS_COLD: tuple[tuple[str, tuple[tuple[str, float, float], ...]], ...] = (
    ("16s", (("minAlb", 0.06, 273.0), ("comb", 0.15, 213.0), ("minOLR", 0.40, 151.0))),
    ("128s", (("minAlb", 0.06, 273.0), ("comb", 0.15, 213.0), ("minOLR", 0.38, 155.0))),
    ("896s", (("minAlb", 0.08, 262.0), ("comb", 0.17, 217.0), ("minOLR", 0.34, 163.0))),
    ("30min", (("minAlb", 0.12, 246.0), ("comb", 0.18, 217.0), ("minOLR", 0.27, 176.0))),
    ("90min", (("minAlb", 0.16, 239.0), ("comb", 0.19, 218.0), ("minOLR", 0.30, 200.0))),
    ("6hr", (("minAlb", 0.18, 238.0), ("comb", 0.19, 221.0), ("minOLR", 0.31, 207.0))),
    ("24hr", (("minAlb", 0.19, 233.0), ("comb", 0.20, 223.0), ("minOLR", 0.25, 210.0))),
)
_PAIRS_HOT: tuple[tuple[str, tuple[tuple[str, float, float], ...]], ...] = (
    ("16s", (("maxAlb", 0.48, 180.0), ("comb", 0.31, 267.0), ("maxOLR", 0.21, 332.0))),
    ("128s", (("maxAlb", 0.47, 180.0), ("comb", 0.30, 265.0), ("maxOLR", 0.22, 331.0))),
    ("896s", (("maxAlb", 0.36, 192.0), ("comb", 0.28, 258.0), ("maxOLR", 0.22, 297.0))),
    ("30min", (("maxAlb", 0.34, 205.0), ("comb", 0.28, 261.0), ("maxOLR", 0.21, 282.0))),
    ("90min", (("maxAlb", 0.31, 204.0), ("comb", 0.26, 257.0), ("maxOLR", 0.22, 274.0))),
    ("6hr", (("maxAlb", 0.31, 212.0), ("comb", 0.24, 248.0), ("maxOLR", 0.21, 249.0))),
    ("24hr", (("maxAlb", 0.28, 224.0), ("comb", 0.24, 247.0), ("maxOLR", 0.21, 245.0))),
)


def _build_env_sets() -> Mapping[str, EnvParams]:
    """Build the read-only mapping of every named environment parameter set.

    Outputs: Mapping[str, EnvParams], keyed by name.
    Notes:
        Keys "HOT", "NOMINAL", "COLD" hold the three module-level sets. The paired sets of
        NASA/TM-2001-211221 Table 4.2.3-2 (medium inclination, albedo at SZA 0, referenced
        to R_E + 30 km) use the identifiers of the scoping script: ``COLD_<avg>_<pair>`` and
        ``HOT_<avg>_<pair>`` with ``<avg>`` in 16s, 128s, 896s, 30min, 90min, 6hr, 24hr and
        ``<pair>`` in minAlb / comb / minOLR (cold) or maxAlb / comb / maxOLR (hot). Cold
        pairs carry the cold solar constant 1322 W/m^2, hot pairs 1414 W/m^2. "MEAN" holds
        the TM mean 0.22 / 234 W/m^2 with the median solar constant.
        Digits the review flagged as uncertain (OCR text layer only, no clean copy): the
        albedo of every cold minOLR pair (0.34 at 896s, 0.27 at 30min, 0.30 at 90min, 0.31 at
        6hr, 0.25 at 24hr; non-monotonic, 0.27/0.30/0.31 may be 0.21/0.20/0.21 or 0.37), the
        row assignment of the whole HOT table (assigned by order), and the third digit of
        the OLR values in general (for example 239 against 238). The review estimates the
        effect on results at about 1 K.
    """
    sets: dict[str, EnvParams] = {
        "HOT": ENV_HOT,
        "NOMINAL": ENV_NOMINAL,
        "COLD": ENV_COLD,
        "MEAN": EnvParams("MEAN", S_NOMINAL_W_PER_M2, 0.22, 234.0),
    }
    for prefix, solar, table in (
        ("COLD", S_COLD_W_PER_M2, _PAIRS_COLD),
        ("HOT", S_HOT_W_PER_M2, _PAIRS_HOT),
    ):
        for avg, pairs in table:
            for pair, albedo, olr in pairs:
                key = f"{prefix}_{avg}_{pair}"
                sets[key] = EnvParams(key, solar, albedo, olr)
    return MappingProxyType(sets)


ENV_SETS: Mapping[str, EnvParams] = _build_env_sets()


def orbit_period_s(altitude_m: float) -> float:
    """Return the period of a circular orbit.

    Inputs: altitude_m (float), altitude above the R_EARTH_M sphere, m.
    Outputs: float, period in s (5566 s at 410 km).
    """
    radius = R_EARTH_M + altitude_m
    return 2.0 * math.pi * math.sqrt(radius**3 / MU_EARTH_M3_PER_S2)


def eclipse_fraction(beta_deg: float, altitude_m: float) -> float:
    """Return the fraction of a circular orbit spent in the cylindrical umbra.

    Inputs: beta_deg (float), solar beta angle in deg; altitude_m (float), altitude in m.
    Outputs: float, eclipse fraction in [0, 0.5).
    Notes: ``f = acos(sqrt(h (h + 2 R)) / ((R + h) cos beta)) / pi`` with the solid-Earth
    radius R, and 0 when the argument is at least 1 (full sun above
    ``asin(R / (R + h))``, 69.98 deg at 410 km). Symmetric in the sign of beta.
    """
    radius = R_EARTH_M + altitude_m
    cos_beta = math.cos(math.radians(beta_deg))
    if cos_beta <= 0.0:
        return 0.0
    arg = math.sqrt(altitude_m * (altitude_m + 2.0 * R_EARTH_M)) / (radius * cos_beta)
    if arg >= 1.0:
        return 0.0
    return math.acos(arg) / math.pi


def earth_view_factor(normal_lvlh: FloatArray, altitude_m: float) -> float:
    """Return the view factor from a flat one-sided plate to the Earth sphere.

    Inputs:
        normal_lvlh (FloatArray, (3,)): plate outward normal in LVLH; need not be unit.
        altitude_m (float): circular orbit altitude in m.
    Outputs: float, view factor in [0, 1).
    Notes:
        Closed form for a differential plate facing a sphere of radius R_s = R_E + 30 km.
        With H = (R_E + h) / R_s, rho = asin(1 / H) and gamma = angle between the normal and
        nadir (+z LVLH): F = cos(gamma) / H^2 for gamma <= 90 deg - rho (whole disk in
        view); F = 0 for gamma >= 90 deg + rho; in between (part of the disk behind the
        plate horizon) F = 1/2 - asin(x / (H sin gamma)) / pi + (cos(gamma)
        acos(-x cot gamma) - x sqrt(1 - H^2 cos^2 gamma)) / (pi H^2) with x = sqrt(H^2 - 1).
        Values at 410 km: 0.8912 nadir, 0.2939 side, 0 zenith. A plate keeps some Earth view
        until its normal is within rho (19.3 deg) of zenith.
    """
    n = np.asarray(normal_lvlh, dtype=np.float64)  # np.ndarray[float64, (3,)]
    norm = float(np.linalg.norm(n))
    if norm == 0.0:
        raise ValueError("normal_lvlh must be non-zero")
    gamma = math.acos(max(-1.0, min(1.0, float(n[2]) / norm)))
    h_ratio = (R_EARTH_M + altitude_m) / R_SOURCE_M
    rho = math.asin(1.0 / h_ratio)
    if gamma <= 0.5 * math.pi - rho:
        return math.cos(gamma) / h_ratio**2
    if gamma >= 0.5 * math.pi + rho:
        return 0.0
    x = math.sqrt(h_ratio**2 - 1.0)
    sin_g = math.sin(gamma)
    cos_g = math.cos(gamma)
    term1 = 0.5 - math.asin(min(1.0, x / (h_ratio * sin_g))) / math.pi
    acos_arg = max(-1.0, min(1.0, -x * cos_g / sin_g))
    root = math.sqrt(max(0.0, 1.0 - h_ratio**2 * cos_g**2))
    term2 = (cos_g * math.acos(acos_arg) - x * root) / (math.pi * h_ratio**2)
    return max(0.0, term1 + term2)


def _yaw_about_nadir(angle_deg: float) -> FloatArray:
    """Return the rotation by an angle about the LVLH +z (nadir) axis.

    Inputs: angle_deg (float), right-handed rotation angle about +z in deg.
    Outputs: FloatArray (3, 3), rotation matrix. Entries are rounded to exact integers when
        the angle is a multiple of 90 deg.
    """
    a = math.radians(angle_deg)
    c = round(math.cos(a), 12)
    s = round(math.sin(a), 12)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )  # np.ndarray[float64, (3, 3)]


def attitude_matrix(attitude: Attitude) -> FloatArray:
    """Return the body-to-LVLH rotation for a named station attitude.

    Inputs: attitude (Attitude).
    Outputs: FloatArray (3, 3), ``r_body_to_lvlh`` with ``n_lvlh = r @ n_body``.
    Notes:
        All four keep body +z on nadir; the others are yaws about the nadir axis.
        - XVV_POS: identity. Body +x (stowed lens) on ram, starboard kickplate (+y) on +y.
        - XVV_NEG: 180 deg yaw. Backstop (-x) on ram; starboard kickplate on -y (the
          sunlit side at positive beta).
        - YVV_POS: -90 deg about +z (body +y on velocity). Starboard kickplate (+y) on ram,
          port kickplate on wake, lens (+x) on -y LVLH (+orbit normal), backstop on +y.
        - YVV_NEG: +90 deg about +z (body -y on velocity). Port kickplate (-y) on ram,
          starboard kickplate on wake, lens on +y LVLH, backstop on -y (+orbit normal).
        Which YVV sign the station flies at a given beta sign is OPEN in the notes.
    """
    if attitude is Attitude.XVV_POS:
        return np.eye(3, dtype=np.float64)
    if attitude is Attitude.XVV_NEG:
        return _yaw_about_nadir(180.0)
    if attitude is Attitude.YVV_POS:
        return _yaw_about_nadir(-90.0)
    return _yaw_about_nadir(90.0)


def axis_aligned_rotations() -> FloatArray:
    """Return the 24 proper rotations that map coordinate axes onto coordinate axes.

    Outputs: FloatArray (24, 3, 3), signed permutation matrices with determinant +1.
    Notes: order is deterministic (permutations, then sign patterns, in itertools order);
    the identity is first.
    """
    mats: list[FloatArray] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3), dtype=np.float64)  # np.ndarray[float64, (3, 3)]
            for col, row in enumerate(perm):
                m[row, col] = signs[col]
            if np.linalg.det(m) > 0.0:
                mats.append(m)
    return np.stack(mats)  # np.ndarray[float64, (24, 3, 3)]


def random_rotations(n: int, seed: int) -> FloatArray:
    """Return rotations drawn uniformly on SO(3).

    Inputs: n (int), number of rotations (>= 0); seed (int), generator seed.
    Outputs: FloatArray (n, 3, 3), proper rotation matrices.
    Notes: unit quaternions from normalized 4-D Gaussian samples (uniform on S^3, hence
    Haar-uniform on SO(3)) from ``numpy.random.default_rng(seed)``. Same seed, same output.
    """
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))  # np.ndarray[float64, (n, 4)]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    a, b, c, d = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((n, 3, 3), dtype=np.float64)  # np.ndarray[float64, (n, 3, 3)]
    r[:, 0, 0] = a * a + b * b - c * c - d * d
    r[:, 0, 1] = 2.0 * (b * c - a * d)
    r[:, 0, 2] = 2.0 * (b * d + a * c)
    r[:, 1, 0] = 2.0 * (b * c + a * d)
    r[:, 1, 1] = a * a - b * b + c * c - d * d
    r[:, 1, 2] = 2.0 * (c * d - a * b)
    r[:, 2, 0] = 2.0 * (b * d - a * c)
    r[:, 2, 1] = 2.0 * (c * d + a * b)
    r[:, 2, 2] = a * a - b * b - c * c + d * d
    return r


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


def _sun_lvlh(u_rad: FloatArray, beta_rad: float) -> FloatArray:
    """Return the Sun unit vector in LVLH at each orbit angle.

    Inputs: u_rad (FloatArray, (T,)), orbit angle from orbit noon in rad, positive with
        motion; beta_rad (float), beta angle in rad.
    Outputs: FloatArray (T, 3), ``(-cb sin u, -sb, -cb cos u)``.
    """
    cb = math.cos(beta_rad)
    sb = math.sin(beta_rad)
    return np.stack(
        [-cb * np.sin(u_rad), np.full_like(u_rad, -sb), -cb * np.cos(u_rad)], axis=1
    )  # np.ndarray[float64, (T, 3)]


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


def sun_directions(
    beta_deg: float, altitude_m: float, n_steps: int
) -> tuple[FloatArray, float, FloatArray, BoolArray]:
    """Return the time grid, the Sun direction in LVLH and the sunlit flag over one orbit.

    Inputs: beta_deg (float), beta angle in deg; altitude_m (float), m; n_steps (int), >= 1.
    Outputs: tuple of t_s (FloatArray, (T,)), from orbit noon, ``k P / n_steps``;
        period_s (float); sun (FloatArray, (T, 3)), unit Sun vector in LVLH;
        sunlit (BoolArray, (T,)), outside the cylindrical umbra of radius R_E.
    Notes: exactly the grid, Sun vector and umbra test ``face_fluxes`` uses.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    beta = math.radians(beta_deg)
    period = orbit_period_s(altitude_m)
    t_s = np.arange(n_steps, dtype=np.float64) * period / n_steps  # np.ndarray[float64, (T,)]
    u = 2.0 * math.pi * t_s / period  # np.ndarray[float64, (T,)]
    sun = _sun_lvlh(u, beta)  # np.ndarray[float64, (T, 3)]
    cos_sub = math.cos(beta) * np.cos(u)  # np.ndarray[float64, (T,)]
    perp = (R_EARTH_M + altitude_m) * np.sqrt(np.clip(1.0 - cos_sub**2, 0.0, None))
    sunlit = ~((cos_sub < 0.0) & (perp < R_EARTH_M))  # np.ndarray[bool, (T,)]
    return t_s, period, sun, sunlit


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
        Direct solar is ``S max(0, n . s) sun_weight`` outside the cylindrical umbra of
        radius R_E. Earth IR is ``OLR * earth_view_factor`` (constant over the orbit),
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
    u = 2.0 * math.pi * t_s / period  # np.ndarray[float64, (T,)]
    cos_sub = math.cos(beta) * np.cos(u)  # np.ndarray[float64, (T,)]

    solar = env.solar_w_per_m2 * np.clip(sun @ unit_n.T, 0.0, None) * sunlit[:, None]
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
