"""Orbit geometry: period, eclipse, Earth view factor, Sun direction and attitudes.

Ports the checked method of ``research/orbital_heating.md`` and its review
(``research/reviews/orbital_heating_review.md``) to the ``tcs.types`` interface. The flux
integration that uses these pieces is ``tcs.env``, which re-exports every public name here.

Non-obvious points:
- Frames follow ``tcs.types``: LVLH +x ram, +z nadir, +y = -(r x v). In the orbit basis of
  the notes (zenith, ram, orbit normal) the Sun is ``(cb cos u, -cb sin u, sb)``; in LVLH it
  is ``s = (-cb sin u, -sb, -cb cos u)``, with ``u`` the orbit angle from orbit noon. So a
  positive beta puts the Sun on -y LVLH (port in +XVV).
- The Earth is a diffuse gray sphere of radius R_E + 30 km for Earth IR and albedo (the TM
  "top of atmosphere" level). The umbra is a cylinder of the solid-Earth radius R_E.
  Penumbra is ignored.
- ``sun_directions`` gives the boolean umbra flag at each sample; ``sunlit_fraction`` gives
  the part of each sample interval ``[u_k - pi/n, u_k + pi/n]`` outside the umbra arc
  ``pi +- pi eclipse_fraction`` in closed form. Direct solar uses the fraction, so the
  eclipse edge of an edge sample is weighted by its sunlit part, not rounded to a sample;
  the plain mean of the fractions is exactly ``1 - eclipse_fraction``.
- Earth IR uses the closed-form plate-to-sphere view factor ``earth_view_factor``.

Every function is pure: no I/O, no global mutable state; random rotations use a local
seeded generator.
"""

import itertools
import math

import numpy as np

from .types import Attitude, BoolArray, FloatArray

R_EARTH_M: float = 6378.14e3
MU_EARTH_M3_PER_S2: float = 3.986004418e14
ATMOSPHERE_HEIGHT_M: float = 30.0e3
R_SOURCE_M: float = R_EARTH_M + ATMOSPHERE_HEIGHT_M
DEFAULT_ALTITUDE_M: float = 410.0e3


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


def sun_directions(
    beta_deg: float, altitude_m: float, n_steps: int
) -> tuple[FloatArray, float, FloatArray, BoolArray]:
    """Return the time grid, the Sun direction in LVLH and the sunlit flag over one orbit.

    Inputs: beta_deg (float), beta angle in deg; altitude_m (float), m; n_steps (int), >= 1.
    Outputs: tuple of t_s (FloatArray, (T,)), from orbit noon, ``k P / n_steps``;
        period_s (float); sun (FloatArray, (T, 3)), unit Sun vector in LVLH;
        sunlit (BoolArray, (T,)), outside the cylindrical umbra of radius R_E.
    Notes: exactly the grid and Sun vector ``face_fluxes`` uses. The boolean umbra test
    (eclipse where ``cos(beta) cos(u) < 0`` and the distance from the Sun line through the
    Earth centre is below R_E) is the flag of ``FluxHistory.sunlit``; the direct solar of
    ``face_fluxes`` is weighted by ``sunlit_fraction`` instead.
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


def sunlit_fraction(beta_deg: float, altitude_m: float, n_steps: int) -> FloatArray:
    """Return the fraction of each sample interval that lies outside the cylindrical umbra.

    Inputs: beta_deg (float), beta angle in deg; altitude_m (float), m; n_steps (int), >= 1.
    Outputs: FloatArray (T,), values in [0, 1], on the grid of ``sun_directions``.
    Notes:
        Sample k at orbit angle ``u_k = 2 pi k / n`` stands for the interval
        ``[u_k - pi/n, u_k + pi/n]`` (loads are interpolated linearly and periodically, so the
        orbit mean is the plain sample mean). The umbra is the arc ``[pi - a, pi + a]`` with
        ``a = pi eclipse_fraction``; this is the set where the boolean test of
        ``sun_directions`` holds, since ``cos(beta)^2 cos(u)^2 > h (h + 2 R) / (R + h)^2``
        with ``cos u < 0`` is ``|u - pi| < acos(sqrt(h (h + 2 R)) / ((R + h) cos beta))``.
        The value is ``1 - overlap / (2 pi / n)``, the overlap summed over the arc and its
        copies shifted by +-2 pi (the interval of sample 0 wraps through 0). An interval
        wholly inside the arc gives exactly 0 and one without overlap exactly 1, so only
        the samples whose interval holds an arc end differ from the boolean flag. The
        intervals tile the orbit, so the mean is ``1 - eclipse_fraction`` to rounding. No
        eclipse gives all ones.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    out = np.ones(n_steps, dtype=np.float64)  # np.ndarray[float64, (T,)]
    half = math.pi * eclipse_fraction(beta_deg, altitude_m)
    if half <= 0.0:
        return out
    width = 2.0 * math.pi / n_steps
    u = np.arange(n_steps, dtype=np.float64) * width  # np.ndarray[float64, (T,)]
    lo = u - 0.5 * width  # np.ndarray[float64, (T,)]
    hi = u + 0.5 * width  # np.ndarray[float64, (T,)]
    overlap = np.zeros(n_steps, dtype=np.float64)  # np.ndarray[float64, (T,)]
    inside = np.zeros(n_steps, dtype=np.bool_)  # np.ndarray[bool, (T,)]
    for shift in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
        arc_lo = math.pi - half + shift
        arc_hi = math.pi + half + shift
        overlap += np.clip(np.minimum(hi, arc_hi) - np.maximum(lo, arc_lo), 0.0, None)
        inside |= (lo >= arc_lo) & (hi <= arc_hi)
    out = np.clip(1.0 - overlap / width, 0.0, 1.0)
    out[inside] = 0.0
    return out
