"""Circular-orbit radiative environment for an LVLH-held ISS payload.

Frame: local-vertical local-horizontal (LVLH) unit vectors in the order
(zenith, ram, orbit-normal). The payload holds a fixed attitude in this
frame, which matches an ISS flying a torque-equilibrium attitude near LVLH.

Orbit angle theta is measured in the orbit plane from orbit noon (the point
closest to the Sun direction). With beta the angle between the Sun vector
and the orbit plane, the Sun direction in LVLH is
(cos(beta) cos(theta), -cos(beta) sin(theta), sin(beta)).

Shadow uses a cylindrical Earth shadow (no penumbra). Albedo uses the
sub-satellite solar zenith angle times the Earth view factor; this is the
usual first-order model and overpredicts albedo near the terminator.
Earth IR uses a uniform outgoing longwave radiation (OLR).

Contains:
  - OrbitEnvironment: altitude, beta angle, and environment constants.
  - sun_lvlh / in_eclipse / eclipse_fraction / period_s.
  - earth_view_factor: flat plate to sphere view factor (closed form).
  - IncidentFlux / incident_flux: solar, albedo, and Earth IR on one face.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from analysis.lib.constants import MEAN_EARTH_RADIUS_KM, MU_KM3_S2

EARTH_RADIUS_M: float = MEAN_EARTH_RADIUS_KM * 1.0e3
MU_M3_S2: float = MU_KM3_S2 * 1.0e9

Vec3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class OrbitEnvironment:
    """Orbit geometry and radiative environment for one design case.

    Attributes:
        altitude_m: Circular orbit altitude above the mean Earth radius, m.
        beta_rad: Solar beta angle, rad. Positive lights the +orbit-normal face.
        solar_constant_w_m2: Solar irradiance at 1 AU for this case, W/m^2.
        albedo: Earth Bond albedo, dimensionless.
        olr_w_m2: Earth outgoing longwave radiation, W/m^2.
    """

    altitude_m: float
    beta_rad: float
    solar_constant_w_m2: float
    albedo: float
    olr_w_m2: float

    @property
    def radius_m(self) -> float:
        """Return the geocentric orbit radius, m."""
        return EARTH_RADIUS_M + self.altitude_m

    @property
    def h_ratio(self) -> float:
        """Return orbit radius over Earth radius, dimensionless."""
        return self.radius_m / EARTH_RADIUS_M


def period_s(env: OrbitEnvironment) -> float:
    """Return the circular orbit period.

    Args:
        env: Orbit environment.

    Returns:
        Period, s.
    """
    return 2.0 * math.pi * math.sqrt(env.radius_m**3 / MU_M3_S2)


def sun_lvlh(env: OrbitEnvironment, theta_rad: float) -> Vec3:
    """Return the Sun unit vector in LVLH (zenith, ram, orbit-normal).

    Args:
        env: Orbit environment (beta angle).
        theta_rad: Orbit angle from orbit noon, rad.

    Returns:
        Unit Sun direction.
    """
    cb = math.cos(env.beta_rad)
    return (cb * math.cos(theta_rad), -cb * math.sin(theta_rad), math.sin(env.beta_rad))


def in_eclipse(env: OrbitEnvironment, theta_rad: float) -> bool:
    """Return True when the payload is inside the cylindrical Earth shadow.

    Args:
        env: Orbit environment.
        theta_rad: Orbit angle from orbit noon, rad.

    Returns:
        True in umbra, False in sunlight.
    """
    s_zen = sun_lvlh(env, theta_rad)[0]
    if s_zen >= 0.0:
        return False
    return env.radius_m * math.sqrt(max(0.0, 1.0 - s_zen * s_zen)) < EARTH_RADIUS_M


def eclipse_fraction(env: OrbitEnvironment) -> float:
    """Return the fraction of the orbit spent in the cylindrical shadow.

    Args:
        env: Orbit environment.

    Returns:
        Eclipse fraction in [0, 0.5).

    Notes:
        Closed form: f = acos(sqrt(h^2 + 2 R h) / (r cos(beta))) / pi when
        |beta| is below the critical beta asin(R / r), else zero.
    """
    beta_crit = math.asin(EARTH_RADIUS_M / env.radius_m)
    if abs(env.beta_rad) >= beta_crit:
        return 0.0
    h = env.altitude_m
    arg = math.sqrt(h * h + 2.0 * EARTH_RADIUS_M * h) / (env.radius_m * math.cos(env.beta_rad))
    return math.acos(min(1.0, arg)) / math.pi


def earth_view_factor(gamma_rad: float, h_ratio: float) -> float:
    """Return the view factor from a flat plate to a sphere.

    Args:
        gamma_rad: Angle between the plate normal and nadir, rad.
        h_ratio: Orbit radius over sphere radius, dimensionless (> 1).

    Returns:
        View factor, dimensionless in [0, 1].

    Notes:
        Full view when gamma <= acos(1/H): F = cos(gamma) / H^2. No view when
        gamma >= pi - acos(1/H). Between the two the plate sees part of the
        Earth disc and the closed-form partial-view expression applies; it
        is continuous with both limits.
    """
    hh = h_ratio
    full_lim = math.acos(1.0 / hh)
    if gamma_rad <= full_lim:
        return math.cos(gamma_rad) / (hh * hh)
    if gamma_rad >= math.pi - full_lim:
        return 0.0
    root = math.sqrt(hh * hh - 1.0)
    cg, sg = math.cos(gamma_rad), math.sin(gamma_rad)
    term1 = 0.5 - math.asin(min(1.0, root / (hh * sg))) / math.pi
    inner = max(0.0, 1.0 - hh * hh * cg * cg)
    term2 = (cg * math.acos(max(-1.0, min(1.0, -root * cg / sg))) - root * math.sqrt(inner)) / (
        math.pi * hh * hh
    )
    return max(0.0, term1 + term2)


@dataclass(frozen=True, slots=True)
class IncidentFlux:
    """Incident flux on one face before applying alpha or epsilon.

    Attributes:
        solar_w_m2: Direct solar flux on the face, W/m^2.
        albedo_w_m2: Earth-reflected solar flux on the face, W/m^2.
        earth_ir_w_m2: Earth longwave flux on the face, W/m^2.
    """

    solar_w_m2: float
    albedo_w_m2: float
    earth_ir_w_m2: float


def incident_flux(env: OrbitEnvironment, normal: Vec3, theta_rad: float) -> IncidentFlux:
    """Return the incident environmental flux on a face at one orbit angle.

    Args:
        env: Orbit environment.
        normal: Outward unit normal in LVLH (zenith, ram, orbit-normal).
        theta_rad: Orbit angle from orbit noon, rad.

    Returns:
        IncidentFlux on that face.

    Notes:
        The face is treated as having an unobstructed half-space view.
        Blockage and reflection from ISS structure are not modelled.
    """
    sun = sun_lvlh(env, theta_rad)
    dark = in_eclipse(env, theta_rad)
    cos_sun = sum(a * b for a, b in zip(sun, normal, strict=True))
    solar = 0.0 if dark else env.solar_constant_w_m2 * max(0.0, cos_sun)
    gamma = math.acos(max(-1.0, min(1.0, -normal[0])))
    f_earth = earth_view_factor(gamma, env.h_ratio)
    cos_zeta = max(0.0, sun[0])
    albedo = env.solar_constant_w_m2 * env.albedo * cos_zeta * f_earth
    return IncidentFlux(solar, albedo, env.olr_w_m2 * f_earth)
