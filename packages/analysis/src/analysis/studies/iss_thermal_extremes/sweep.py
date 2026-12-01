"""Worst-case search, radiator sizing, cooldown, and heater sizing.

The worst hot case is the beta angle on BETA_GRID_RAD with the highest
electronics peak; the worst cold case is the beta angle with the lowest
electronics minimum. Which beta is worst depends on the radiator face, so
the study searches the grid instead of fixing one beta.

Radiator sizing bisects on area and relies on the hot-case peak falling
monotonically as the radiator grows. The smallest area that meets the
operating maximum is the hot-driven radiator size; any larger radiator
makes the cold case worse.

Cold-unpowered is judged two ways, because an unpowered periodic orbit
always settles at the environment sink temperature:
  - cooldown: time from a powered orbit in the cold environment to the
    survival minimum after power is lost (shortest over the beta grid);
  - heater: the survival heater rating that holds the survival minimum
    indefinitely with the cold-case power schedule.

Contains:
  - WorstCase: worst orbit and its beta angle.
  - worst_hot / worst_cold: beta-grid search.
  - worst_cooldown_s: shortest time to survival minimum after power loss.
  - cooldown_start: unpowered cold case plus its powered start state.
  - min_hot_radiator_m2: smallest radiator meeting the hot limit.
  - RadiatorTrade / radiator_trade: hot size, cooldown, heater per coating.
  - required_heater_w: survival heater rating by bisection.
  - area_sweep: hot peak and cooldown time vs radiator area.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from analysis.studies.iss_thermal_extremes.assumptions import (
    BETA_GRID_RAD,
    PayloadSpec,
    build_model,
    cold_case,
    hot_case,
    with_radiator,
)
from analysis.studies.iss_thermal_extremes.coatings import Coating
from analysis.studies.iss_thermal_extremes.model import (
    DesignCase,
    OrbitHistory,
    cooldown_time_s,
    simulate_orbit,
)

SWEEP_DT_S: float = 30.0


@dataclass(slots=True)
class WorstCase:
    """Worst orbit found on the beta grid.

    Attributes:
        beta_rad: Beta angle of the worst orbit, rad.
        orbit: The worst orbit.
    """

    beta_rad: float
    orbit: OrbitHistory


def worst_hot(spec: PayloadSpec, dt_s: float = SWEEP_DT_S) -> WorstCase:
    """Return the hot-powered orbit with the highest electronics peak.

    Args:
        spec: Payload spec.
        dt_s: RK4 step, s.

    Returns:
        WorstCase over BETA_GRID_RAD.
    """
    model = build_model(spec)
    best: WorstCase | None = None
    for beta in BETA_GRID_RAD:
        orbit = simulate_orbit(model, hot_case(spec, beta), dt_s=dt_s)
        if best is None or orbit.te_max_k > best.orbit.te_max_k:
            best = WorstCase(beta, orbit)
    assert best is not None
    return best


def worst_cold(spec: PayloadSpec, heater_enabled: bool, dt_s: float = SWEEP_DT_S) -> WorstCase:
    """Return the cold-case orbit with the lowest electronics minimum.

    Args:
        spec: Payload spec (cold power schedule).
        heater_enabled: True lets the survival heater run.
        dt_s: RK4 step, s.

    Returns:
        WorstCase over BETA_GRID_RAD.
    """
    model = build_model(spec)
    best: WorstCase | None = None
    for beta in BETA_GRID_RAD:
        orbit = simulate_orbit(model, cold_case(spec, beta, heater_enabled), dt_s=dt_s)
        if best is None or orbit.te_min_k < best.orbit.te_min_k:
            best = WorstCase(beta, orbit)
    assert best is not None
    return best


def worst_cooldown_s(spec: PayloadSpec, dt_s: float = SWEEP_DT_S) -> tuple[float, float]:
    """Return the shortest time to the survival minimum after power loss.

    Args:
        spec: Payload spec.
        dt_s: RK4 step, s.

    Returns:
        (time_s, beta_rad) for the worst beta. time_s is infinity when the
        limit is not reached within the march horizon.

    Notes:
        The start state is the periodic orbit in the cold environment with
        the hot-case power schedule at orbit noon, so the payload starts
        from its coldest powered condition. The march then uses the cold
        environment, zero dissipation, and no heater.
    """
    model = build_model(spec)
    worst = (math.inf, 0.0)
    for beta in BETA_GRID_RAD:
        unpowered, x0 = cooldown_start(spec, beta, dt_s)
        t = cooldown_time_s(model, unpowered, x0, spec.survival_min_k, dt_s=dt_s)
        if t < worst[0]:
            worst = (t, beta)
    return worst


def cooldown_start(
    spec: PayloadSpec, beta_rad: float, dt_s: float = SWEEP_DT_S
) -> tuple[DesignCase, tuple[float, float]]:
    """Return the unpowered cold case and its powered start state.

    Args:
        spec: Payload spec.
        beta_rad: Beta angle, rad.
        dt_s: RK4 step, s.

    Returns:
        (unpowered cold case, start state (Te, Ts) at orbit noon in K).
    """
    model = build_model(spec)
    powered = replace(
        cold_case(spec, beta_rad, False),
        power_sunlit_w=spec.hot_power_sunlit_w,
        power_eclipse_w=spec.hot_power_eclipse_w,
    )
    start = simulate_orbit(model, powered, dt_s=dt_s)
    unpowered = replace(cold_case(spec, beta_rad, False), power_sunlit_w=0.0, power_eclipse_w=0.0)
    return unpowered, (float(start.te_k[0]), float(start.ts_k[0]))


def min_hot_radiator_m2(
    spec: PayloadSpec, coating: Coating, face_area_m2: float, iters: int = 12
) -> float:
    """Return the smallest radiator that holds the hot-case operating maximum.

    Args:
        spec: Payload spec.
        coating: Radiator finish.
        face_area_m2: Radiator face area, the search upper bound, m^2.
        iters: Bisection iterations.

    Returns:
        Area, m^2. NaN when even the full face is too small.
    """
    if worst_hot(with_radiator(spec, face_area_m2, coating)).orbit.te_max_k > spec.op_max_k:
        return math.nan
    lo, hi = 1.0e-4 * face_area_m2, face_area_m2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if worst_hot(with_radiator(spec, mid, coating)).orbit.te_max_k > spec.op_max_k:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(slots=True)
class RadiatorTrade:
    """Radiator result for one coating at its hot-driven size.

    Attributes:
        coating: Radiator finish.
        a_hot_min_m2: Smallest area meeting op_max, m^2 (NaN if none fits).
        cooldown_s: Time to survival_min after power loss at that area, s.
        heater_w: Survival heater rating needed at that area, W.
    """

    coating: Coating
    a_hot_min_m2: float
    cooldown_s: float
    heater_w: float


def radiator_trade(spec: PayloadSpec, coating: Coating, face_area_m2: float) -> RadiatorTrade:
    """Return hot sizing, cooldown, and heater for one radiator coating.

    Args:
        spec: Payload spec.
        coating: Radiator finish.
        face_area_m2: Radiator face area, m^2.

    Returns:
        RadiatorTrade. Cooldown and heater are NaN when no area fits.
    """
    area = min_hot_radiator_m2(spec, coating, face_area_m2)
    if math.isnan(area):
        return RadiatorTrade(coating, area, math.nan, math.nan)
    sized = with_radiator(spec, area, coating)
    return RadiatorTrade(coating, area, worst_cooldown_s(sized)[0], required_heater_w(sized))


def required_heater_w(spec: PayloadSpec, max_w: float = 500.0, iters: int = 12) -> float:
    """Return the survival heater rating that holds survival_min in the cold case.

    Args:
        spec: Payload spec. Its heater setpoint and band are kept.
        max_w: Upper search bound, W.
        iters: Bisection iterations.

    Returns:
        Heater rating, W. Zero when no heater is needed; NaN when max_w is
        not enough.

    Notes:
        With a proportional heater the electronics settle a little below
        the setpoint; set the setpoint at least one band above survival_min.
    """
    if worst_cold(spec, False).orbit.te_min_k >= spec.survival_min_k:
        return 0.0
    if worst_cold(replace(spec, heater_max_w=max_w), True).orbit.te_min_k < spec.survival_min_k:
        return math.nan
    lo, hi = 0.0, max_w
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if worst_cold(replace(spec, heater_max_w=mid), True).orbit.te_min_k < spec.survival_min_k:
            lo = mid
        else:
            hi = mid
    return hi


def area_sweep(
    spec: PayloadSpec, coating: Coating, areas_m2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return worst hot peak and worst cooldown time vs radiator area.

    Args:
        spec: Payload spec.
        coating: Radiator finish.
        areas_m2: Radiator areas to test, m^2.  # np.ndarray[float64, (K,)]

    Returns:
        (hot_max_k, cooldown_s), each  # np.ndarray[float64, (K,)]
    """
    hot = np.empty(areas_m2.size)
    cool = np.empty(areas_m2.size)
    for i, area in enumerate(areas_m2):
        s = with_radiator(spec, float(area), coating)
        hot[i] = worst_hot(s).orbit.te_max_k
        cool[i] = worst_cooldown_s(s)[0]
    return hot, cool
