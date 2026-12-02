"""Solar flux at the Earth for a calendar day and its extremes over a mission window.

The Earth-Sun distance comes from the low-precision series of the astronomical
almanac, evaluated at 12:00 UTC of the day:

    n = days from 2000-01-01 12:00 UTC
    g = 357.529 deg + 0.98560028 deg * n          (mean anomaly)
    r = 1.00014 - 0.01671 cos(g) - 0.00014 cos(2 g)  (astronomical units)
    S = S0 / r^2

Non-obvious behaviour:
    - Every day is taken at 12:00 UTC, so ``n`` is a whole number of days: the day
      count between the date and 2000-01-01.
    - ``window_extremes`` includes both the first and the last day of the window. The
      solar-cycle variation (about +/- 5 W/m2) is not included.
    - Pure functions: no I/O, no clock reads.

Functions: earth_sun_distance_au, solar_flux_w_per_m2, window_extremes.

Satisfies: spec 4.2 (thermal tool redesign).
"""

import datetime
import math

_EPOCH = datetime.date(2000, 1, 1)
_G0_DEG = 357.529
_G_RATE_DEG_PER_DAY = 0.98560028
_R0_AU = 1.00014
_R1_AU = 0.01671
_R2_AU = 0.00014


def earth_sun_distance_au(day: datetime.date) -> float:
    """Earth-Sun distance at 12:00 UTC of a day.

    Inputs: day (datetime.date): the calendar day (UTC).
    Outputs: float: distance in astronomical units.
    Notes: ``n`` is the whole number of days from 2000-01-01 12:00 UTC to 12:00 UTC of
    the day; it is negative before 2000.
    """
    n = float((day - _EPOCH).days)
    g = math.radians(_G0_DEG + _G_RATE_DEG_PER_DAY * n)
    return _R0_AU - _R1_AU * math.cos(g) - _R2_AU * math.cos(2.0 * g)


def solar_flux_w_per_m2(solar_constant_w_per_m2: float, day: datetime.date) -> float:
    """Solar flux at the Earth's distance from the Sun on a day.

    Inputs: solar_constant_w_per_m2 (float): flux at 1 astronomical unit, W/m2;
        day (datetime.date): the calendar day (UTC).
    Outputs: float: flux in W/m2, ``S0 / r^2``.
    """
    r = earth_sun_distance_au(day)
    return solar_constant_w_per_m2 / (r * r)


def window_extremes(
    solar_constant_w_per_m2: float, start: datetime.date, end: datetime.date
) -> tuple[float, float]:
    """Largest and smallest daily solar flux over a window.

    Inputs: solar_constant_w_per_m2 (float): flux at 1 astronomical unit, W/m2;
        start, end (datetime.date): first and last day of the window, both included.
    Outputs: tuple[float, float]: (largest, smallest) flux in W/m2.
    Notes: raises ValueError when ``end`` is before ``start``. A one-day window gives
    two equal values.
    """
    if end < start:
        raise ValueError(f"the window ends ({end}) before it starts ({start})")
    days = (end - start).days + 1
    fluxes = [
        solar_flux_w_per_m2(solar_constant_w_per_m2, start + datetime.timedelta(days=i))
        for i in range(days)
    ]
    return max(fluxes), min(fluxes)
