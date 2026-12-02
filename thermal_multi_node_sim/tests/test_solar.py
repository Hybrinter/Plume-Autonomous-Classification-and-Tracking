"""Tests for tcs.solar: Earth-Sun distance, daily solar flux and window extremes."""

import datetime

import pytest
from tcs.solar import earth_sun_distance_au, solar_flux_w_per_m2, window_extremes

START = datetime.date(2028, 1, 1)
END = datetime.date(2028, 7, 31)


def _days() -> list[datetime.date]:
    """Every day of the mission window."""
    return [START + datetime.timedelta(days=i) for i in range((END - START).days + 1)]


@pytest.mark.parametrize(
    ("s0", "high", "low"),
    [
        (1361.0, 1407.6502701568897, 1316.6315951590095),
        (1367.0, 1413.855928952585, 1322.4359960193724),
    ],
)
def test_window_extremes_of_the_mission_window(s0: float, high: float, low: float) -> None:
    """The window of spec 4.2 gives the expected largest and smallest flux."""
    largest, smallest = window_extremes(s0, START, END)
    assert largest == pytest.approx(high, abs=1e-9)
    assert smallest == pytest.approx(low, abs=1e-9)


def test_extremes_fall_on_perihelion_and_aphelion_days() -> None:
    """The largest flux is on 2028-01-04 and the smallest on 2028-07-04."""
    days = _days()
    fluxes = [solar_flux_w_per_m2(1361.0, day) for day in days]
    assert days[fluxes.index(max(fluxes))] == datetime.date(2028, 1, 4)
    assert days[fluxes.index(min(fluxes))] == datetime.date(2028, 7, 4)


def test_one_day_window_gives_equal_values() -> None:
    """A window of one day gives the flux of that day twice."""
    day = datetime.date(2028, 3, 20)
    largest, smallest = window_extremes(1361.0, day, day)
    assert largest == smallest == solar_flux_w_per_m2(1361.0, day)


def test_end_before_start_raises() -> None:
    """A window that ends before it starts is a ValueError."""
    with pytest.raises(ValueError):
        window_extremes(1361.0, END, START)


def test_distance_is_near_one_au() -> None:
    """The distance stays between perihelion and aphelion values."""
    for day in _days():
        assert 0.983 < earth_sun_distance_au(day) < 1.017
