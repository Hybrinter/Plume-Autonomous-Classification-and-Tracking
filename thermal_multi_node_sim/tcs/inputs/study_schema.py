"""Data classes of ``study.json`` (schema ``tcs-study/1``).

Non-obvious behaviour:
    - A flux set has a ``side`` (``high`` or ``low``). Its solar value is
      ``solar_w_per_m2`` when the file writes one (0 is allowed, for a bench case);
      None means the window extreme of its side (largest for ``high``, smallest for
      ``low``), computed by ``tcs.solar`` from ``solar_constant_w_per_m2`` and
      ``mission_window``.
    - ``mission_window`` holds two ``datetime.date`` values; both days are included.
    - ``guideline_c`` is stored in kelvin as ``Guideline.min_k`` / ``max_k``.
    - A schedule is one data class with a kind: ``constant`` uses ``mode``;
      ``noon_window`` uses ``on_mode``, ``off_mode`` (default ``off``) and ``duty``.
    - The numerical settings are not here; they are in ``configs/`` (``tcs.settings``).

Classes: Orbit, FluxSet, MissionWindow, Guideline, ScheduleKind, Schedule, Study.

Satisfies: spec 4.2, 5.8 (thermal tool redesign).
"""

import datetime
import enum
from dataclasses import dataclass

from ..types import Side
from .graph_schema import Provenance


@dataclass(slots=True, frozen=True)
class Orbit:
    """Orbit settings.

    Inputs: altitude_m (float); albedo_sza_correction (bool); prov (Provenance).
    """

    altitude_m: float
    albedo_sza_correction: bool
    prov: Provenance


@dataclass(slots=True, frozen=True)
class FluxSet:
    """Solar flux, albedo and Earth infrared used together.

    Inputs: id (str); side (Side); albedo, olr_w_per_m2 (float);
        solar_w_per_m2 (float | None): explicit solar value, None for the window
        extreme of the side; prov (Provenance).
    """

    id: str
    side: Side
    albedo: float
    olr_w_per_m2: float
    solar_w_per_m2: float | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class MissionWindow:
    """The calendar days of the mission; both ends are included.

    Inputs: start, end (datetime.date); prov (Provenance).
    """

    start: datetime.date
    end: datetime.date
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Guideline:
    """The provider's design recommendation for unpowered hardware.

    Inputs: min_k, max_k (float); prov (Provenance).
    """

    min_k: float
    max_k: float
    prov: Provenance


class ScheduleKind(enum.Enum):
    """Schedule kinds: ``constant`` and ``noon_window``."""

    CONSTANT = "CONSTANT"
    NOON_WINDOW = "NOON_WINDOW"


@dataclass(slots=True, frozen=True)
class Schedule:
    """A named power schedule built from the modes of the graph file.

    Inputs:
        id (str); kind (ScheduleKind);
        mode (str | None): constant schedules;
        on_mode, off_mode (str | None), duty (float | None): noon-window schedules;
        prov (Provenance).
    """

    id: str
    kind: ScheduleKind
    mode: str | None
    on_mode: str | None
    off_mode: str | None
    duty: float | None
    prov: Provenance

    def modes(self) -> tuple[str, ...]:
        """Modes this schedule uses.

        Outputs: tuple[str, ...] in the order mode / on_mode / off_mode.
        """
        names = (self.mode, self.on_mode, self.off_mode)
        return tuple(name for name in names if name is not None)


@dataclass(slots=True, frozen=True)
class Study:
    """The whole study file.

    Inputs:
        source (str): file name; description (str); orbit (Orbit);
        solar_constant_w_per_m2 (float): solar flux at 1 astronomical unit, W/m2;
        mission_window (MissionWindow); flux_sets (dict[str, FluxSet]);
        space_temp_k (float); guideline (Guideline | None);
        schedules (dict[str, Schedule]).
    """

    source: str
    description: str
    orbit: Orbit
    solar_constant_w_per_m2: float
    mission_window: MissionWindow
    flux_sets: dict[str, FluxSet]
    space_temp_k: float
    guideline: Guideline | None
    schedules: dict[str, Schedule]
