"""Read a parsed ``study.json`` into ``Study``.

Non-obvious behaviour:
    - A flux set's ``side`` is the word ``high`` or ``low``; ``solar_w_per_m2`` is
      optional (left out: the window extreme of the side).
    - ``mission_window`` holds ``start`` and ``end`` written ``YYYY-MM-DD``; another
      form is S2. ``end`` before ``start`` is rule S5, not a load failure.
    - A ``noon_window`` schedule needs ``on_mode`` and ``duty``; ``off_mode`` defaults to
      ``off``. A ``constant`` schedule needs ``mode``.
    - ``guideline_c`` (``min`` / ``max`` in deg C) is stored in kelvin.
    - The old keys ``coatings`` and ``numerics`` are unknown keys (S2) like any other.

Functions: read_study.

Satisfies: spec 4.2, 5.8, rules S1 and S2 (thermal tool redesign).
"""

from ..types import Side
from .graph_schema import NO_PROVENANCE
from .load_graph import check_schema
from .load_json import Json
from .load_reader import PLACEHOLDER_DATE, Fields, Sink
from .study_schema import (
    FluxSet,
    Guideline,
    MissionWindow,
    Orbit,
    Schedule,
    ScheduleKind,
    Study,
)

STUDY_SCHEMA = "tcs-study/1"
SCHEDULE_KINDS = {"constant": ScheduleKind.CONSTANT, "noon_window": ScheduleKind.NOON_WINDOW}
SIDES = {"high": Side.HIGH, "low": Side.LOW}


def _read_flux_set(sink: Sink, fid: str, raw: Json, path: str) -> FluxSet:
    """Read one flux set. Inputs: sink; fid (str); raw; path. Outputs: FluxSet."""
    f = Fields(sink, raw, path)
    side = f.word("side", SIDES) or Side.HIGH
    flux = FluxSet(
        fid,
        side,
        f.number("albedo"),
        f.number("olr_w_per_m2"),
        f.opt_number("solar_w_per_m2"),
        f.prov(),
    )
    f.done()
    return flux


def _read_window(f: Fields) -> MissionWindow:
    """Read ``mission_window``. Inputs: f (Fields). Outputs: MissionWindow."""
    window = MissionWindow(f.date("start"), f.date("end"), f.prov())
    f.done()
    return window


def _read_schedule(sink: Sink, sid: str, raw: Json, path: str) -> Schedule:
    """Read one schedule. Inputs: sink; sid (str); raw; path. Outputs: Schedule."""
    f = Fields(sink, raw, path)
    kind = f.word("kind", SCHEDULE_KINDS) or ScheduleKind.CONSTANT
    if kind is ScheduleKind.CONSTANT:
        schedule = Schedule(sid, kind, f.text("mode"), None, None, None, f.prov())
    else:
        on_mode = f.text("on_mode")
        off_mode = f.opt_text("off_mode")
        duty = f.number("duty")
        schedule = Schedule(
            sid, kind, None, on_mode, "off" if off_mode is None else off_mode, duty, f.prov()
        )
    f.done()
    return schedule


def read_study(sink: Sink, raw: Json) -> Study:
    """Read a whole parsed study file.

    Inputs: sink (Sink); raw (Json). Outputs: Study; meaningful only when
    ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, STUDY_SCHEMA)
    description = f.text("description")
    g = f.sub("orbit")
    orbit = Orbit(0.0, False, f.prov())
    if g is not None:
        orbit = Orbit(g.number("altitude_m"), g.boolean("albedo_sza_correction"), g.prov())
        g.done()
    solar_constant = f.number("solar_constant_w_per_m2")
    g = f.sub("mission_window")
    window = MissionWindow(PLACEHOLDER_DATE, PLACEHOLDER_DATE, NO_PROVENANCE)
    if g is not None:
        window = _read_window(g)
    flux_sets = {
        fid: _read_flux_set(sink, fid, item, path)
        for fid, item, path in f.entries("flux_sets", True)
    }
    space = f.number("space_temp_k")
    guideline = None
    g = f.sub("guideline_c", False)
    if g is not None:
        guideline = Guideline(g.temp("min"), g.temp("max"), g.prov())
        g.done()
    schedules = {
        sid: _read_schedule(sink, sid, item, path)
        for sid, item, path in f.entries("schedules", True)
    }
    f.done()
    return Study(
        sink.source,
        description,
        orbit,
        solar_constant,
        window,
        flux_sets,
        space,
        guideline,
        schedules,
    )
