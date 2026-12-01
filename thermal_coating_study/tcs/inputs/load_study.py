"""Read a parsed ``study.json`` into ``Study``.

Non-obvious behaviour:
    - A coating's ``absorptance`` object may omit ``bol`` or ``eol``; that is rule S5,
      not a load failure.
    - A ``noon_window`` schedule needs ``on_mode`` and ``duty``; ``off_mode`` defaults to
      ``off``. A ``constant`` schedule needs ``mode``.
    - ``guideline_c`` (``min`` / ``max`` in deg C) is stored in kelvin.

Satisfies: spec 5.8, rules S1 and S2 (thermal tool redesign).
"""

from .load_graph import check_schema
from .load_json import Json
from .load_reader import Fields, Sink
from .study_schema import (
    Coating,
    FluxSet,
    Guideline,
    Numerics,
    Orbit,
    Schedule,
    ScheduleKind,
    Study,
)

STUDY_SCHEMA = "tcs-study/1"
SCHEDULE_KINDS = {"constant": ScheduleKind.CONSTANT, "noon_window": ScheduleKind.NOON_WINDOW}


def _read_coating(sink: Sink, raw: Json, path: str) -> Coating:
    """Read one coating. Inputs: sink; raw; path. Outputs: Coating."""
    f = Fields(sink, raw, path)
    cid, label, color = f.text("id"), f.opt_text("label"), f.opt_text("color")
    bol: float | None = None
    eol: float | None = None
    g = f.sub("absorptance")
    if g is not None:
        bol, eol = g.opt_number("bol"), g.opt_number("eol")
        g.done()
    coating = Coating(
        cid, label, color, bol, eol, f.number("emittance"), f.opt_temp("min_temp_c"), f.prov()
    )
    f.done()
    return coating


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


def _read_numerics(f: Fields) -> Numerics:
    """Read ``numerics``. Inputs: f (Fields). Outputs: Numerics."""
    numerics = Numerics(
        rays_per_surface=f.integer("rays_per_surface"),
        ray_seed=f.integer("ray_seed"),
        max_back_hit=f.number("max_back_hit"),
        visibility_directions=f.integer("visibility_directions"),
        visibility_points_per_surface=f.integer("visibility_points_per_surface"),
        flux_steps_per_orbit=f.integer("flux_steps_per_orbit"),
        cyclic_dt_s=f.number("cyclic_dt_s"),
        cyclic_tol_k=f.number("cyclic_tol_k"),
        cyclic_max_orbits=f.integer("cyclic_max_orbits"),
        transient_dt_s=f.number("transient_dt_s"),
        steady_tol_k=f.number("steady_tol_k"),
    )
    f.done()
    return numerics


def read_study(sink: Sink, raw: Json) -> Study:
    """Read a whole parsed study file.

    Inputs: sink (Sink); raw (Json). Outputs: Study; meaningful only when
    ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, STUDY_SCHEMA)
    description = f.text("description")
    coatings = tuple(_read_coating(sink, item, path) for item, path in f.items("coatings", True))
    g = f.sub("orbit")
    orbit = Orbit(0.0, False, f.prov())
    if g is not None:
        orbit = Orbit(g.number("altitude_m"), g.boolean("albedo_sza_correction"), g.prov())
        g.done()
    flux_sets: dict[str, FluxSet] = {}
    for fid, item, path in f.entries("flux_sets", True):
        h = Fields(sink, item, path)
        flux_sets[fid] = FluxSet(
            fid,
            h.number("solar_w_per_m2"),
            h.number("albedo"),
            h.number("olr_w_per_m2"),
            h.prov(),
        )
        h.done()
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
    g = f.sub("numerics")
    numerics = _read_numerics(g if g is not None else Fields(sink, {}, "numerics"))
    f.done()
    return Study(
        sink.source, description, coatings, orbit, flux_sets, space, guideline, schedules, numerics
    )
