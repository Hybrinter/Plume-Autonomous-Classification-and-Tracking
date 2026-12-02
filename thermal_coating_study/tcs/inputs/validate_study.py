"""Static rules on ``study.json``: S3, S5, S6 (and S4 between graph and study).

Non-obvious behaviour:
    - S5: ``solar_constant_w_per_m2`` above 0; ``mission_window.end`` not before
      ``start``; an explicit ``solar_w_per_m2`` 0 or more (0 is a bench case); albedo in
      [0, 1]; OLR 0 or more. A study need not hold a flux set of each side.
    - ``validate_graph_study`` checks that every schedule names modes of the graph's
      power rows or ``off``; it is separate from ``validate_combination`` so that it
      runs once per run, not once per environment.

Functions: validate_study, validate_graph_study.

Satisfies: spec 4.2, 5.14 rules S3-S6 for the study file.
"""

from ..types import Finding
from .graph_schema import Graph
from .study_schema import ScheduleKind, Study
from .validate_common import OFF_MODE, Out, check_id, study_prov
from .validate_graph import check_tags


def _join(path: str, name: str) -> str:
    """Object path of a key. Inputs: path, name (str). Outputs: str."""
    return name if not path else f"{path}.{name}"


def _positive(out: Out, path: str, values: list[tuple[str, float]]) -> None:
    """S5: every value above 0. Inputs: out; path; values. Outputs: None."""
    for name, value in values:
        if value <= 0.0:
            out.add("S5", _join(path, name), f"{name} must be above 0.")


def _not_negative(out: Out, path: str, values: list[tuple[str, float]]) -> None:
    """S5: every value 0 or more. Inputs: out; path; values. Outputs: None."""
    for name, value in values:
        if value < 0.0:
            out.add("S5", _join(path, name), f"{name} must be 0 or more.")


def validate_study(study: Study) -> list[Finding]:
    """Static rules on the study file.

    Inputs: study (Study). Outputs: list[Finding] of rules S3, S5, S6.
    """
    out = Out(study.source)
    _positive(out, "orbit", [("altitude_m", study.orbit.altitude_m)])
    _positive(out, "", [("solar_constant_w_per_m2", study.solar_constant_w_per_m2)])
    window = study.mission_window
    if window.end < window.start:
        out.add(
            "S5",
            "mission_window.end",
            f"end {window.end.isoformat()} is before start {window.start.isoformat()}; "
            "correct the dates.",
        )
    for fid, flux in study.flux_sets.items():
        path = f"flux_sets.{fid}"
        check_id(out, path, fid, "flux set id")
        _not_negative(out, path, [("olr_w_per_m2", flux.olr_w_per_m2)])
        if flux.solar_w_per_m2 is not None:
            _not_negative(out, path, [("solar_w_per_m2", flux.solar_w_per_m2)])
        if not 0.0 <= flux.albedo <= 1.0:
            out.add("S5", f"{path}.albedo", "albedo must be in [0, 1].")
    _positive(out, "", [("space_temp_k", study.space_temp_k)])
    if study.guideline is not None:
        g = study.guideline
        if g.min_k <= 0.0 or g.min_k >= g.max_k:
            out.add("S5", "guideline_c", "min must be below max and above -273.15 C.")
    for sid, schedule in study.schedules.items():
        path = f"schedules.{sid}"
        check_id(out, path, sid, "schedule id")
        if schedule.kind is ScheduleKind.NOON_WINDOW and schedule.duty is not None:
            if not 0.0 <= schedule.duty <= 1.0:
                out.add("S5", f"{path}.duty", "duty must be in [0, 1].")
    check_tags(out, [(r.path, r.prov.tag, r.required) for r in study_prov(study)])
    return out.findings


def validate_graph_study(graph: Graph, study: Study) -> list[Finding]:
    """Rule S4 between a graph and the study: schedule modes exist.

    Inputs: graph (Graph); study (Study). Outputs: list[Finding].
    """
    out = Out(study.source)
    modes = {mode for row in graph.power for mode in row.w} | {OFF_MODE}
    for sid, schedule in study.schedules.items():
        for mode in schedule.modes():
            if mode not in modes:
                out.add(
                    "S4",
                    f"schedules.{sid}",
                    f"mode '{mode}' is in no power row of "
                    f"'{graph.source}' and is not 'off'; correct the mode.",
                )
    return out.findings
