"""Static rules on ``study.json``: S3, S5, S6 (and S4 between graph and study).

Non-obvious behaviour:
    - S5 requires both a ``bol`` and an ``eol`` absorptance on every coating.
    - S5 requires ``numerics.visibility_points_per_surface`` to be ``36 k^2`` for an
      integer ``k >= 1``; the message names the nearest allowed values.
    - ``validate_graph_study`` checks that every schedule names modes of the graph's
      power rows or ``off``; it is separate from ``validate_combination`` so that it
      runs once per run, not once per environment.

Satisfies: spec 5.14 rules S3-S6 for the study file.
"""

import math

from ..types import Finding
from .graph_schema import Graph
from .study_schema import ScheduleKind, Study
from .validate_common import OFF_MODE, Out, check_id, check_unique, study_prov
from .validate_graph import check_tags


def _positive(out: Out, path: str, values: list[tuple[str, float]]) -> None:
    """S5: every value above 0. Inputs: out; path; values. Outputs: None."""
    for name, value in values:
        if value <= 0.0:
            out.add("S5", f"{path}.{name}", f"{name} must be above 0.")


def _not_negative(out: Out, path: str, values: list[tuple[str, float]]) -> None:
    """S5: every value 0 or more. Inputs: out; path; values. Outputs: None."""
    for name, value in values:
        if value < 0.0:
            out.add("S5", f"{path}.{name}", f"{name} must be 0 or more.")


def _check_points(out: Out, points: int) -> None:
    """S5: the visibility point count is ``36 k^2``, ``k >= 1``.

    Inputs: out (Out); points (int). Outputs: None.
    Notes: the nearest allowed values are ``36 k^2`` and ``36 (k + 1)^2`` with
    ``k = isqrt(points / 36)``; below 36 only 36 is named.
    """
    k = math.isqrt(max(points, 0) // 36)
    if k >= 1 and 36 * k * k == points:
        return
    near = "36" if k < 1 else f"{36 * k * k} and {36 * (k + 1) ** 2}"
    out.add(
        "S5",
        "numerics.visibility_points_per_surface",
        "visibility_points_per_surface must be 36 k^2 for an integer k >= 1 "
        f"(36, 144, 324, 576, ...); the nearest allowed: {near}.",
    )


def validate_study(study: Study) -> list[Finding]:
    """Static rules on the study file.

    Inputs: study (Study). Outputs: list[Finding] of rules S3, S5, S6.
    """
    out = Out(study.source)
    check_unique(out, [(c.id, f"coatings[{c.id}]") for c in study.coatings], "coating id")
    for coating in study.coatings:
        path = f"coatings[{coating.id}]"
        check_id(out, path, coating.id, "coating id")
        for life, value in (("bol", coating.absorptance_bol), ("eol", coating.absorptance_eol)):
            if value is None:
                out.add(
                    "S5", f"{path}.absorptance", f"the '{life}' absorptance is missing; add it."
                )
            elif not 0.0 <= value <= 1.0:
                out.add("S5", f"{path}.absorptance.{life}", "absorptance must be in [0, 1].")
        if not 0.0 <= coating.emittance <= 1.0:
            out.add("S5", f"{path}.emittance", "emittance must be in [0, 1].")
        if coating.min_temp_k is not None and coating.min_temp_k <= 0.0:
            out.add("S5", f"{path}.min_temp_c", "min_temp_c must be above -273.15 C.")
    _positive(out, "orbit", [("altitude_m", study.orbit.altitude_m)])
    for fid, flux in study.flux_sets.items():
        path = f"flux_sets.{fid}"
        check_id(out, path, fid, "flux set id")
        _not_negative(
            out,
            path,
            [("solar_w_per_m2", flux.solar_w_per_m2), ("olr_w_per_m2", flux.olr_w_per_m2)],
        )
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
    n = study.numerics
    _positive(
        out,
        "numerics",
        [
            ("rays_per_surface", n.rays_per_surface),
            ("max_back_hit", n.max_back_hit),
            ("visibility_directions", n.visibility_directions),
            ("flux_steps_per_orbit", n.flux_steps_per_orbit),
            ("cyclic_dt_s", n.cyclic_dt_s),
            ("cyclic_tol_k", n.cyclic_tol_k),
            ("cyclic_max_orbits", n.cyclic_max_orbits),
            ("transient_dt_s", n.transient_dt_s),
        ],
    )
    _check_points(out, n.visibility_points_per_surface)
    if n.ray_seed < 0:
        out.add("S5", "numerics.ray_seed", "ray_seed must be 0 or more.")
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
