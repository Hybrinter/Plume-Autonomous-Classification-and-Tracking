"""Entry point of the thermal coating decision study; the only module that writes files.

Usage (from the repository root)::

    uv run python thermal_coating_study/run_study.py all
    uv run python thermal_coating_study/run_study.py screen --quick

Subcommands: ``screen`` (S1), ``matrix`` (S2), ``maps`` (S3), ``offfacility`` (S4),
``transients`` (S5), ``search`` (S6 design search), ``duty`` (S7 duty-cycle transients),
``plots`` (figures from the existing tables, no solving), ``all`` (every study, then the
figures). ``--quick`` runs the tiny test version of every study in
one process. ``--workers`` sets the process pool size (default: CPU count, 1 = no pool).
``--out`` sets the results directory (default ``results/`` beside this file).

Non-obvious points:
- Tables are CSV with a header row; column names are the field names of the row data
  classes in ``tcs.studies``. NaN is written as an empty cell, booleans as true / false.
- ``results/tables/README.md`` is generated from ``TABLE_DOCS`` and ``COLUMN_DOCS`` on every
  run, so the documentation cannot drift from the columns.
- ``results/summary.json`` is merged: each subcommand replaces only its own sections and
  keeps the others.
- ``plots`` reads ``<out>/tables`` and writes ``<out>/figures`` (PNG 200 dpi and SVG per
  ``tcs.plots.FIGURE_STEMS``); it never touches the tables or ``summary.json``.
- The process pool uses the Windows spawn start method; everything that runs at import
  time here is definitions only, and work starts under ``if __name__ == "__main__":``.
"""

import argparse
import csv
import dataclasses
import json
import math
import os
import platform
import sys
import time
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
from tcs.design_search import (
    SearchRow,
    design_search,
    full_search_settings,
    quick_search_settings,
    search_summary,
    top_rows,
)
from tcs.duty_cycle import (
    ColdReportRow,
    DutyHistoryRow,
    DutyIntervalRow,
    DutyRow,
    EnvChangeRow,
    FitRow,
    JetsonRow,
    OffNamedRow,
    StartupRow,
    StartupSummaryRow,
    SustainRow,
    UnpoweredRow,
    duty_study,
    duty_summary,
    full_duty_settings,
    quick_duty_settings,
)
from tcs.plots import (
    FIGURE_STEMS,
    OPTIONAL_STEMS,
    S7_HISTORY_NODES,
    ae_map_figure,
    attitude_map_figure,
    beta_figure,
    beta_step_figure,
    cold_history_figure,
    cold_power_figure,
    cold_survival_figure,
    cooldown_figure,
    decision_matrix_figure,
    duty_curves_figure,
    duty_transient_figure,
    emittance_map_figure,
    figures_readme,
    heat_flow_figure,
    mount_map_figure,
    notes_ae_map,
    notes_duty,
    notes_history,
    notes_maps,
    notes_matrix,
    notes_offnamed,
    notes_search,
    notes_simple,
    notes_survey,
    offfacility_named_figure,
    orbit_history_figure,
    plate_map_figure,
    power_on_figure,
    search_lever_figure,
    search_plate_figure,
    search_tradeoff_figure,
    startup_figure,
    strap_map_figure,
    sustainable_figure,
    tornado_figure,
    tray_map_figure,
    warm_survey_figure,
)
from tcs.studies import (
    UTILIZATION_DEFINITION,
    CooldownRow,
    DesignRow,
    DesignSummaryRow,
    DistRow,
    FinishPointRow,
    FlowRow,
    HistoryRow,
    IntervalRow,
    OffRunRow,
    PowerOnRow,
    RankRow,
    ResultRow,
    Settings,
    SwingRow,
    TailRow,
    decision_matrix,
    design_maps,
    design_registry,
    design_rows,
    design_summary,
    finish_points,
    full_settings,
    nonconverged,
    off_facility_survey,
    prime_view_factors,
    quick_settings,
    screening,
    screening_ranking,
    summary_matrix,
    summary_ranking,
    summary_survey,
    transients,
    view_factor_entry,
    view_factor_keys,
)

RowClass = (
    type[ResultRow]
    | type[RankRow]
    | type[DesignRow]
    | type[DesignSummaryRow]
    | type[FinishPointRow]
    | type[OffRunRow]
    | type[DistRow]
    | type[TailRow]
    | type[SwingRow]
    | type[CooldownRow]
    | type[PowerOnRow]
    | type[HistoryRow]
    | type[IntervalRow]
    | type[FlowRow]
    | type[SearchRow]
    | type[DutyRow]
    | type[SustainRow]
    | type[FitRow]
    | type[JetsonRow]
    | type[DutyHistoryRow]
    | type[DutyIntervalRow]
    | type[StartupRow]
    | type[StartupSummaryRow]
    | type[EnvChangeRow]
    | type[ColdReportRow]
    | type[OffNamedRow]
    | type[UnpoweredRow]
)

TABLE_DOCS: tuple[tuple[str, RowClass, str], ...] = (
    ("designs.csv", DesignRow, "Design registry of the decision matrix (S2), baseline first."),
    (
        "s1_screening.csv",
        ResultRow,
        "S1 steady one-at-a-time screening about the baseline: B-HOT and C-COLD at their "
        "worst beta, A-OFF at its coldest axis-aligned attitude and beta, nominal corner. "
        "Limited nodes only, one limit per node (hot operating on the hot side; cold "
        "survival, or turn-on where no survival limit exists, on the cold side). The row "
        "with variable 'baseline' is the reference of delta_c.",
    ),
    ("s1_ranking.csv", RankRow, "S1 sensitivity ranking per case by the largest |delta_c|."),
    (
        "s2_matrix.csv",
        ResultRow,
        "S2 decision matrix: B-HOT and C-COLD cyclic over the beta grid and the three "
        "corners; A-OFF (cold) and A-OFF-WARM steady at the coldest and warm-extreme "
        "axis-aligned attitude of each design, three corners. Every payload node; nodes "
        "without a limit have limit_kind 'none'.",
    ),
    (
        "s2_design_summary.csv",
        DesignSummaryRow,
        "S2 worst raw margin per design, case and corner, with the governing node, limit, "
        "beta and the heat into the facility at that beta.",
    ),
    (
        "s3_maps.csv",
        ResultRow,
        "S3 design maps (study S3i .. S3vi), limited nodes, all limit kinds. Nominal corner "
        "over the grid; COLD and HOT corners along the grid diagonal. variable / value is "
        "the first map axis, variable2 / value2 the second. S3ii carries the kickplate "
        "finish in the design column.",
    ),
    (
        "s3_finish_points.csv",
        FinishPointRow,
        "Absorptance and emittance of the kickplate candidates, new and aged, at the cold, "
        "nominal and hot corner, for plotting on the S3iii map.",
    ),
    (
        "s4_offfacility_runs.csv",
        OffRunRow,
        "S4 off-facility survey: one steady (orbit-average) run per finish set, mount, "
        "environment, corner, beta and attitude (24 axis-aligned plus random).",
    ),
    (
        "s4_distribution.csv",
        DistRow,
        "S4 distribution statistics (cumulative quantiles in 5 percent steps and "
        "threshold fractions) of the coldest lens (cold side) and warmest lens (hot side).",
    ),
    (
        "s4_cold_tail.csv",
        TailRow,
        "S4 cold tail: which body face points at the Earth, deep space and the Sun-side "
        "orbit normal in the coldest attitudes.",
    ),
    (
        "s4_swing_check.csv",
        SwingRow,
        "S4 check of the steady assumption: cyclic orbit swing at the coldest, median and "
        "warmest survey points of the baseline set.",
    ),
    (
        "s4_on_facility_unpowered.csv",
        ResultRow,
        "S4 sub-phase installed on the facility but unpowered (stowed, on-facility "
        "boundary), steady over the beta grid, every payload node.",
    ),
    ("s5a_cooldown.csv", CooldownRow, "S5a off-facility cooldown from 20 C."),
    (
        "s5b_power_on.csv",
        PowerOnRow,
        "S5b first power-on on-facility from the unpowered cold state, Jetson 25 W, "
        "instruments off.",
    ),
    (
        "s5c_orbit_histories.csv",
        HistoryRow,
        "S5c last converged orbit of BASELINE and BEST in B-HOT and C-COLD (nominal "
        "corner), downsampled, every payload node.",
    ),
    ("s5c_intervals.csv", IntervalRow, "S5c imaging and eclipse intervals of each history."),
    (
        "s5d_heat_flows.csv",
        FlowRow,
        "S5d orbit-average heat-flow breakdown of the baseline B-HOT and C-COLD at their "
        "worst beta (names from tcs.boundaries.heat_flows).",
    ),
)

TABLE_DOCS = TABLE_DOCS + (
    (
        "s6_search.csv",
        SearchRow,
        "S6 design search: every design of the full factorial over the passive levers "
        "(kickplate finishes per side, Jetson outer face, cavity, imaging assembly, cover, "
        "exposed plate area, camera strap, heat pipe; isolated mount). Stage 1 steady for "
        "all designs; stage 2 cyclic for the candidates (at least 30 with the as-built "
        "strap). Ranking corner: NOMINAL. Reference duty cycle: 0.5 (one window per orbit "
        "centred on noon, full power while imaging) in B-HOT; Jetson idle 10 W in C-COLD. "
        "cold_ok designs are ranked by the cyclic B-HOT worst raw margin.",
    ),
    (
        "s6_top.csv",
        SearchRow,
        "S6 winners (role column: BEST_HOT, BEST_MIN_PLATE, BEST_BALANCED, "
        "BEST_STRAP_ASBUILT, BEST_COATINGS_ONLY), the best ranked cold_ok designs and the "
        "Pareto designs (hot margin against plate area and against the off-facility warm "
        "lens).",
    ),
    (
        "s7_duty_runs.csv",
        DutyRow,
        "S7 cyclic duty-cycle runs: hot case (S7-hot) over duty cycle, corners, betas and "
        "patterns; cold case (S7-cold) over duty cycle and Jetson powers; the histories "
        "(S7-history). Duty cycle = fraction of time at full power. Limited nodes only.",
    ),
    (
        "s7_sustainable.csv",
        SustainRow,
        "S7 largest sustainable duty cycle per design, corner, beta and pattern "
        "(interpolated; every limited node inside its hot operating limit).",
    ),
    (
        "s7_duty_fit.csv",
        FitRow,
        "S7 largest duty cycle that fits inside the sunlit arc per beta and pattern.",
    ),
    (
        "s7_cold_jetson.csv",
        JetsonRow,
        "S7 smallest constant Jetson power (instrument off, cyclic) that keeps the lenses "
        "above -20 C and the visible camera above -5 C.",
    ),
    (
        "s7_histories.csv",
        DutyHistoryRow,
        "S7 full last pattern period of every payload node (nominal corner, ONE pattern).",
    ),
    ("s7_intervals.csv", DutyIntervalRow, "S7 imaging and eclipse intervals of the histories."),
    (
        "s7_startup.csv",
        StartupRow,
        "S7 start-up: per orbit maximum and minimum after switching from the idle cyclic "
        "state to the 50 percent ONE pattern (hot governing beta, nominal corner).",
    ),
    ("s7_startup_summary.csv", StartupSummaryRow, "S7 orbits to settle and overshoot."),
    (
        "s7_env_change.csv",
        EnvChangeRow,
        "S7 beta-step history of BEST_BALANCED at its largest sustainable duty cycle "
        "(nominal corner, ONE pattern).",
    ),
    (
        "s7_cold_report.csv",
        ColdReportRow,
        "S7 cold case per design and corner over betas -75, -60, -45, -30, 0 (cyclic): "
        "worst lens margin at the 10 W idle schedule and its beta, whether 10 W in sun and "
        "25 W in eclipse bring the visible camera to -5 C, and the largest smallest Jetson "
        "power for lens survival and camera turn-on over the betas.",
    ),
    (
        "s7_power_on.csv",
        PowerOnRow,
        "S7 first power-on of every named design: from the cyclic installed-but-unpowered "
        "cold state (stowed) to the Jetson at 25 W, instruments off.",
    ),
    (
        "s7_off_named.csv",
        OffNamedRow,
        "S7 off-facility lens extremes of every named design: the S4 attitude set over the "
        "S4 betas, cold and hot environment, three corners, with and without the default "
        "tray (steady, unpowered, stowed).",
    ),
    (
        "s7_on_unpowered.csv",
        UnpoweredRow,
        "S7 installed-but-unpowered on-facility lens extremes of every named design (steady "
        "over the beta grid, cyclic at the extreme beta), three corners.",
    ),
)

COLUMN_DOCS: dict[str, str] = {
    "study": "study label (S1, S2, S3i .. S3vi, S4-on-unpowered)",
    "case": "case label: B-HOT, C-COLD, A-OFF, A-OFF-WARM, ON-UNPOWERED-COLD, ON-UNPOWERED-HOT",
    "design": "registry design, finish set or map label",
    "corner": "uncertainty corner (COLD, NOMINAL, HOT; in S1 the moved corner field)",
    "env": "environment parameter set name",
    "beta_deg": "solar beta angle, deg",
    "attitude": "attitude label (XVV_POS etc. on-facility; aaNN axis-aligned or rndNNN random)",
    "variable": "first swept variable ('' if none; 'baseline' for the screening reference)",
    "value": "value of the first swept variable (text)",
    "variable2": "second swept variable of a map ('' if none)",
    "value2": "value of the second swept variable",
    "node": "payload node name",
    "t_min_c": "minimum temperature over the cycle (steady: the steady value), deg C",
    "t_max_c": "maximum temperature over the cycle, deg C",
    "t_mean_c": "time-mean temperature over the cycle, deg C",
    "limit_kind": "hot_operating, cold_survival, min_turn_on or none",
    "limit_c": "the limit, deg C (empty for none)",
    "margin_c": "raw margin, K: limit - t_max (hot) or t_min - limit (cold); positive = inside",
    "delta_c": "S1 only: change of t_max (hot) or t_min (cold) from the case baseline, K",
    "q_facility_conducted_w": "mean conduction from the plate into the facility (tray "
    "off-facility; 0 adiabatic), W",
    "q_facility_total_w": "same plus net radiation to the mount plane and neighbors, W",
    "solver": "steady (orbit-average loads) or cyclic (periodic transient)",
    "converged": "false if the solve failed (temperatures empty) or was not periodic",
    "description": "what the design changes against the baseline",
    "port_kickplate_finish": "finish key (tcs.finishes) of the port kickplate exterior",
    "starboard_kickplate_finish": "finish key of the starboard kickplate exterior",
    "backstop_finish": "finish key of the backstop exterior",
    "edge_finish": "finish key of the plate edges",
    "cover_finish": "finish key of the lens cover exterior",
    "plate_finish": "finish key of the exposed mounting plate",
    "cavity_finish": "finish key of the cavity inner faces",
    "assembly_finish": "finish key of the imaging assembly",
    "jetson_outer_finish": "finish key of the Jetson outer face",
    "motor_outer_finish": "finish key of the motor outer face",
    "camera_strap_g_w_per_k": "camera strap end-to-end override, W/K (empty = rated 0.2 W/K "
    "band plus end joint)",
    "jetson_strap_g_w_per_k": "Jetson strap end-to-end override, W/K (empty = rated band)",
    "plate_exposed_area_m2": "exposed mounting plate area, m^2",
    "heat_pipe": "copper-water heat pipe in place of the Jetson strap",
    "lens_strap_switch": "paraffin switch in the camera strap",
    "lens_cover": "GIVEN lens cover fitted (false only as a sensitivity)",
    "pad_contact": "what the gap pads bear on (CAMERA GIVEN; LENS_BARREL sensitivity)",
    "mount_g_w_per_k": "plate-to-facility conductance, W/K",
    "utilization": "imaging minutes over the orbit period (1 = whole sunlit arc)",
    "imaging_min_per_orbit": "imaging minutes per orbit (inf = whole sunlit arc)",
    "jetson_imaging_w": "hot schedule: Jetson while imaging, W",
    "jetson_idle_sun_w": "hot schedule: Jetson idle in sunlight, W",
    "jetson_eclipse_hot_w": "hot schedule: Jetson in eclipse, W",
    "jetson_cold_sun_w": "cold schedule: Jetson in sunlight, W",
    "jetson_cold_eclipse_w": "cold schedule: Jetson in eclipse, W",
    "rank": "1 = largest effect",
    "max_abs_delta_c": "largest |delta_c| over the steps and limited nodes, K",
    "max_increase_c": "largest positive delta_c, K",
    "max_decrease_c": "largest negative delta_c, K",
    "n_steps": "number of steps of the variable",
    "n_failed": "steps that did not solve",
    "worst_margin_c": "smallest raw margin over nodes, limits, betas (and attitudes), K",
    "governing_node": "node of the worst margin",
    "governing_limit": "limit kind of the worst margin",
    "governing_beta_deg": "beta of the worst margin, deg",
    "governing_attitude": "attitude of the worst margin",
    "governing_temp_c": "judged temperature of the worst margin, deg C",
    "lens_min_c": "lowest lens temperature over the betas, deg C",
    "lens_max_c": "highest lens temperature over the betas, deg C",
    "q_facility_conducted_max_w": "largest mean conducted heat into the facility over the betas, W",
    "n_runs": "solved cases in the group",
    "n_nonconverged": "cases in the group that did not converge",
    "finish": "finish key",
    "state": "NEW or AGED",
    "level": "COLD (low a, high e), NOMINAL or HOT (high a, low e)",
    "absorptance": "solar absorptance",
    "emittance": "infrared emittance",
    "finish_set": "finish set or design label",
    "tray": "adiabatic (no tray) or tray (default transfer tray)",
    "attitude_kind": "axis (24 axis-aligned) or random",
    "face_nadir": "body face toward the Earth",
    "face_zenith": "body face toward deep space (zenith)",
    "face_sun_normal": "body face toward the orbit-normal side the Sun is on (none at beta 0)",
    "face_ram": "body face toward the velocity vector",
    "t_lens_min_c": "coldest lens node, deg C (steady)",
    "t_lens_max_c": "warmest lens node, deg C (steady)",
    "t_vis_camera_c": "visible camera, deg C",
    "t_swir_camera_c": "SWIR camera, deg C",
    "t_motor_c": "motor stator, deg C",
    "t_min_any_c": "coldest payload node, deg C",
    "t_max_any_c": "warmest payload node, deg C",
    "hot_margin_min_c": "smallest hot operating margin over the limited nodes, K",
    "cold_margin_min_c": "smallest cold survival margin over the limited nodes, K",
    "side": "cold (coldest lens, cold environment) or hot (warmest lens, hot environment)",
    "ensemble": "attitude_beta (every run) or attitude_worst_beta (worst beta per attitude)",
    "statistic": "n, min, q05 .. q95, median, max, mean, frac_above_<T> or frac_below_<T>",
    "direction": "nadir (Earth), zenith (deep space) or sun_normal",
    "face": "body face label",
    "count": "attitudes of the tail with that face",
    "fraction": "count over tail_n",
    "tail_n": "attitudes in the cold tail",
    "tail_threshold_c": "warmest lens temperature inside the tail, deg C",
    "point": "coldest, median, warmest or coldest_attitude_beta0",
    "steady_lens_c": "steady lens temperature (min for cold points, max for warm), deg C",
    "cyclic_lens_min_c": "minimum lens temperature over the cycle, deg C",
    "cyclic_lens_max_c": "maximum lens temperature over the cycle, deg C",
    "cyclic_lens_mean_c": "lowest lens time-mean over the cycle, deg C",
    "swing_k": "largest orbit swing of a lens node, K",
    "payload_swing_k": "largest orbit swing of any payload node, K",
    "orbits": "orbits integrated by the cyclic solver",
    "start_c": "uniform start temperature, deg C",
    "hours_to_m20": "hours until the coldest lens reaches -20 C (empty if not reached)",
    "hours_to_m30": "hours until -30 C",
    "hours_to_m40": "hours until -40 C",
    "hours_to_m50": "hours until -50 C",
    "lens_end_c": "coldest lens at the end of the run, deg C",
    "duration_h": "length of the run, h",
    "lens_steady_c": "steady orbit-average lens minimum (asymptote), deg C",
    "jetson_w": "constant Jetson power after power-on, W",
    "lens_start_c": "coldest lens at power-on, deg C",
    "motor_start_c": "motor at power-on, deg C",
    "vis_camera_start_c": "visible camera at power-on, deg C",
    "hours_lens_m20": "hours until the coldest lens reaches -20 C (0 = already)",
    "hours_motor_m20": "hours until the motor reaches -20 C",
    "hours_vis_camera_m5": "hours until the visible camera reaches -5 C",
    "motor_end_c": "motor at the end of the run, deg C",
    "vis_camera_end_c": "visible camera at the end of the run, deg C",
    "t_s": "time from orbit noon, s",
    "temp_c": "temperature, deg C",
    "sunlit": "1 outside the umbra",
    "imaging": "1 while imaging",
    "kind": "imaging or eclipse",
    "t_start_s": "interval start from orbit noon, s",
    "t_end_s": "interval end from orbit noon, s",
    "flow": "heat-flow name: cond:<conductor> (a to b), ext:<face> (net out), open:<opening>, "
    "cavity:imaging_to_structure, imaging:to_openings, mount, facility_total, tray_total, "
    "power:internal, env:absorbed, facility:conducted_mean",
    "q_mean_w": "orbit (trapezoid) mean, W",
    "q_min_w": "minimum over the orbit, W",
    "q_max_w": "maximum over the orbit, W",
}

COLUMN_DOCS.update(
    {
        "design_key": "compact label of the factorial point",
        "camera_strap_g_w_per_k": "camera strap end-to-end override, W/K (empty = rated 0.2 "
        "W/K band plus end joint)",
        "hot_margin_steady_c": "stage 1 steady B-HOT worst raw margin over limited nodes and "
        "betas, K",
        "hot_node_steady": "node of that margin",
        "hot_beta_steady_deg": "beta of that margin, deg",
        "cold_lens_margin_steady_c": "stage 1 steady C-COLD worst lens survival margin, K",
        "cold_beta_steady_deg": "beta of that margin, deg",
        "off_lens_min_c": "coldest off-facility lens over the scanned attitudes and betas, deg C",
        "off_lens_min_attitude": "attitude/beta of that minimum",
        "off_lens_max_c": "warmest off-facility lens (hot environment), deg C",
        "off_lens_max_attitude": "attitude/beta of that maximum",
        "stage2": "evaluated with cyclic transients",
        "hot_margin_c": "stage 2 cyclic B-HOT worst raw margin over limited nodes, K",
        "hot_node": "node of that margin",
        "hot_beta_deg": "beta of that margin, deg",
        "cold_lens_margin_c": "stage 2 cyclic C-COLD worst lens survival margin, K",
        "cold_beta_deg": "beta of that margin, deg",
        "cold_turn_on_margin_c": "stage 2 cyclic C-COLD worst turn-on margin, K",
        "cold_ok": "NOMINAL-corner flag: stage 2 and cyclic C-COLD lens survival margin >= 0 "
        "(Jetson idle 10 W; threshold 0 K, cyclic tolerance 0.02 K)",
        "cold_lens_margin_cold_corner_c": "stage 3 cyclic C-COLD lens survival margin at the "
        "COLD corner, K (named designs and designs within 1 K of cold_ok = 0; else empty)",
        "cold_beta_cold_corner_deg": "beta of that margin, deg",
        "hot_ok_at_ref_duty": "stage 2 and cyclic B-HOT worst raw margin >= 0 at the "
        "reference duty cycle 0.5, nominal corner",
        "feasible": "cold_ok and hot_ok_at_ref_duty (closes hot and cold)",
        "pareto_plate": "on the Pareto set of hot margin against exposed plate area",
        "pareto_off_warm": "on the Pareto set of hot margin against the off-facility warm lens",
        "balanced_score_c": "min(hot margin, 60 C - off_lens_max_c, cold lens margin), K",
        "role": "winner roles (BEST_HOT, BEST_MIN_PLATE, BEST_BALANCED, BEST_STRAP_ASBUILT, "
        "BEST_COATINGS_ONLY)",
        "pattern": "ONE, TWO, FOUR (windows per orbit) or ALT2 (every second orbit)",
        "duty": "requested duty cycle (fraction of time at full power)",
        "duty_actual": "duty cycle after clipping to the sunlit arc",
        "fits": "the requested duty cycle fits inside the sunlit arc",
        "max_fitting_duty": "largest duty cycle that fits inside the sunlit arc",
        "jetson_sun_w": "idle Jetson power in sunlight, W",
        "jetson_eclipse_w": "idle Jetson power in eclipse, W",
        "time_outside_limit_s": "time per pattern period above a hot / below a cold limit, s",
        "period_s": "pattern period, s",
        "warmup_after_eclipse_s": "cold case: eclipse exit until the visible camera reaches "
        "-5 C, s (0 = already warm, empty = never or no eclipse)",
        "orbits_run": "pattern periods integrated by the cyclic solver",
        "sustainable_duty": "largest sustainable duty cycle",
        "limited_by": "hot_limit, sunlit_arc, hot_limit_at_idle or no_converged_runs",
        "margin_at_zero_c": "worst hot margin at duty 0, K",
        "margin_at_max_fit_c": "worst hot margin at the largest fitting duty, K",
        "eclipse_min": "eclipse duration, min",
        "sunlit_min": "sunlit duration, min",
        "grid_duties_not_fitting": "coarse duty cycles that do not fit (space separated)",
        "criterion": "lens_above_-20 or vis_camera_above_-5",
        "min_jetson_w": "smallest constant Jetson power, W (0 = met unpowered, empty = not met)",
        "largest_level_w": "largest Jetson power tried, W",
        "node_min_at_largest_c": "node orbit minimum at that power, deg C",
        "orbit": "orbit number from the start of the run",
        "cyclic_t_max_c": "maximum of the new cyclic state, deg C",
        "orbits_to_settle": "first orbit after which every orbit maximum stays within 0.1 K "
        "of the cyclic maximum (-1 = not within the run)",
        "overshoot_k": "largest orbit maximum less the cyclic maximum, K",
        "idle_t_max_c": "maximum of the idle cyclic state, deg C",
        "governing_margin_c": "margin of the most limiting node at the sustainable duty, K",
        "second_node": "next most limiting node at the sustainable duty",
        "second_margin_c": "its margin there, K (interpolated between solved duty cycles)",
        "worst_beta_deg": "beta of the worst value over the cold betas (or beta grid), deg",
        "lens_margin_idle_c": "smallest cyclic lens survival margin at the 10 W idle schedule, K",
        "vis_camera_min_idle_c": "visible camera orbit minimum there, deg C",
        "eclipse_mode_betas_reached": "eclipse betas where 10 W sun / 25 W eclipse bring the "
        "visible camera to -5 C within the orbit",
        "eclipse_mode_betas_not_reached": "eclipse betas where that mode does not",
        "eclipse_mode_works_all": "the mode reaches -5 C at every cold beta with an eclipse",
        "warmup_min_s": "shortest warm-up after eclipse exit in that mode, s",
        "warmup_max_s": "longest warm-up after eclipse exit in that mode, s",
        "min_jetson_lens_w": "largest over the cold betas of the smallest constant Jetson "
        "power for lens survival, W",
        "min_jetson_lens_beta_deg": "beta of that value, deg",
        "min_jetson_camera_w": "the same for the visible camera above -5 C, W (empty = not "
        "reached at 25 W)",
        "min_jetson_camera_beta_deg": "beta of that value, deg",
        "coldest_lens_c": "coldest lens over the attitudes and betas (cold environment), deg C",
        "coldest_at": "attitude/beta of the coldest lens",
        "warmest_lens_c": "warmest lens over the attitudes and betas (hot environment), deg C",
        "warmest_at": "attitude/beta of the warmest lens",
        "lens_steady_c": "steady coldest (cold side) or warmest (hot side) lens, deg C",
        "lens_cyclic_min_c": "cyclic orbit minimum of the lenses at that beta, deg C",
        "lens_cyclic_max_c": "cyclic orbit maximum of the lenses at that beta, deg C",
    }
)

COLUMN_OVERRIDES: dict[str, str] = {
    "s6_search.csv:rank": "rank by stage 2 hot margin among cold_ok designs (0 = not ranked)",
    "s6_top.csv:rank": "rank by stage 2 hot margin among cold_ok designs (0 = not ranked)",
    "s6_search.csv:converged": "every solve of the design converged",
    "s6_top.csv:converged": "every solve of the design converged",
    "s6_search.csv:q_facility_conducted_w": "mean conduction into the facility at the hot "
    "governing beta (stage 2), W",
    "s6_top.csv:q_facility_conducted_w": "mean conduction into the facility at the hot "
    "governing beta (stage 2), W",
    "s7_env_change.csv:t_s": "time from the start of the run, s",
    "s7_on_unpowered.csv:side": "cold (cold boundary and environment) or hot",
    "s7_on_unpowered.csv:worst_beta_deg": "beta of the steady extreme over the beta grid, deg",
    "s7_histories.csv:t_s": "time from orbit noon of the first orbit of the pattern, s",
    "s4_distribution.csv:value": "value of the statistic (deg C, a count or a fraction)",
    "s4_offfacility_runs.csv:corner": "corner name",
}


def _cell(v: object) -> str:
    """Format one CSV cell.

    Inputs: v (object). Outputs: str: NaN empty, booleans true / false, floats with up to
    6 significant digits, inf as "inf".
    """
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return f"{v:.6g}"
    return str(v)


def write_table(path: Path, cls: RowClass, rows: Sequence[object]) -> None:
    """Write rows of one data class as CSV with a header row.

    Inputs: path (Path); cls (RowClass), the row class (gives the header); rows
    (Sequence[object]), instances of ``cls``.
    Outputs: None. Raises TypeError for a row of another class.
    """
    names = [f.name for f in dataclasses.fields(cls)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for r in rows:
            if not isinstance(r, cls):
                raise TypeError(f"row of {type(r).__name__} in a {cls.__name__} table")
            w.writerow([_cell(getattr(r, n)) for n in names])


def column_doc(file: str, column: str) -> str:
    """Return the documentation of one column of one table.

    Inputs: file (str); column (str). Outputs: str. Raises KeyError if undocumented.
    """
    return COLUMN_OVERRIDES.get(f"{file}:{column}") or COLUMN_DOCS[column]


def readme_text() -> str:
    """Return the generated ``results/tables/README.md``.

    Outputs: str (ASCII Markdown): every table with its description and every column.
    """
    lines = [
        "# Result tables",
        "",
        "Generated by `run_study.py`; do not edit by hand. CSV with a header row. NaN is",
        "an empty cell, booleans are true / false, temperatures are deg C, heat flows W.",
        "No margin is applied to any result; margins are raw (positive = inside the limit).",
        "Lens temperatures are reported so that any later limit can be compared.",
        "",
        "Utilization definition: " + UTILIZATION_DEFINITION,
        "",
    ]
    for file, cls, desc in TABLE_DOCS:
        lines += [f"## {file}", "", desc, "", "| column | meaning |", "|---|---|"]
        for f in dataclasses.fields(cls):
            lines.append(f"| {f.name} | {column_doc(file, f.name)} |")
        lines.append("")
    lines += [
        "## ../summary.json",
        "",
        "Headline numbers: worst margins per design and case (nominal corner and the",
        "corner range), governing betas, heat into the facility, off-facility survival",
        "fractions, cooldown and power-on times, the top five sensitivities per case, the",
        "list of non-converged cases and the run metadata (grids, settings, run time).",
        "",
    ]
    return "\n".join(lines)


def _settings_meta(s: Settings) -> dict[str, Any]:
    """Return the run settings for the summary.

    Inputs: s (Settings). Outputs: dict.
    """
    return {
        "n_steps": s.n_steps,
        "dt_s": s.dt_s,
        "tol_k": s.tol_k,
        "max_orbits": s.max_orbits,
        "max_orbits_unpowered": s.max_orbits_unpowered,
        "transient_dt_s": s.transient_dt_s,
        "cooldown_h": s.cooldown_h,
        "power_on_h": s.power_on_h,
        "betas": list(s.betas),
        "off_betas": list(s.off_betas),
        "history_betas": list(s.history_betas),
        "corners": [c.name for c in s.corners],
        "n_attitudes_survey": 24 + s.n_random,
        "quick": s.quick,
    }


def _ffloat(v: float) -> float | None:
    """Return a JSON-safe rounded float.

    Inputs: v (float). Outputs: float | None (None for NaN or inf).
    """
    return round(v, 2) if math.isfinite(v) else None


def run_screen(s: Settings, ex: Executor | None, tables: Path) -> dict[str, Any]:
    """Run S1 and write its tables.

    Inputs: s (Settings); ex (Executor | None); tables (Path).
    Outputs: dict, the summary section.
    """
    rows = screening(s, ex)
    rank = screening_ranking(rows)
    write_table(tables / "s1_screening.csv", ResultRow, rows)
    write_table(tables / "s1_ranking.csv", RankRow, rank)
    base = {
        r.case: {"beta_deg": r.beta_deg, "attitude": r.attitude}
        for r in rows
        if r.variable == "baseline"
    }
    return {
        "screening_points": base,
        "top5_sensitivities": summary_ranking(rank, 5),
        "n_rows": len(rows),
        "nonconverged": nonconverged(rows),
    }


def run_matrix(s: Settings, ex: Executor | None, tables: Path) -> dict[str, Any]:
    """Run S2 and write its tables.

    Inputs: s (Settings); ex; tables (Path). Outputs: dict, the summary section.
    """
    designs = design_registry()
    if s.quick:
        designs = (designs[0], designs[-1])
    write_table(tables / "designs.csv", DesignRow, design_rows(design_registry()))
    rows = decision_matrix(designs, s, ex)
    summ = design_summary(rows)
    write_table(tables / "s2_matrix.csv", ResultRow, rows)
    write_table(tables / "s2_design_summary.csv", DesignSummaryRow, summ)
    return {
        "designs": summary_matrix(summ),
        "n_rows": len(rows),
        "nonconverged": nonconverged(rows),
    }


def run_maps(s: Settings, ex: Executor | None, tables: Path) -> dict[str, Any]:
    """Run S3 and write its tables.

    Inputs: s (Settings); ex; tables (Path). Outputs: dict, the summary section.
    """
    rows = design_maps(s, ex)
    write_table(tables / "s3_maps.csv", ResultRow, rows)
    write_table(tables / "s3_finish_points.csv", FinishPointRow, finish_points())
    betas = {r.study + "|" + r.case: r.beta_deg for r in rows}
    return {"map_betas": betas, "n_rows": len(rows), "nonconverged": nonconverged(rows)}


def run_off(
    s: Settings, ex: Executor | None, tables: Path
) -> tuple[dict[str, Any], list[OffRunRow]]:
    """Run S4 and write its tables.

    Inputs: s (Settings); ex; tables (Path).
    Outputs: tuple (summary section, survey runs for reuse by S5).
    """
    res = off_facility_survey(s, ex)
    write_table(tables / "s4_offfacility_runs.csv", OffRunRow, res.runs)
    write_table(tables / "s4_distribution.csv", DistRow, res.distribution)
    write_table(tables / "s4_cold_tail.csv", TailRow, res.tail)
    write_table(tables / "s4_swing_check.csv", SwingRow, res.swing)
    write_table(tables / "s4_on_facility_unpowered.csv", ResultRow, res.on_unpowered)
    swing = [
        {
            "tray": w.tray,
            "point": w.point,
            "beta_deg": w.beta_deg,
            "steady_lens_c": _ffloat(w.steady_lens_c),
            "cyclic_lens_min_c": _ffloat(w.cyclic_lens_min_c),
            "cyclic_lens_max_c": _ffloat(w.cyclic_lens_max_c),
            "swing_k": _ffloat(w.swing_k),
            "converged": w.converged,
        }
        for w in res.swing
    ]
    n_bad = sum(1 for r in res.runs if not r.converged)
    section = {
        "survival": summary_survey(res.distribution),
        "swing_check": swing,
        "n_runs": len(res.runs),
        "n_nonconverged_runs": n_bad,
        "on_unpowered_nonconverged": nonconverged(res.on_unpowered),
    }
    return section, res.runs


def run_transients(
    s: Settings, ex: Executor | None, tables: Path, runs: Sequence[OffRunRow] | None
) -> dict[str, Any]:
    """Run S5 and write its tables.

    Inputs: s (Settings); ex; tables (Path); runs (Sequence[OffRunRow] | None), S4 runs.
    Outputs: dict, the summary section.
    """
    res = transients(s, ex, runs)
    write_table(tables / "s5a_cooldown.csv", CooldownRow, res.cooldown)
    write_table(tables / "s5b_power_on.csv", PowerOnRow, res.power_on)
    write_table(tables / "s5c_orbit_histories.csv", HistoryRow, res.history)
    write_table(tables / "s5c_intervals.csv", IntervalRow, res.intervals)
    write_table(tables / "s5d_heat_flows.csv", FlowRow, res.flows)
    cool = [
        {
            "finish_set": c.finish_set,
            "tray": c.tray,
            "corner": c.corner,
            "point": c.point,
            "attitude": c.attitude,
            "beta_deg": c.beta_deg,
            "hours_to": {
                "-20": _ffloat(c.hours_to_m20),
                "-30": _ffloat(c.hours_to_m30),
                "-40": _ffloat(c.hours_to_m40),
                "-50": _ffloat(c.hours_to_m50),
            },
            "lens_end_c": _ffloat(c.lens_end_c),
            "lens_steady_c": _ffloat(c.lens_steady_c),
        }
        for c in res.cooldown
    ]
    pon = [
        {
            "design": p.design,
            "corner": p.corner,
            "beta_deg": p.beta_deg,
            "lens_start_c": _ffloat(p.lens_start_c),
            "hours_lens_m20": _ffloat(p.hours_lens_m20),
            "hours_motor_m20": _ffloat(p.hours_motor_m20),
            "hours_vis_camera_m5": _ffloat(p.hours_vis_camera_m5),
            "lens_end_c": _ffloat(p.lens_end_c),
        }
        for p in res.power_on
    ]
    n_hist_bad = len({(h.case, h.design, h.beta_deg) for h in res.history if not h.converged})
    return {"cooldown": cool, "power_on": pon, "histories_nonconverged": n_hist_bad}


def read_table(
    path: Path, column: str = "", keep: frozenset[str] = frozenset()
) -> list[dict[str, str]]:
    """Read one result table, optionally keeping only rows with chosen values.

    Inputs: path (Path), a CSV with a header row; column (str), filter column ('' = keep
    every row); keep (frozenset[str]), values of that column to keep.
    Outputs: list[dict[str, str]], one dict per row (empty if the file does not exist).
    Notes: the filter keeps the large history tables small in memory.
    """
    if not path.exists():
        return []
    with path.open(newline="", encoding="ascii") as fh:
        if not column:
            return list(csv.DictReader(fh))
        return [r for r in csv.DictReader(fh) if r.get(column, "") in keep]


def _save_figure(fig: Figure, figdir: Path, stem: str, written: list[Path]) -> None:
    """Write one figure as PNG (200 dpi) and SVG, and release it.

    Inputs: fig (Figure); figdir (Path); stem (str), file name without extension; written
    (list[Path]), appended with the written paths.
    Outputs: None.
    """
    for ext, dpi in (("png", 200), ("svg", 100)):
        path = figdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, metadata=None if ext == "png" else {"Date": None})
        written.append(path)
    fig.clear()


OFFNAMED_PATTERNS: tuple[str, ...] = ("s8_*.csv", "*named*off*.csv", "*off*named*.csv")


def find_offnamed_table(tables: Path) -> Path | None:
    """Return the off-facility table of the named designs, if the study wrote one.

    Inputs: tables (Path). Outputs: Path | None (the first match of OFFNAMED_PATTERNS).
    """
    for pattern in OFFNAMED_PATTERNS:
        hits = sorted(tables.glob(pattern))
        if hits:
            return hits[0]
    return None


def run_plots(out: Path) -> list[Path]:
    """Build every figure and the figure README from the tables under ``out/tables``.

    Inputs: out (Path), the results directory.
    Outputs: list[Path], the written files (a PNG and an SVG per ``FIGURE_STEMS`` entry,
    plus figure 16 when its table exists, plus ``figures/README.md``).
    Notes: a missing table gives empty rows and the figure says which data is missing;
    nothing is solved here. Every number in the README is computed from the same rows as
    the figures (``tcs.plots.notes_*``).
    """
    tables = out / "tables"
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    notes: dict[str, list[str]] = {}
    matrix = read_table(tables / "s2_matrix.csv")
    maps = read_table(tables / "s3_maps.csv")
    runs = read_table(tables / "s4_offfacility_runs.csv")
    st = iter(FIGURE_STEMS)
    w: list[Path] = []
    _save_figure(
        decision_matrix_figure(matrix, read_table(tables / "designs.csv")), figdir, next(st), w
    )
    notes["fig01_decision_matrix"] = notes_matrix(matrix)
    _save_figure(
        ae_map_figure(maps, read_table(tables / "s3_finish_points.csv")), figdir, next(st), w
    )
    notes["fig02_kickplate_absorptance_emittance"] = notes_ae_map(maps)
    _save_figure(beta_figure(matrix), figdir, next(st), w)
    hist = read_table(tables / "s5c_orbit_histories.csv")
    _save_figure(
        orbit_history_figure(hist, read_table(tables / "s5c_intervals.csv")), figdir, next(st), w
    )
    notes["fig04_orbit_histories"] = notes_history(hist)
    _save_figure(strap_map_figure(maps), figdir, next(st), w)
    _save_figure(plate_map_figure(maps), figdir, next(st), w)
    _save_figure(emittance_map_figure(maps), figdir, next(st), w)
    _save_figure(mount_map_figure(maps), figdir, next(st), w)
    notes.update(notes_maps(maps))
    _save_figure(cold_survival_figure(runs), figdir, next(st), w)
    _save_figure(warm_survey_figure(runs), figdir, next(st), w)
    _save_figure(attitude_map_figure(runs), figdir, next(st), w)
    notes.update(notes_survey(runs))
    cool = read_table(tables / "s5a_cooldown.csv")
    _save_figure(cooldown_figure(cool), figdir, next(st), w)
    _save_figure(tray_map_figure(maps), figdir, next(st), w)
    flows = read_table(tables / "s5d_heat_flows.csv")
    _save_figure(heat_flow_figure(flows), figdir, next(st), w)
    screen = read_table(tables / "s1_screening.csv")
    _save_figure(tornado_figure(screen), figdir, next(st), w)
    power = read_table(tables / "s5b_power_on.csv")
    _save_figure(power_on_figure(power), figdir, next(st), w)
    notes.update(notes_simple(cool, maps, flows, screen, power))
    del matrix, maps, runs, hist, screen
    search = read_table(tables / "s6_search.csv")
    _save_figure(search_plate_figure(search), figdir, next(st), w)
    _save_figure(search_lever_figure(search), figdir, next(st), w)
    _save_figure(search_tradeoff_figure(search), figdir, next(st), w)
    notes.update(notes_search(search))
    duty = read_table(tables / "s7_duty_runs.csv")
    _save_figure(duty_curves_figure(duty), figdir, next(st), w)
    sust = read_table(tables / "s7_sustainable.csv")
    _save_figure(
        sustainable_figure(sust, read_table(tables / "s7_duty_fit.csv")), figdir, next(st), w
    )
    s7h = read_table(tables / "s7_histories.csv", "node", S7_HISTORY_NODES)
    s7i = read_table(tables / "s7_intervals.csv")
    for beta in (None, 0.0, 75.0):
        _save_figure(duty_transient_figure(s7h, s7i, duty, beta, sust), figdir, next(st), w)
    jet = read_table(tables / "s7_cold_jetson.csv")
    _save_figure(cold_power_figure(duty, jet), figdir, next(st), w)
    _save_figure(cold_history_figure(s7h, s7i, duty), figdir, next(st), w)
    start = read_table(tables / "s7_startup.csv")
    _save_figure(startup_figure(start), figdir, next(st), w)
    env = read_table(tables / "s7_env_change.csv", "node", S7_HISTORY_NODES)
    _save_figure(beta_step_figure(env), figdir, next(st), w)
    notes.update(notes_duty(duty, sust, jet, start, env))
    stems = list(FIGURE_STEMS)
    off_path = find_offnamed_table(tables)
    if off_path is not None:
        off_rows = read_table(off_path)
        _save_figure(offfacility_named_figure(off_rows), figdir, OPTIONAL_STEMS[0], w)
        notes[OPTIONAL_STEMS[0]] = notes_offnamed(off_rows)
        stems.append(OPTIONAL_STEMS[0])
    readme = figdir / "README.md"
    readme.write_text(figures_readme(notes, stems), encoding="ascii")
    w.append(readme)
    return w


def run_search(quick: bool, ex: Executor | None, tables: Path) -> dict[str, Any]:
    """Run S6 and write its tables.

    Inputs: quick (bool); ex (Executor | None); tables (Path).
    Outputs: dict, the summary section.
    """
    ss = quick_search_settings() if quick else full_search_settings()
    rows = design_search(ss, ex)
    write_table(tables / "s6_search.csv", SearchRow, rows)
    write_table(tables / "s6_top.csv", SearchRow, top_rows(rows, ss.n_top_table))
    section: dict[str, Any] = search_summary(rows)
    return section


def run_duty(quick: bool, ex: Executor | None, tables: Path) -> dict[str, Any]:
    """Run S7 and write its tables.

    Inputs: quick (bool); ex (Executor | None); tables (Path).
    Outputs: dict, the summary section.
    """
    st = duty_study(quick_duty_settings() if quick else full_duty_settings(), ex)
    write_table(tables / "s7_duty_runs.csv", DutyRow, st.runs)
    write_table(tables / "s7_sustainable.csv", SustainRow, st.sustain)
    write_table(tables / "s7_duty_fit.csv", FitRow, st.fits)
    write_table(tables / "s7_cold_jetson.csv", JetsonRow, st.jetson)
    write_table(tables / "s7_histories.csv", DutyHistoryRow, st.history)
    write_table(tables / "s7_intervals.csv", DutyIntervalRow, st.intervals)
    write_table(tables / "s7_startup.csv", StartupRow, st.startup)
    write_table(tables / "s7_startup_summary.csv", StartupSummaryRow, st.startup_summary)
    write_table(tables / "s7_env_change.csv", EnvChangeRow, st.env_change)
    write_table(tables / "s7_cold_report.csv", ColdReportRow, st.cold_report)
    write_table(tables / "s7_power_on.csv", PowerOnRow, st.power_on)
    write_table(tables / "s7_off_named.csv", OffNamedRow, st.off_named)
    write_table(tables / "s7_on_unpowered.csv", UnpoweredRow, st.unpowered)
    section: dict[str, Any] = duty_summary(st)
    return section


def _load_summary(path: Path) -> dict[str, Any]:
    """Read an existing summary file, or return an empty one.

    Inputs: path (Path). Outputs: dict.
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="ascii"))
    except OSError, ValueError:
        return {}
    return data if isinstance(data, dict) else {}


THREAD_ENV_VARS: tuple[str, ...] = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def make_executor(s: Settings, workers: int) -> Executor | None:
    """Return the process pool of a run, seeded with the cavity view factors.

    Inputs: s (Settings); workers (int), pool size (1 = no pool).
    Outputs: Executor | None (None runs everything in this process).
    Notes: each cavity geometry is ray-traced once, in parallel, and every worker of the
    study pool starts with all of them (``prime_view_factors``), so no worker traces rays.
    Numerical libraries are limited to one thread per worker to avoid oversubscription.
    """
    keys = view_factor_keys(s)
    if workers <= 1:
        prime_view_factors(tuple(view_factor_entry(k) for k in keys))
        return None
    for var in THREAD_ENV_VARS:
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=min(workers, len(keys))) as pool:
        entries = tuple(pool.map(view_factor_entry, keys))
    prime_view_factors(entries)
    return ProcessPoolExecutor(
        max_workers=workers, initializer=prime_view_factors, initargs=(entries,)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run the requested studies and write the results.

    Inputs: argv (Sequence[str] | None), command-line arguments without the program name.
    Outputs: int, process exit code (0 on success).
    """
    ap = argparse.ArgumentParser(description="Thermal coating decision study")
    ap.add_argument(
        "command",
        choices=(
            "screen",
            "matrix",
            "maps",
            "offfacility",
            "transients",
            "search",
            "duty",
            "plots",
            "all",
        ),
    )
    ap.add_argument("--quick", action="store_true", help="tiny version of every study")
    ap.add_argument("--workers", type=int, default=0, help="process pool size (1 = no pool)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = ap.parse_args(argv)
    s = quick_settings() if args.quick else full_settings()
    workers = args.workers if args.workers > 0 else (1 if args.quick else (os.cpu_count() or 1))
    out: Path = args.out
    cmd: str = args.command
    if cmd == "plots":
        files = run_plots(out)
        print(f"plots: {len(files)} files in {out / 'figures'}", flush=True)
        return 0
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "README.md").write_text(readme_text(), encoding="ascii")
    summary_path = out / "summary.json"
    summary = _load_summary(summary_path)
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    ex = make_executor(s, workers)
    try:
        runs: list[OffRunRow] | None = None
        steps = ("screen", "matrix", "maps", "offfacility", "transients", "search", "duty")
        for step in steps:
            if cmd not in (step, "all"):
                continue
            ts = time.perf_counter()
            if step == "screen":
                summary["S1_screening"] = run_screen(s, ex, tables)
            elif step == "matrix":
                summary["S2_matrix"] = run_matrix(s, ex, tables)
            elif step == "maps":
                summary["S3_maps"] = run_maps(s, ex, tables)
            elif step == "offfacility":
                summary["S4_offfacility"], runs = run_off(s, ex, tables)
            elif step == "transients":
                summary["S5_transients"] = run_transients(s, ex, tables, runs)
            elif step == "search":
                summary["S6_search"] = run_search(s.quick, ex, tables)
            else:
                summary["S7_duty"] = run_duty(s.quick, ex, tables)
            timings[step] = round(time.perf_counter() - ts, 1)
            print(f"{step}: {timings[step]} s", flush=True)
    finally:
        if ex is not None:
            ex.shutdown()
    meta = summary.get("metadata")
    meta_d: dict[str, Any] = meta if isinstance(meta, dict) else {}
    prev = meta_d.get("step_times_s")
    step_times: dict[str, Any] = prev if isinstance(prev, dict) else {}
    step_times.update(timings)
    meta_d.update(
        {
            "last_command": cmd,
            "last_run_time_s": round(time.perf_counter() - t0, 1),
            "step_times_s": step_times,
            "workers": workers,
            "settings": _settings_meta(s),
            "utilization_definition": UTILIZATION_DEFINITION,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    summary["metadata"] = meta_d
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=False), encoding="ascii")
    if cmd == "all":
        ts = time.perf_counter()
        run_plots(out)
        print(f"plots: {round(time.perf_counter() - ts, 1)} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
