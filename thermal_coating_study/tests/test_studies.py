"""Tests for the study layer (tcs.studies), the run_study entry point and the study hooks."""

import csv
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import run_study
from tcs.boundaries import (
    build_case,
    cached_face_fluxes,
    off_facility,
    solve_case_steady,
    summarize,
)
from tcs.env import (
    DEFAULT_ALTITUDE_M,
    ENV_COLD,
    ENV_HOT,
    axis_aligned_rotations,
    face_fluxes,
    orbit_period_s,
)
from tcs.finishes import fixed_finish_name, get_finish, optical
from tcs.payload import (
    LENS_NODES,
    P_JETSON_OTHER_W,
    P_JETSON_TRACKING_W,
    P_MOTOR_W,
    P_SWIR_CAMERA_W,
    P_VIS_CAMERA_W,
    DesignConfig,
    Pose,
    build_payload,
)
from tcs.studies import (
    BASELINE,
    BETA_GRID,
    CASE_B_HOT,
    CASE_C_COLD,
    LIMIT_HOT,
    LIMIT_SURVIVAL,
    LabeledSpec,
    OffRunRow,
    Side,
    SpecTask,
    a_off_spec,
    attitude_survey,
    b_hot_spec,
    c_cold_spec,
    design_registry,
    first_crossing_h,
    quick_settings,
    rows_from_solved,
    run_spec_task,
    solve_spec,
    utilization_of,
    worst_beta,
)
from tcs.types import CORNER_HOT, CORNER_NOMINAL, FinishState, OrbitCase, k_to_c

QUICK_DIR_KEY = "quick_out"


@pytest.fixture(scope="module")
def quick_out(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the quick study once and return its output directory."""
    out = tmp_path_factory.mktemp(QUICK_DIR_KEY)
    assert run_study.main(["all", "--quick", "--out", str(out)]) == 0
    return out


def test_quick_run_writes_every_table_with_documented_columns(quick_out: Path) -> None:
    """The quick path writes every table with the dataclass header and documented columns."""
    tables = quick_out / "tables"
    readme = (tables / "README.md").read_text(encoding="ascii")
    for file, cls, _ in run_study.TABLE_DOCS:
        path = tables / file
        assert path.exists(), file
        with path.open(encoding="ascii", newline="") as fh:
            header = next(csv.reader(fh))
            n_rows = sum(1 for _ in fh)
        assert header == [f.name for f in dataclasses.fields(cls)]
        assert n_rows > 0, file
        assert f"## {file}" in readme
        for col in header:
            assert run_study.column_doc(file, col)
            assert f"| {col} |" in readme
    summary = json.loads((quick_out / "summary.json").read_text(encoding="ascii"))
    for key in ("S1_screening", "S2_matrix", "S3_maps", "S4_offfacility", "S5_transients"):
        assert key in summary
    assert summary["metadata"]["settings"]["quick"] is True


def test_baseline_registry_matches_inputs() -> None:
    """The baseline design carries the GIVEN powers, finishes and 50 percent utilization."""
    d = design_registry()[0]
    assert d is BASELINE and d.name == "BASELINE"
    cfg = d.cfg
    assert cfg.port_kickplate_finish == "az93"
    assert cfg.starboard_kickplate_finish == "az93"
    assert cfg == DesignConfig()
    assert cfg.camera_strap_g_w_per_k is None  # model band around the GIVEN 0.2 W/K rating
    assert cfg.plate_exposed_area_m2 == 0.0
    assert d.mount_g_w_per_k == pytest.approx(0.05)
    h = d.hot_schedule
    assert utilization_of(h) == pytest.approx(0.5)
    assert h.imaging_min_per_orbit == pytest.approx(0.5 * orbit_period_s(DEFAULT_ALTITUDE_M) / 60.0)
    assert h.jetson_imaging_w == P_JETSON_TRACKING_W == 25.0
    assert h.jetson_idle_sun_w == P_JETSON_OTHER_W == 10.0
    assert h.vis_camera_w == P_VIS_CAMERA_W == 5.0
    assert h.swir_camera_w == P_SWIR_CAMERA_W == 5.0
    assert h.motor_imaging_w == P_MOTOR_W == 10.0
    full = h.power(True, True)
    assert full.total_w() == pytest.approx(50.0)
    c = d.cold_schedule
    assert c.imaging_min_per_orbit == 0.0
    assert c.jetson_idle_sun_w == c.jetson_eclipse_w == 10.0
    names = [x.name for x in design_registry()]
    assert len(names) == len(set(names))


def test_worst_beta_is_a_grid_member() -> None:
    """The worst-beta search returns a member of the beta grid for both on-facility cases."""
    s = dataclasses.replace(quick_settings(), betas=(-60.0, 0.0, 45.0))
    for case in (CASE_B_HOT, CASE_C_COLD):
        b = worst_beta(BASELINE, case, CORNER_NOMINAL, s)
        assert b in s.betas
    assert 70.0 not in BETA_GRID and len(BETA_GRID) == 13


def test_screening_row_reproduces_direct_solve() -> None:
    """A steady screening row equals a direct build_case plus solve_case_steady."""
    s = quick_settings()
    spec = b_hot_spec(BASELINE, CORNER_NOMINAL, 60.0)
    rows = run_spec_task(
        SpecTask((LabeledSpec(spec, "baseline", ""),), False, s, "S1", False, True)
    )
    cfg = DesignConfig(finish_state=FinishState.AGED, pose=Pose.OPERATING)
    model = build_payload(cfg, CORNER_NOMINAL)
    case = build_case(
        model,
        cfg,
        CORNER_NOMINAL,
        spec.boundary,
        OrbitCase(60.0, DEFAULT_ALTITUDE_M, ENV_HOT),
        BASELINE.hot_schedule,
        s.n_steps,
    )
    res = solve_case_steady(case)
    direct = {r.node: r.max_c for r in summarize(case, res).rows}
    assert rows
    for r in rows:
        assert r.limit_kind == LIMIT_HOT
        assert r.t_max_c == pytest.approx(direct[r.node], abs=1e-9)
        assert r.converged


def test_margins_have_the_right_sign() -> None:
    """Margins are positive inside a limit and match the raw difference."""
    s = quick_settings()
    hot_spec = b_hot_spec(BASELINE, CORNER_HOT, 75.0)
    hot = solve_spec(hot_spec, False, s)
    hot_rows = rows_from_solved(LabeledSpec(hot_spec, "", ""), hot, "t", False, False)
    assert hot_rows
    for r in hot_rows:
        assert r.margin_c == pytest.approx(r.limit_c - r.t_max_c)
        assert (r.margin_c > 0.0) == (r.t_max_c < r.limit_c)
    spec = c_cold_spec(BASELINE, CORNER_NOMINAL, -75.0)
    cold = solve_spec(spec, False, s)
    rows = rows_from_solved(LabeledSpec(spec, "", ""), cold, "t", False, False)
    surv = [r for r in rows if r.limit_kind == LIMIT_SURVIVAL]
    assert surv
    for r in surv:
        assert r.margin_c == pytest.approx(r.t_min_c - r.limit_c)
        assert (r.margin_c > 0.0) == (r.t_min_c > r.limit_c)
    assert spec.side is Side.COLD


def test_survey_with_one_attitude_equals_direct_solve() -> None:
    """An off-facility survey with one attitude equals a direct steady solve."""
    s = quick_settings()
    r = axis_aligned_rotations()[5]
    rows = attitude_survey(
        [("BASELINE", DesignConfig())],
        [("aa05", "axis", r)],
        (45.0,),
        [(False, CORNER_NOMINAL)],
        [False],
        s,
        None,
    )
    assert len(rows) == 1 and isinstance(rows[0], OffRunRow)
    cfg = DesignConfig(finish_state=FinishState.NEW, pose=Pose.STOWED)
    model = build_payload(cfg, CORNER_NOMINAL)
    bnd = off_facility(r, None)
    case = build_case(
        model,
        cfg,
        CORNER_NOMINAL,
        bnd,
        OrbitCase(45.0, DEFAULT_ALTITUDE_M, ENV_COLD),
        None,
        s.n_steps,
    )
    res = solve_case_steady(case)
    lens = min(k_to_c(float(res.temps_k[case.network.index(n)])) for n in LENS_NODES)
    assert rows[0].t_lens_min_c == pytest.approx(lens, abs=1e-9)
    spec = a_off_spec("BASELINE", DesignConfig(), CORNER_NOMINAL, 45.0, r, "aa05", False)
    assert solve_spec(spec, False, s).converged


def test_fixed_finish_override() -> None:
    """A fixed finish key resolves to the same absorptance and emittance everywhere."""
    name = fixed_finish_name(0.25, 0.8)
    fin = get_finish(name)
    for state in FinishState:
        for corner in (CORNER_NOMINAL, CORNER_HOT):
            o = optical(fin, state, corner)
            assert o.absorptance == pytest.approx(0.25)
            assert o.emittance == pytest.approx(0.8)
    with pytest.raises(ValueError):
        fixed_finish_name(1.2, 0.5)
    with pytest.raises(KeyError):
        get_finish("fixed:abc")
    cfg = DesignConfig(port_kickplate_finish=name)
    model = build_payload(cfg, CORNER_NOMINAL)
    port = next(e for e in model.exterior if e.name == "port_outer")
    assert port.optical.absorptance == pytest.approx(0.25)


def test_cached_face_fluxes_equal_direct() -> None:
    """The flux cache returns exactly the direct face_fluxes result."""
    normals = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.3, 0.9]])
    orbit = OrbitCase(30.0, DEFAULT_ALTITUDE_M, ENV_HOT)
    a = cached_face_fluxes(normals, orbit, 180)
    b = face_fluxes(normals, orbit, 180)
    c = cached_face_fluxes(normals.copy(), orbit, 180)
    assert c is a
    for fa, fb in (
        (a.solar_w_per_m2, b.solar_w_per_m2),
        (a.albedo_w_per_m2, b.albedo_w_per_m2),
        (a.earth_ir_w_per_m2, b.earth_ir_w_per_m2),
    ):
        assert np.array_equal(fa, fb)


def test_first_crossing_interpolates() -> None:
    """The crossing time is linearly interpolated and NaN when never reached."""
    t = np.array([0.0, 3600.0, 7200.0])
    y = np.array([0.0, -10.0, -30.0])
    assert first_crossing_h(t, y, -20.0, True) == pytest.approx(1.5)
    assert first_crossing_h(t, y, 5.0, True) == 0.0
    assert math.isnan(first_crossing_h(t, y, -40.0, True))


def test_imaging_windows_fit_and_clip() -> None:
    """Windows fit the sunlit arc, clip when too long, and ALT2 spans two orbits."""
    from tcs.duty_cycle import Pattern, imaging_windows, max_fitting_duty

    assert max_fitting_duty(Pattern.ONE, 75.0) == pytest.approx(1.0)
    fit0 = max_fitting_duty(Pattern.ONE, 0.0)
    assert 0.55 < fit0 < 0.65
    assert max_fitting_duty(Pattern.ALT2, 0.0) == pytest.approx(0.5 * fit0)
    w = imaging_windows(Pattern.ONE, 0.5, 0.0)
    assert w.fits and w.duty_actual == pytest.approx(0.5)
    clipped = imaging_windows(Pattern.ONE, 0.9, 0.0)
    assert not clipped.fits and clipped.duty_actual == pytest.approx(fit0)
    four = imaging_windows(Pattern.FOUR, 0.4, 30.0)
    assert len(four.windows) == 4 and four.duty_actual == pytest.approx(0.4)
    alt = imaging_windows(Pattern.ALT2, 0.25, 75.0)
    assert alt.period_s == pytest.approx(2.0 * orbit_period_s(DEFAULT_ALTITUDE_M))
    assert len(alt.windows) == 1 and alt.duty_actual == pytest.approx(0.25)


def test_duty_case_average_power() -> None:
    """The pattern schedule carries the expected orbit-average internal power."""
    from tcs.duty_cycle import Pattern, duty_case

    spec = b_hot_spec(BASELINE, CORNER_NOMINAL, 75.0)
    full = 50.0
    idle = 10.0 / 0.9
    for pat in (Pattern.ONE, Pattern.TWO, Pattern.ALT2):
        case, w = duty_case(spec, BASELINE.hot_schedule, pat, 0.5, 180)
        assert case.schedule.period_s == pytest.approx(w.period_s)
        expected = 0.5 * full + 0.5 * idle
        assert case.internal_power_w == pytest.approx(expected, rel=2e-3)


def test_sustainable_duty_interpolates() -> None:
    """The largest sustainable duty interpolates the worst margin to zero."""
    from tcs.duty_cycle import DutyRow, sustainable_duty

    def row(duty: float, margin: float) -> DutyRow:
        """Return a synthetic hot row."""
        return DutyRow(
            "S7-hot", CASE_B_HOT, "X", "NOMINAL", 0.0, "ONE", duty, duty, True, 0.6, 10.0,
            10.0, "vis_camera", 0.0, 0.0, 0.0, LIMIT_HOT, 45.0, margin, 0.0, 1.0, 0.0, 0.0,
            math.nan, 3, True,
        )  # fmt: skip

    r = sustainable_duty([row(0.0, 10.0), row(0.2, 4.0), row(0.4, -6.0)])
    assert r.limited_by == "hot_limit"
    assert r.sustainable_duty == pytest.approx(0.2 + 0.2 * 4.0 / 10.0)
    r2 = sustainable_duty([row(0.0, 10.0), row(0.6, 1.0)])
    assert r2.limited_by == "sunlit_arc" and r2.sustainable_duty == pytest.approx(0.6)
    r3 = sustainable_duty([row(0.0, -1.0), row(0.5, -9.0)])
    assert r3.limited_by == "hot_limit_at_idle" and r3.sustainable_duty == 0.0


def test_search_ranking_and_winners() -> None:
    """Ranking keeps only feasible designs and names the three winners."""
    from tcs.design_search import SearchDesign, _empty_row, rank_and_select

    rows = []
    for k, (area, hot, cold, warm) in enumerate(
        (
            (0.0, -3.0, 2.0, 40.0),
            (0.02, 1.0, 1.0, 50.0),
            (0.078, 6.0, 0.5, 58.0),
            (0.0, 9.0, -1.0, 30.0),
        )
    ):
        d = SearchDesign(
            "az93",
            "az93",
            "black_anodize",
            "black_anodize",
            "black_anodize",
            "az93",
            area,
            None,
            bool(k % 2),
        )
        r = _empty_row(d)
        r.stage2, r.hot_margin_c, r.cold_lens_margin_c, r.off_lens_max_c = True, hot, cold, warm
        rows.append(r)
    rank_and_select(rows)
    assert not rows[3].cold_ok and not rows[3].feasible and rows[3].rank == 0
    assert rows[0].cold_ok and not rows[0].hot_ok_at_ref_duty and not rows[0].feasible
    assert rows[1].feasible and rows[2].feasible
    assert "BEST_HOT" in rows[2].role
    assert "BEST_MIN_PLATE" in rows[1].role
    assert [r.rank for r in rows[:3]] == [3, 2, 1]
    assert rows[0].pareto_plate and rows[2].pareto_plate
    assert sum(1 for r in rows if "BEST_BALANCED" in r.role) == 1
    assert "BEST_STRAP_ASBUILT" in rows[2].role
    assert "BEST_COATINGS_ONLY" in rows[0].role


def test_quick_search_and_duty_tables(quick_out: Path) -> None:
    """The quick run writes the S6 winners and the S7 sustainable-duty table."""
    summary = json.loads((quick_out / "summary.json").read_text(encoding="ascii"))
    assert {"BEST_HOT", "BEST_MIN_PLATE", "BEST_BALANCED"} <= set(summary["S6_search"]["winners"])
    assert summary["S6_search"]["reference_duty"] == 0.5
    assert "kickplate_swap" in summary["S6_search"]["lever_summary"]
    assert "BASELINE" in summary["S7_duty"]["designs"]
    with (quick_out / "tables" / "s7_sustainable.csv").open(encoding="ascii") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["limited_by"] for r in rows)


def test_duty_case_window_edge_at_noon() -> None:
    """A window edge exactly at orbit noon keeps a valid schedule starting at 0."""
    from tcs.duty_cycle import Pattern, duty_case

    spec = b_hot_spec(BASELINE, CORNER_NOMINAL, 75.0)
    case, w = duty_case(spec, BASELINE.hot_schedule, Pattern.FOUR, 1.0, 180)
    assert case.schedule.t_s[0] == 0.0
    assert bool(np.all(np.diff(case.schedule.t_s) > 0.0))
    assert w.duty_actual == pytest.approx(1.0)


def test_sustainable_duty_reports_second_node() -> None:
    """The sustainable row names the governing and the second most limiting node."""
    from tcs.duty_cycle import DutyRow, sustainable_duty

    def row(duty: float, node: str, margin: float) -> DutyRow:
        """Return a synthetic hot row."""
        return DutyRow(
            "S7-hot", CASE_B_HOT, "X", "HOT", 0.0, "ONE", duty, duty, True, 0.6, 10.0, 10.0,
            node, 0.0, 0.0, 0.0, LIMIT_HOT, 45.0, margin, 0.0, 1.0, 0.0, 0.0, math.nan, 3,
            True,
        )  # fmt: skip

    rows = [
        row(0.0, "vis_camera", 10.0),
        row(0.4, "vis_camera", -10.0),
        row(0.0, "motor_stator", 12.0),
        row(0.4, "motor_stator", -4.0),
    ]
    r = sustainable_duty(rows)
    assert r.sustainable_duty == pytest.approx(0.2)
    assert r.governing_node == "vis_camera" and r.governing_margin_c == pytest.approx(0.0)
    assert r.second_node == "motor_stator" and r.second_margin_c == pytest.approx(4.0)


def test_core_set_and_az93_preference() -> None:
    """Core designs are the black-assembly, low-alpha Jetson, no-pipe ones; AZ-93 is preferred."""
    from tcs.design_search import SearchDesign, _empty_row, is_core, select_roles

    def d(port: str, jet: str, asm: str, pipe: bool) -> SearchDesign:
        """Return a factorial point."""
        return SearchDesign(port, port, jet, "black_anodize", asm, "az93", 0.078, 0.8, pipe)

    assert is_core(d("az93", "az93", "black_anodize", False))
    assert is_core(d("az93", "silver_teflon_10mil", "black_anodize", False))
    assert not is_core(d("az93", "black_anodize", "black_anodize", False))
    assert not is_core(d("az93", "az93", "chromate", False))
    assert not is_core(d("az93", "az93", "black_anodize", True))
    best = _empty_row(d("silver_teflon_10mil", "silver_teflon_10mil", "black_anodize", False))
    alt = _empty_row(d("az93", "az93", "black_anodize", False))
    for r, hot in ((best, 4.3), (alt, 3.9)):
        r.stage2, r.cold_ok, r.hot_margin_c, r.cold_lens_margin_c = True, True, hot, 1.0
        r.balanced_score_c = min(hot, 1.0)
    roles = {c.role: c for c in select_roles([best, alt])}
    hot_role = roles["BEST_HOT"]
    assert hot_role.chosen is alt and hot_role.best is best and hot_role.az93_preferred
    alt.hot_margin_c = 3.7
    assert select_roles([best, alt])[0].chosen is best
