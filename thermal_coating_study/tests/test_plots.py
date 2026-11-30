"""Tests for tcs.plots and the run_study plots subcommand."""

import shutil
from pathlib import Path

import run_study
from matplotlib.figure import Figure
from tcs import plots

Row = dict[str, str]
NODES = (
    "vis_lens_front",
    "vis_lens_barrel",
    "swir_lens",
    "vis_camera",
    "swir_camera",
    "motor_stator",
    "jetson",
    "kick_port_jetson",
)


def _result(
    study: str,
    case: str,
    design: str,
    corner: str,
    beta: float,
    node: str,
    temp: float,
    var: tuple[str, str, str, str],
) -> Row:
    """Build one ResultRow-shaped CSV row."""
    hot = case in ("B-HOT", "A-OFF-WARM")
    kind = "hot_operating" if hot else "cold_survival"
    limit = 45.0 if hot else -20.0
    margin = limit - temp if hot else temp - limit
    return {
        "study": study,
        "case": case,
        "design": design,
        "corner": corner,
        "env": "HOT" if hot else "COLD",
        "beta_deg": f"{beta:g}",
        "attitude": "XVV_POS",
        "variable": var[0],
        "value": var[1],
        "variable2": var[2],
        "value2": var[3],
        "node": node,
        "t_min_c": f"{temp - 3:g}",
        "t_max_c": f"{temp:g}",
        "t_mean_c": f"{temp - 1:g}",
        "limit_kind": kind,
        "limit_c": f"{limit:g}",
        "margin_c": f"{margin:g}",
        "delta_c": "",
        "q_facility_conducted_w": "0.5",
        "q_facility_total_w": "1.0",
        "solver": "cyclic",
        "converged": "true",
    }


def _matrix_rows() -> list[Row]:
    """Small decision-matrix table."""
    rows: list[Row] = []
    for design in ("BASELINE", "ST10"):
        for case, t0 in (
            ("B-HOT", 50.0),
            ("C-COLD", -10.0),
            ("A-OFF", -60.0),
            ("A-OFF-WARM", 20.0),
        ):
            for corner, dt in (("COLD", -2.0), ("NOMINAL", 0.0), ("HOT", 2.0)):
                for beta in (-75.0, 0.0, 75.0):
                    for k, node in enumerate(NODES):
                        rows.append(
                            _result(
                                "S2",
                                case,
                                design,
                                corner,
                                beta,
                                node,
                                t0 + dt + k + beta / 50.0,
                                ("", "", "", ""),
                            )
                        )
    return rows


def _design_rows() -> list[Row]:
    """Small design registry."""
    base = {f: "az93" for f in plots.EXTERIOR_FIELD_NODES}
    st10 = dict(
        base,
        port_kickplate_finish="silver_teflon_10mil",
        starboard_kickplate_finish="silver_teflon_10mil",
    )
    return [
        dict(base, design="BASELINE", description="AZ-93; baseline"),
        dict(st10, design="ST10", description="silver Teflon 10 mil"),
    ]


def _map_rows() -> list[Row]:
    """Small design-map table with every study."""
    rows: list[Row] = []
    grids = (
        (
            "S3i",
            "BASELINE",
            "camera_strap_g_w_per_k",
            ("0.1", "1"),
            "imaging_min_per_orbit",
            ("15", "inf"),
            ("B-HOT",),
        ),
        (
            "S3ii",
            "az93",
            "plate_exposed_area_m2",
            ("0", "0.04"),
            "imaging_min_per_orbit",
            ("15", "46.38"),
            ("B-HOT",),
        ),
        (
            "S3iii",
            "BASELINE",
            "kickplate_absorptance",
            ("0.1", "0.5", "0.8"),
            "kickplate_emittance",
            ("0.6", "0.9"),
            ("B-HOT", "C-COLD"),
        ),
        (
            "S3iv",
            "BASELINE",
            "assembly_emittance",
            ("0.1", "0.9"),
            "cavity_emittance",
            ("0.1", "0.9"),
            ("B-HOT", "C-COLD"),
        ),
        (
            "S3v",
            "BASELINE",
            "mount_g_w_per_k",
            ("0", "1"),
            "facility_c",
            ("0", "30"),
            ("B-HOT", "C-COLD"),
        ),
        (
            "S3vi",
            "BASELINE",
            "tray_g_w_per_k",
            ("0.1", "1"),
            "tray_finish",
            ("az93", "polished_al"),
            ("A-OFF", "A-OFF-WARM"),
        ),
    )
    for study, design, xv, xs, yv, ys, cases in grids:
        for case in cases:
            t0 = 40.0 if case in ("B-HOT", "A-OFF-WARM") else -25.0
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    for node in NODES:
                        rows.append(
                            _result(
                                study,
                                case,
                                design,
                                "NOMINAL",
                                75.0,
                                node,
                                t0 + 6 * i + 4 * j,
                                (xv, x, yv, y),
                            )
                        )
            if study == "S3vi":
                rows.append(
                    _result(
                        study,
                        case,
                        design,
                        "NOMINAL",
                        0.0,
                        "swir_lens",
                        t0,
                        ("tray", "none", "", ""),
                    )
                )
    return rows


def _finish_rows() -> list[Row]:
    """Finish band points."""
    return [
        {"finish": "az93", "state": s, "level": lv, "absorptance": a, "emittance": "0.9"}
        for s, a0 in (("NEW", 0.15), ("AGED", 0.16))
        for lv, a in (("COLD", f"{a0 - 0.02:g}"), ("NOMINAL", f"{a0:g}"), ("HOT", f"{a0 + 0.02:g}"))
    ]


def _off_runs() -> list[Row]:
    """Small off-facility survey."""
    rows: list[Row] = []
    for fs in ("BASELINE", "ST10"):
        for tray in ("adiabatic", "tray"):
            for env, corner in (
                ("COLD", "NOMINAL"),
                ("COLD", "COLD"),
                ("HOT", "NOMINAL"),
                ("HOT", "HOT"),
            ):
                for b in (-75.0, 0.0, 75.0):
                    for a in range(4):
                        t = -60.0 + 10 * a + b / 10 + (30.0 if env == "HOT" else 0.0)
                        rows.append(
                            {
                                "finish_set": fs,
                                "tray": tray,
                                "env": env,
                                "corner": corner,
                                "beta_deg": f"{b:g}",
                                "attitude": f"aa{a:02d}",
                                "attitude_kind": "axis",
                                "face_nadir": "+z_aperture",
                                "face_zenith": "-z_plate",
                                "face_sun_normal": "-y_port",
                                "face_ram": "+x_cover",
                                "t_lens_min_c": f"{t:g}",
                                "t_lens_max_c": f"{t + 1:g}",
                                "converged": "true",
                            }
                        )
    return rows


def _cool_rows() -> list[Row]:
    """Cooldown rows."""
    return [
        {
            "finish_set": "BASELINE",
            "tray": tray,
            "corner": "NOMINAL",
            "point": "coldest",
            "attitude": "aa01",
            "beta_deg": "75",
            "start_c": "20",
            "hours_to_m20": "2",
            "hours_to_m30": "3",
            "hours_to_m40": "",
            "hours_to_m50": "",
            "lens_end_c": "-35",
            "duration_h": "6",
            "lens_steady_c": "-36",
        }
        for tray in ("adiabatic", "tray")
    ]


def _flow_rows() -> list[Row]:
    """Heat-flow rows that balance."""
    flows = {
        "power:internal": 10.0,
        "env:absorbed": 5.0,
        "ext:port_outer": 8.0,
        "ext:port_edge_z": 1.0,
        "open:open_z": 5.0,
        "mount": 1.0,
        "cond:mount": 1.0,
        "cond:jetson_tim": 7.0,
        "facility_total": 1.5,
    }
    return [
        {
            "case": c,
            "design": "BASELINE",
            "corner": "NOMINAL",
            "beta_deg": "75",
            "flow": f,
            "q_mean_w": f"{q:g}",
            "q_min_w": f"{q - 1:g}",
            "q_max_w": f"{q + 1:g}",
            "converged": "true",
        }
        for c in ("B-HOT", "C-COLD")
        for f, q in flows.items()
    ]


def _screen_rows() -> list[Row]:
    """Screening rows with a baseline and two variables."""
    rows: list[Row] = []
    for case, t0 in (("B-HOT", 50.0), ("C-COLD", -10.0)):
        rows.append(
            _result(
                "S1", case, "BASELINE", "NOMINAL", 75.0, "vis_camera", t0, ("baseline", "", "", "")
            )
        )
        for var, vals in (("imaging_min_per_orbit", ("0", "inf")), ("env_set", ("COLD",))):
            for k, v in enumerate(vals):
                r = _result(
                    "S1",
                    case,
                    "BASELINE",
                    "NOMINAL",
                    75.0,
                    "vis_camera",
                    t0 + 5 - 10 * k,
                    (var, v, "", ""),
                )
                r["delta_c"] = f"{5 - 10 * k:g}"
                rows.append(r)
    return rows


def _power_rows() -> list[Row]:
    """Power-on rows."""
    return [
        {
            "design": d,
            "corner": "NOMINAL",
            "beta_deg": "-60",
            "jetson_w": "25",
            "lens_start_c": "-30",
            "motor_start_c": "-31",
            "vis_camera_start_c": "-30",
            "hours_lens_m20": "1.3",
            "hours_motor_m20": "1.0",
            "hours_vis_camera_m5": "2.7",
            "lens_end_c": "10",
            "motor_end_c": "12",
            "vis_camera_end_c": "11",
            "duration_h": "24",
        }
        for d in ("BASELINE", "BEST")
    ]


def _history() -> tuple[list[Row], list[Row]]:
    """Orbit history and interval rows."""
    hist = [
        {
            "case": c,
            "design": d,
            "beta_deg": "0",
            "t_s": f"{t:g}",
            "node": n,
            "temp_c": f"{20 + t / 1000:g}",
            "sunlit": "1",
            "imaging": "0",
            "converged": "true",
        }
        for c in ("B-HOT", "C-COLD")
        for d in ("BASELINE", "BEST")
        for n in NODES
        for t in (0.0, 2000.0, 4000.0)
    ]
    ivals = [
        {
            "case": "B-HOT",
            "design": "BASELINE",
            "beta_deg": "0",
            "kind": "eclipse",
            "t_start_s": "1700",
            "t_end_s": "3800",
        }
    ]
    return hist, ivals


def test_every_figure_builds_from_synthetic_rows() -> None:
    """Every plotting function returns a Figure from a small synthetic input."""
    maps = _map_rows()
    runs = _off_runs()
    hist, ivals = _history()
    figs = [
        plots.decision_matrix_figure(_matrix_rows(), _design_rows()),
        plots.ae_map_figure(maps, _finish_rows()),
        plots.beta_figure(_matrix_rows()),
        plots.orbit_history_figure(hist, ivals),
        plots.strap_map_figure(maps),
        plots.plate_map_figure(maps),
        plots.emittance_map_figure(maps),
        plots.mount_map_figure(maps),
        plots.cold_survival_figure(runs),
        plots.warm_survey_figure(runs),
        plots.attitude_map_figure(runs),
        plots.cooldown_figure(_cool_rows()),
        plots.tray_map_figure(maps),
        plots.heat_flow_figure(_flow_rows()),
        plots.tornado_figure(_screen_rows()),
        plots.power_on_figure(_power_rows()),
    ]
    assert len(figs) == 16
    for fig in figs:
        assert isinstance(fig, Figure)
        fig.canvas.draw()


def test_every_figure_builds_from_empty_rows() -> None:
    """Empty tables give a Figure that states the missing data, not an error."""
    figs = [
        plots.decision_matrix_figure([], []),
        plots.ae_map_figure([], []),
        plots.beta_figure([]),
        plots.orbit_history_figure([], []),
        plots.strap_map_figure([]),
        plots.plate_map_figure([]),
        plots.emittance_map_figure([]),
        plots.mount_map_figure([]),
        plots.cold_survival_figure([]),
        plots.warm_survey_figure([]),
        plots.attitude_map_figure([]),
        plots.cooldown_figure([]),
        plots.tray_map_figure([]),
        plots.heat_flow_figure([]),
        plots.tornado_figure([]),
        plots.power_on_figure([]),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)


def test_finish_color_mapping_is_stable() -> None:
    """Each finish keeps its color, and finish-only designs share it."""
    assert plots.finish_color("az93") == "#0072b2"
    assert plots.finish_color("silver_teflon_10mil") == "#e69f00"
    assert plots.finish_color("silver_teflon_5mil") == "#56b4e9"
    assert plots.finish_color("clear_anodize") == "#009e73"
    assert plots.finish_color("black_anodize") == "#a8326e"
    for design, finish in plots.DESIGN_FINISH.items():
        assert plots.design_color(design) == plots.finish_color(finish)
    assert len(set(plots.FINISH_COLORS.values())) == len(plots.FINISH_COLORS)
    assert plots.design_color("BEST") not in plots.FINISH_COLORS.values()


def _search_rows(new_columns: bool) -> list[Row]:
    """Small design-search table, with the new or the old feasibility columns."""
    rows: list[Row] = []
    k = 0
    for port in ("az93", "silver_teflon_10mil"):
        for cav in ("black_anodize", "polished_al"):
            for area in ("0", "0.04"):
                for strap in ("", "0.8"):
                    k += 1
                    hot = -5.0 + 100 * float(area) + (2.0 if strap else 0.0)
                    r: Row = {
                        "design_key": f"d{k}",
                        "port_kickplate_finish": port,
                        "starboard_kickplate_finish": "az93",
                        "jetson_outer_finish": "black_anodize",
                        "cavity_finish": cav,
                        "assembly_finish": "black_anodize",
                        "cover_finish": "az93",
                        "plate_exposed_area_m2": area,
                        "camera_strap_g_w_per_k": strap,
                        "heat_pipe": "false",
                        "hot_margin_steady_c": f"{hot + 6:g}",
                        "cold_lens_margin_steady_c": f"{3 - hot / 4:g}",
                        "off_lens_min_c": f"{-70 - hot:g}",
                        "off_lens_max_c": f"{30 - hot:g}",
                        "stage2": "true" if k % 2 else "false",
                        "hot_margin_c": f"{hot:g}" if k % 2 else "",
                        "cold_lens_margin_c": f"{2 - hot / 4:g}" if k % 2 else "",
                        "role": "BEST_HOT" if k == 15 else "",
                    }
                    if new_columns:
                        r["cold_ok"] = "true" if hot < 4 else "false"
                        r["hot_ok_at_ref_duty"] = "true" if hot >= 0 else "false"
                    else:
                        r["feasible"] = "true" if hot < 4 else "false"
                    rows.append(r)
    return rows


def _duty_runs() -> list[Row]:
    """Small S7 duty-run table (hot and cold)."""
    rows: list[Row] = []
    for d in ("BASELINE", "BEST_X"):
        for corner, dt in (("COLD", -3.0), ("NOMINAL", 0.0), ("HOT", 3.0)):
            for beta in (0.0, 75.0):
                cap = 0.61 if beta == 0.0 else 1.0
                for duty in (0.0, 0.25, 0.5, 0.75):
                    act = min(duty, cap)
                    for node in NODES:
                        t = 20 + 40 * act + dt + (10 if d == "BASELINE" else 0)
                        r = _result("S7-hot", "B-HOT", d, corner, beta, node, t, ("", "", "", ""))
                        r.update(
                            {
                                "pattern": "ONE",
                                "duty": f"{duty:g}",
                                "duty_actual": f"{act:g}",
                                "max_fitting_duty": f"{cap:g}",
                                "jetson_sun_w": "10",
                                "jetson_eclipse_w": "10",
                            }
                        )
                        rows.append(r)
            for ps, pe in ((0, 0), (10, 10), (20, 20), (10, 20)):
                for node in NODES:
                    t = -30 + 1.5 * (ps + pe) / 2 + dt
                    r = _result("S7-cold", "C-COLD", d, corner, -60.0, node, t, ("", "", "", ""))
                    r.update(
                        {
                            "pattern": "ONE",
                            "duty": "0",
                            "duty_actual": "0",
                            "max_fitting_duty": "0.74",
                            "jetson_sun_w": f"{ps:g}",
                            "jetson_eclipse_w": f"{pe:g}",
                        }
                    )
                    rows.append(r)
    return rows


def _s7_tables() -> dict[str, list[Row]]:
    """Every small S7 table keyed by name."""
    sust: list[Row] = []
    for i, d in enumerate(("BASELINE", "BEST_X")):
        for c in ("COLD", "NOMINAL", "HOT"):
            for b in (0.0, 75.0):
                for p in ("ONE", "TWO") if b == 75.0 else ("ONE",):
                    sust.append(
                        {
                            "design": d,
                            "corner": c,
                            "beta_deg": f"{b:g}",
                            "pattern": p,
                            "sustainable_duty": f"{0.3 + 0.1 * i:g}",
                            "limited_by": "hot_limit",
                            "max_fitting_duty": "1",
                        }
                    )
    fit = [
        {"beta_deg": f"{b:g}", "pattern": "ONE", "max_fitting_duty": f"{c:g}"}
        for b, c in ((0.0, 0.61), (75.0, 1.0))
    ]
    hist: list[Row] = []
    ivals: list[Row] = []
    for case, beta in (("B-HOT", 0.0), ("B-HOT", 75.0), ("C-COLD", -60.0)):
        for d in ("BASELINE", "BEST_X"):
            for duty in (0.25, 0.5, 0.4):
                for node in sorted(plots.S7_HISTORY_NODES):
                    for t in (0.0, 2000.0, 4000.0):
                        hist.append(
                            {
                                "case": case,
                                "design": d,
                                "beta_deg": f"{beta:g}",
                                "pattern": "ONE",
                                "duty": f"{duty:g}",
                                "duty_actual": f"{duty:g}",
                                "t_s": f"{t:g}",
                                "node": node,
                                "temp_c": f"{20 + t / 400:g}",
                            }
                        )
                ivals.append(
                    {
                        "case": case,
                        "design": d,
                        "beta_deg": f"{beta:g}",
                        "pattern": "ONE",
                        "duty": f"{duty:g}",
                        "kind": "imaging",
                        "t_start_s": "0",
                        "t_end_s": "1000",
                    }
                )
    jet = [
        {
            "design": d,
            "corner": "NOMINAL",
            "beta_deg": "-60",
            "criterion": c,
            "min_jetson_w": "8",
        }
        for d in ("BASELINE", "BEST_X")
        for c in ("lens_above_-20", "vis_camera_above_-5")
    ]
    start = [
        {
            "design": d,
            "corner": "NOMINAL",
            "beta_deg": "75",
            "orbit": f"{o}",
            "node": n,
            "t_max_c": f"{40 - 10 / o:g}",
            "t_min_c": "20",
            "cyclic_t_max_c": "40",
        }
        for d in ("BASELINE", "BEST_X")
        for o in (1, 2, 3)
        for n in NODES
    ]
    env = [
        {
            "design": "BEST_X",
            "duty": "0.5",
            "t_s": f"{t:g}",
            "orbit": "1",
            "beta_deg": f"{15 * (t // 6000):g}",
            "node": n,
            "temp_c": f"{30 + t / 1000:g}",
            "sunlit": "0" if (t // 2000) % 3 == 1 else "1",
            "imaging": "1",
        }
        for t in range(0, 20000, 1000)
        for n in sorted(plots.S7_HISTORY_NODES)
    ]
    return {
        "sust": sust,
        "fit": fit,
        "hist": hist,
        "ivals": ivals,
        "jet": jet,
        "start": start,
        "env": env,
    }


def test_s6_s7_figures_build_from_synthetic_rows() -> None:
    """The design-search and duty-cycle figures build from small tables of either schema."""
    t = _s7_tables()
    runs = _duty_runs()
    figs = [
        plots.search_plate_figure(_search_rows(True)),
        plots.search_plate_figure(_search_rows(False)),
        plots.search_lever_figure(_search_rows(True)),
        plots.search_tradeoff_figure(_search_rows(False)),
        plots.duty_curves_figure(runs),
        plots.sustainable_figure(t["sust"], t["fit"]),
        plots.duty_transient_figure(t["hist"], t["ivals"], runs, None),
        plots.duty_transient_figure(t["hist"], t["ivals"], runs, 75.0, t["sust"]),
        plots.cold_power_figure(runs, t["jet"]),
        plots.cold_history_figure(t["hist"], t["ivals"], runs),
        plots.startup_figure(t["start"]),
        plots.beta_step_figure(t["env"]),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        fig.canvas.draw()


def test_s6_s7_figures_build_from_empty_rows() -> None:
    """Empty S6 and S7 tables give a Figure, not an error."""
    figs = [
        plots.search_plate_figure([]),
        plots.search_lever_figure([]),
        plots.search_tradeoff_figure([]),
        plots.duty_curves_figure([]),
        plots.sustainable_figure([], []),
        plots.duty_transient_figure([], [], [], None),
        plots.cold_power_figure([], []),
        plots.cold_history_figure([], [], []),
        plots.startup_figure([]),
        plots.beta_step_figure([]),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)


def test_feasibility_columns_old_and_new() -> None:
    """The cold criterion reads cold_ok when present and feasible otherwise."""
    assert plots.cold_ok({"cold_ok": "true", "feasible": "false"})
    assert not plots.cold_ok({"feasible": "false"})
    assert plots.hot_ok({"hot_ok_at_ref_duty": "true", "hot_margin_c": "-1"})
    assert plots.hot_ok({"hot_margin_c": "0.5"})


def test_design_colors_are_stable() -> None:
    """Named designs keep their colors; unknown designs get a fixed neutral."""
    assert plots.design_color("BEST_HOT") == "#d55e00"
    assert plots.design_color("NEW_DESIGN") == plots.design_color("NEW_DESIGN")
    assert plots.design_color("NEW_DESIGN") in plots.EXTRA_DESIGN_COLORS
    assert plots.design_style("BASELINE") == "-"


def test_paired_effects_cover_jetson_face_when_present() -> None:
    """Paired finish effects are found per lever and the cyclic ones only where evaluated."""
    rows = _search_rows(True)
    eff = plots.paired_effects(rows, "port_kickplate_finish")
    assert eff["hot_margin_steady_c"]
    assert all(abs(v) < 1e-9 for v in eff["hot_margin_steady_c"])
    jet = [dict(r, jetson_outer_finish="silver_teflon_10mil") for r in rows] + [
        dict(r, jetson_outer_finish="az93", hot_margin_steady_c="0") for r in rows
    ]
    assert plots.paired_effects(jet, "jetson_outer_finish")["hot_margin_steady_c"]
    assert not plots.paired_effects(rows, "jetson_outer_finish")["hot_margin_steady_c"]


def test_offfacility_named_figure_and_notes() -> None:
    """Figure 16 builds from a table with either column naming, and its notes list designs."""
    rows = [
        {
            "design": d,
            "corner": c,
            "tray": t,
            "env": e,
            "t_lens_min_c": f"{-70 + i:g}",
            "t_lens_max_c": f"{30 + i:g}",
        }
        for i, d in enumerate(("BASELINE", "BEST_X"))
        for c in ("COLD", "NOMINAL", "HOT")
        for t in ("adiabatic", "tray")
        for e in ("COLD", "HOT")
    ]
    fig = plots.offfacility_named_figure(rows)
    fig.canvas.draw()
    assert isinstance(plots.offfacility_named_figure([]), Figure)
    notes = plots.notes_offnamed(rows)
    assert len(notes) == 2 and notes[0].startswith("BASELINE")


def test_readme_numbers_come_from_the_rows() -> None:
    """The figure README is generated and its numbers follow the input rows."""
    t = _s7_tables()
    runs = _duty_runs()
    notes = plots.notes_duty(runs, t["sust"], t["jet"], t["start"], t["env"])
    notes.update(plots.notes_search(_search_rows(True)))
    notes["fig01_decision_matrix"] = plots.notes_matrix(_matrix_rows())
    text = plots.figures_readme(notes, plots.FIGURE_STEMS)
    assert text.startswith("# Figures")
    for stem in plots.FIGURE_STEMS:
        assert f"## {stem}" in text
    assert "BEST_HOT" in text
    assert all(ord(ch) < 128 for ch in text)


def test_num_parses_cells() -> None:
    """Empty, inf and numeric cells parse as expected."""
    assert plots.num("1.5") == 1.5
    assert plots.num("inf", 92.8) == 92.8
    assert plots.num("") != plots.num("")


def test_plots_subcommand_writes_every_file(tmp_path: Path) -> None:
    """The plots subcommand writes a PNG and an SVG per figure from the quick tables."""
    out = tmp_path / "results"
    assert run_study.main(["all", "--quick", "--out", str(out)]) == 0
    figdir = out / "figures"
    shutil.rmtree(figdir)
    assert run_study.main(["plots", "--out", str(out)]) == 0
    for stem in plots.FIGURE_STEMS:
        for ext in ("png", "svg"):
            path = figdir / f"{stem}.{ext}"
            assert path.exists() and path.stat().st_size > 1000, path
