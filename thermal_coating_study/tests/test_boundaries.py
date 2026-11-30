"""Tests for tcs.boundaries: case assembly, energy balance, symmetry, reference values."""

import math
from dataclasses import replace

import numpy as np
import pytest
from tcs.boundaries import (
    FACILITY_NODE,
    NO_VIEW,
    TRAY_NODE,
    BoundaryCase,
    CaseModel,
    OperatingSchedule,
    TrayConfig,
    axis_aligned_extremes,
    build_case,
    default_tray,
    energy_check,
    facility_plane_view,
    full_operation,
    heat_flows,
    off_facility,
    on_facility_baseline,
    on_facility_research_alternative,
    solve_case_steady,
    solve_case_steady_branches,
    summarize,
    tray_plane_view,
    view_shares,
)
from tcs.env import (
    DEFAULT_ALTITUDE_M,
    ENV_COLD,
    ENV_HOT,
    ENV_NOMINAL,
    axis_aligned_rotations,
    earth_view_factor,
)
from tcs.network import radiation_flows
from tcs.payload import DesignConfig, PayloadModel, Pose, build_payload
from tcs.radiation import perpendicular_rect_view_factor
from tcs.solve import solve_cyclic, solve_steady, solve_steady_branches
from tcs.types import (
    CORNER_HOT,
    CORNER_NOMINAL,
    FinishState,
    Level,
    OrbitCase,
    SteadyResult,
    c_to_k,
)

ALT = DEFAULT_ALTITUDE_M
N_STEPS = 72
UNIFORM_AZ93 = DesignConfig(
    port_kickplate_finish="az93",
    starboard_kickplate_finish="az93",
    backstop_finish="az93",
    edge_finish="az93",
    cover_finish="az93",
    plate_finish="az93",
    cavity_finish="az93",
    assembly_finish="az93",
    jetson_outer_finish="az93",
    motor_outer_finish="az93",
    pose=Pose.STOWED,
)


def _steady(case: CaseModel) -> SteadyResult:
    """Solve a case at its orbit-average loads."""
    res = solve_steady(case.network, case.steady_loads_w)
    assert res.converged
    return res


def _payload_temps(case: CaseModel, res: SteadyResult) -> dict[str, float]:
    """Return node temperatures by name."""
    names = case.network.node_names()
    return {n: float(t) for n, t in zip(names, res.temps_k, strict=True)}


def _mirror_model(model: PayloadModel) -> PayloadModel:
    """Return the payload mirrored in body y (port and starboard faces swapped)."""
    flip = np.array([1.0, -1.0, 1.0])
    ext = tuple(replace(s, normal_body=s.normal_body * flip) for s in model.exterior)
    ops = tuple(replace(o, normal_body=o.normal_body * flip) for o in model.openings)
    return replace(model, exterior=ext, openings=ops)


def _mirror_boundary(b: BoundaryCase) -> BoundaryCase:
    """Return a boundary with the +y and -y fractions swapped."""
    px, mx, py, my, pz, mz = b.blocked
    qx, nx, qy, ny, qz, nz = b.plane_view
    return replace(b, blocked=(px, mx, my, py, pz, mz), plane_view=(qx, nx, ny, qy, qz, nz))


def _hot_case(g: float) -> tuple[CaseModel, SteadyResult]:
    """Build and solve the beta +75 full-power aged hot case at a mount conductance."""
    cfg = DesignConfig(finish_state=FinishState.AGED)
    model = build_payload(cfg, CORNER_HOT)
    bnd = on_facility_baseline(True, mount_g_w_per_k=g)
    case = build_case(
        model, cfg, CORNER_HOT, bnd, OrbitCase(75.0, ALT, ENV_HOT), full_operation(), N_STEPS
    )
    return case, solve_case_steady(case)


def test_steady_energy_balance_full_case() -> None:
    """A full powered case balances: loads equal radiation plus heat into the facility."""
    case, res = _hot_case(0.05)
    bal = energy_check(case, res)
    assert abs(bal.imbalance_w) < 1e-6
    flows = heat_flows(case, res.temps_k, res.switch_on)
    out = sum(v for k, v in flows.items() if k.startswith(("ext:", "open:"))) + flows["mount"]
    assert out == pytest.approx(bal.load_w, abs=1e-6)
    assert bal.load_w > 50.0


def test_isolated_baseline_and_mount_labels() -> None:
    """Baseline mount is isolated 0.05 W/K; 1 W/K and above is labelled as a variant."""
    assert on_facility_baseline(True).mount_g_w_per_k == pytest.approx(0.05)
    assert on_facility_research_alternative(Level.NOM).mount_g_w_per_k == pytest.approx(0.05)
    labels = {}
    for g in (0.0, 0.05, 1.0, 5.0):
        case, res = _hot_case(g)
        labels[g] = case.mount_label
        fac = summarize(case, res).facility
        flows = heat_flows(case, res.temps_k, res.switch_on)
        plate = float(res.temps_k[case.network.index("plate")])
        assert fac.conducted_mean_w == pytest.approx(g * (plate - c_to_k(30.0)), abs=1e-9)
        assert fac.conducted_mean_w == pytest.approx(flows["mount"], abs=1e-9)
        assert fac.total_mean_w == pytest.approx(flows["facility_total"], abs=1e-9)
        assert fac.total_mean_w > fac.conducted_mean_w
        assert fac.above_allowance == (abs(fac.conducted_mean_w) > 5.0)
    assert labels == {
        0.0: "adiabatic",
        0.05: "isolated",
        1.0: "needs facility allowance",
        5.0: "needs facility allowance",
    }


def test_hardware_defaults_per_factory() -> None:
    """Hot and cold baselines get +50 C and -50 C hardware; an explicit value is kept."""
    assert on_facility_baseline(True).hardware_sink_k == pytest.approx(c_to_k(50.0))
    assert on_facility_baseline(False).hardware_sink_k == pytest.approx(c_to_k(-50.0))
    assert on_facility_baseline(False, hardware_sink_k=250.0).hardware_sink_k == 250.0
    assert off_facility(np.eye(3), None).hardware_sink_k == pytest.approx(c_to_k(-40.0))
    cross = on_facility_research_alternative(Level.HIGH, hardware_level=Level.LOW)
    assert cross.hardware_sink_k == pytest.approx(c_to_k(-60.0))
    assert cross.blocked == on_facility_research_alternative(Level.HIGH).blocked


def test_facility_plane_view_fractions() -> None:
    """Side faces see the carrier plane: 0.19 on the x faces and 0.11 on the y faces."""
    view = facility_plane_view()
    assert view[0] == view[1] == pytest.approx(perpendicular_rect_view_factor(0.15, 0.15, 0.125))
    assert view[2] == view[3] == pytest.approx(perpendicular_rect_view_factor(0.2, 0.15, 0.045))
    assert view[0] == pytest.approx(0.187, abs=0.002)
    assert view[2] == pytest.approx(0.11, abs=0.01)
    assert view[4] == view[5] == 0.0
    assert on_facility_baseline(True).plane_view == view
    tray = tray_plane_view(default_tray())
    assert tray[0] > view[0] and tray[2] > view[2]


def test_view_shares_sum_to_one() -> None:
    """Plane, neighbor, station and space shares cover the hemisphere."""
    shares = view_shares(0.2, 0.3, 0.5)
    assert sum(shares) == pytest.approx(1.0)
    assert shares == pytest.approx((0.8 * 0.7 * 0.5, 0.8 * 0.7 * 0.5, 0.2, 0.8 * 0.3))


def test_plane_links_go_to_facility_and_block_environment() -> None:
    """A side face links to the facility by e A f and absorbs only its space share."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    bnd = on_facility_baseline(True)
    orbit = OrbitCase(75.0, ALT, ENV_NOMINAL)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, None, N_STEPS)
    clear = build_case(
        model, cfg, CORNER_NOMINAL, replace(bnd, plane_view=NO_VIEW), orbit, None, N_STEPS
    )
    links = {link.name: link for link in case.network.rad_links}
    port = next(s for s in model.exterior if s.name == "port_outer")
    f_y = bnd.plane_view[3]
    plane = links["ext:port_outer:plane"]
    assert plane.node_b == FACILITY_NODE
    assert plane.area_factor_m2 == pytest.approx(port.optical.emittance * port.area_m2 * f_y)
    a = {s.name: float(np.mean(s.absorbed_w)) for s in case.surfaces}
    b = {s.name: float(np.mean(s.absorbed_w)) for s in clear.surfaces}
    assert a["port_outer"] == pytest.approx((1.0 - f_y) * b["port_outer"])
    assert a["open_z"] == pytest.approx(b["open_z"])


def test_neighbors_exchange_with_tray() -> None:
    """Off-facility neighbor blockage links to the tray node; it needs a tray."""
    cfg = DesignConfig(pose=Pose.STOWED)
    model = build_payload(cfg, CORNER_NOMINAL)
    nb = (0.3, 0.3, 0.3, 0.3, 0.0, 0.0)
    bnd = off_facility(np.eye(3), default_tray(), neighbor_blocked=nb)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, OrbitCase(0.0, ALT, ENV_COLD), None, 36)
    links = {link.name: link for link in case.network.rad_links}
    nbr = links["ext:port_outer:neighbor"]
    plane = links["ext:port_outer:plane"]
    assert nbr.node_b == TRAY_NODE and plane.node_b == TRAY_NODE
    port = next(s for s in model.exterior if s.name == "port_outer")
    f_y = bnd.plane_view[3]
    assert nbr.area_factor_m2 == pytest.approx(
        port.optical.emittance * port.area_m2 * (1.0 - f_y) * 0.3
    )
    with pytest.raises(ValueError):
        off_facility(np.eye(3), None, neighbor_blocked=nb)
    with pytest.raises(ValueError):
        build_case(
            model,
            cfg,
            CORNER_NOMINAL,
            replace(on_facility_baseline(True), neighbor_blocked=nb),
            OrbitCase(0.0, ALT, ENV_COLD),
            None,
            36,
        )


def test_link_and_conductor_names_unique() -> None:
    """Every radiation link and conductor of an assembled case has a unique name."""
    case, _ = _hot_case(0.05)
    names = [link.name for link in case.network.rad_links]
    assert len(set(names)) == len(names)
    conds = [c.name for c in case.network.conductors]
    assert len(set(conds)) == len(conds)


def test_mirror_symmetry() -> None:
    """Mirroring the payload in y and the sign of beta gives the same temperatures."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    bnd = on_facility_baseline(False)
    sched = OperatingSchedule()
    a = build_case(
        model, cfg, CORNER_NOMINAL, bnd, OrbitCase(40.0, ALT, ENV_NOMINAL), sched, N_STEPS
    )
    b = build_case(
        _mirror_model(model),
        cfg,
        CORNER_NOMINAL,
        _mirror_boundary(bnd),
        OrbitCase(-40.0, ALT, ENV_NOMINAL),
        sched,
        N_STEPS,
    )
    ta = _steady(a).temps_k
    tb = _steady(b).temps_k
    assert np.max(np.abs(ta - tb)) < 1e-6
    plain = build_case(
        model, cfg, CORNER_NOMINAL, bnd, OrbitCase(-40.0, ALT, ENV_NOMINAL), sched, N_STEPS
    )
    assert np.max(np.abs(_steady(plain).temps_k - ta)) > 0.5


def test_face_mapping() -> None:
    """At beta +75 the port face is sunlit and starboard is not; +z opening sees nadir Earth IR."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    case = build_case(
        model,
        cfg,
        CORNER_NOMINAL,
        on_facility_baseline(True),
        OrbitCase(75.0, ALT, ENV_NOMINAL),
        None,
        N_STEPS,
    )
    surf = {s.name: s for s in case.surfaces}
    assert float(np.min(surf["port_outer"].absorbed_solar_w)) > 0.0
    assert float(np.max(surf["stbd_outer"].absorbed_solar_w)) == 0.0
    vf_nadir = earth_view_factor(np.array([0.0, 0.0, 1.0]), ALT)
    assert vf_nadir == pytest.approx(0.891, abs=1e-3)
    assert np.allclose(surf["open_z"].incident_ir, ENV_NOMINAL.olr_w_per_m2 * vf_nadir)


def test_camera_heat_split_against_scoping() -> None:
    """Camera heat split brackets the scoping value of 4.9 W through the strap."""
    sched = OperatingSchedule(
        imaging_min_per_orbit=math.inf,
        jetson_imaging_w=0.0,
        jetson_idle_sun_w=0.0,
        jetson_eclipse_w=0.0,
        motor_imaging_w=0.0,
    )
    strap: dict[str, float] = {}
    radiated: dict[str, float] = {}
    for finish in ("black_anodize", "chromate"):
        cfg = DesignConfig(assembly_finish=finish)
        model = build_payload(cfg, CORNER_NOMINAL)
        orbit = OrbitCase(75.0, ALT, ENV_NOMINAL)
        case = build_case(
            model, cfg, CORNER_NOMINAL, on_facility_baseline(False), orbit, sched, N_STEPS
        )
        res = _steady(case)
        flows = heat_flows(case, res.temps_k, res.switch_on)
        img = set(model.imaging_nodes)
        q_r = radiation_flows(case.network, res.temps_k)
        to_open = sum(
            float(q)
            for link, q in zip(case.network.rad_links, q_r, strict=True)
            if link.node_a in img and link.node_b in ("space", "hw_sink", "facility")
        )
        assert to_open == pytest.approx(flows["imaging:to_openings"], abs=1e-9)
        env_in = sum(float(case.steady_loads_w[case.network.index(n)]) for n in img) - 10.0
        out = flows["cond:strap_camera"] + flows["cond:motor_path"]
        out += flows["cavity:imaging_to_structure"] + to_open
        assert out == pytest.approx(10.0 + env_in, abs=1e-5)
        strap[finish] = flows["cond:strap_camera"]
        radiated[finish] = flows["cavity:imaging_to_structure"] + to_open
    assert 2.0 < strap["black_anodize"] < 4.9 < strap["chromate"]
    assert strap["black_anodize"] < radiated["black_anodize"] < 5.0 * strap["black_anodize"]
    assert radiated["chromate"] < strap["chromate"]


def test_free_space_reference_band() -> None:
    """Coldest axis-aligned unpowered all-AZ-93 case is near the free-space band (-78 to -103 C)."""
    model = build_payload(UNIFORM_AZ93, CORNER_NOMINAL)
    orbit = OrbitCase(75.0, ALT, ENV_COLD)
    coldest = math.inf
    for r in axis_aligned_rotations():
        case = build_case(
            model, UNIFORM_AZ93, CORNER_NOMINAL, off_facility(r, None), orbit, None, 36
        )
        res = _steady(case)
        coldest = min(coldest, float(np.mean(res.temps_k[:16])) - 273.15)
    assert -103.0 - 5.0 < coldest < -78.0 + 5.0


def test_axis_aligned_extremes_match_a_full_scan() -> None:
    """The extremes helper returns the coldest lens and the warmest node of the 24 attitudes."""
    cfg = DesignConfig(pose=Pose.STOWED)
    model = build_payload(cfg, CORNER_NOMINAL)
    tmpl = off_facility(np.eye(3), default_tray())
    orbit = OrbitCase(30.0, ALT, ENV_COLD)
    ex = axis_aligned_extremes(model, cfg, CORNER_NOMINAL, tmpl, orbit, None, 36)
    rots = axis_aligned_rotations()
    lens_min = []
    node_max = []
    for r in rots:
        case = build_case(
            model, cfg, CORNER_NOMINAL, replace(tmpl, r_body_to_lvlh=r), orbit, None, 36
        )
        t = _steady(case).temps_k
        names = case.network.node_names()
        lens = ("vis_lens_front", "vis_lens_barrel", "swir_lens")
        lens_min.append(min(float(t[names.index(n)]) for n in lens))
        node_max.append(float(np.max(t[:16])))
    assert ex.coldest_index == int(np.argmin(lens_min))
    assert ex.warmest_index == int(np.argmax(node_max))
    assert ex.coldest_lens_c == pytest.approx(min(lens_min) - 273.15, abs=1e-6)
    assert np.array_equal(ex.coldest_r, rots[ex.coldest_index])
    assert ex.warmest_max_c > ex.coldest_lens_c


def test_off_facility_adiabatic_and_tray() -> None:
    """An adiabatic mount ignores the mount; with a tray the tray temperature is solved."""
    cfg = DesignConfig(pose=Pose.STOWED)
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_NOMINAL)
    r = np.eye(3)
    free = _steady(
        build_case(model, cfg, CORNER_NOMINAL, off_facility(r, None), orbit, None, N_STEPS)
    )
    zero = TrayConfig(1.0, "black_paint", 1.0e4, 0.0)
    loose = _steady(
        build_case(
            model,
            cfg,
            CORNER_NOMINAL,
            off_facility(r, zero, plane_view=NO_VIEW),
            orbit,
            None,
            N_STEPS,
        )
    )
    assert np.max(np.abs(free.temps_k[:16] - loose.temps_k[:16])) < 1e-4
    tray_cases = []
    for finish in ("az93", "black_paint"):
        tray = replace(default_tray(), finish=finish)
        case = build_case(model, cfg, CORNER_NOMINAL, off_facility(r, tray), orbit, None, N_STEPS)
        node = case.network.nodes[case.network.index("tray")]
        assert not node.boundary
        tray_cases.append(_payload_temps(case, _steady(case))["tray"])
    assert tray_cases[1] - tray_cases[0] > 5.0
    on0 = on_facility_baseline(False, mount_g_w_per_k=0.0, plane_view=NO_VIEW)
    on1 = on_facility_baseline(
        True, mount_g_w_per_k=0.0, hardware_sink_k=on0.hardware_sink_k, plane_view=NO_VIEW
    )
    t0 = _steady(build_case(model, cfg, CORNER_NOMINAL, on0, orbit, None, N_STEPS)).temps_k[:16]
    t1 = _steady(build_case(model, cfg, CORNER_NOMINAL, on1, orbit, None, N_STEPS)).temps_k[:16]
    assert np.max(np.abs(t0 - t1)) < 1e-4


def test_heat_pipe_branches() -> None:
    """A frozen pipe cannot restart in a cold case; inside the hysteresis band both states hold."""
    cfg = DesignConfig(heat_pipe=True)
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_COLD)
    cold = build_case(model, cfg, CORNER_NOMINAL, on_facility_baseline(False), orbit, None, N_STEPS)
    branches = solve_steady_branches(cold.network, cold.steady_loads_w)
    assert [b.switch_on for b in branches] == [(False,)]
    band = replace(
        on_facility_baseline(False, mount_g_w_per_k=5.0, hardware_sink_k=c_to_k(10.0)),
        mount_temp_k=c_to_k(10.0),
    )
    mid = build_case(model, cfg, CORNER_NOMINAL, band, orbit, None, N_STEPS)
    both = solve_steady_branches(mid.network, mid.steady_loads_w)
    assert [b.switch_on for b in both] == [(False,), (True,)]
    assert solve_case_steady(mid).switch_on == (False,)
    assert len(solve_case_steady_branches(mid)) == 2


def test_solve_case_steady_returns_consistent_branch() -> None:
    """With a heat pipe at beta +75 the plain solve is inconsistent; the case solver is not."""
    cfg = DesignConfig(heat_pipe=True)
    model = build_payload(cfg, CORNER_NOMINAL)
    case = build_case(
        model,
        cfg,
        CORNER_NOMINAL,
        on_facility_baseline(True),
        OrbitCase(75.0, ALT, ENV_HOT),
        full_operation(),
        N_STEPS,
    )
    plain = solve_steady(case.network, case.steady_loads_w)
    assert plain.converged and not plain.self_consistent
    res = solve_case_steady(case)
    assert res.self_consistent and res.switch_on == (True,)
    with pytest.raises(ValueError):
        summarize(case, plain)
    with pytest.raises(ValueError):
        energy_check(case, plain)
    assert summarize(case, res).rows


def test_cyclic_on_facility_energy() -> None:
    """A cyclic on-facility case converges and its cycle energy balance closes."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_NOMINAL)
    case = build_case(
        model,
        cfg,
        CORNER_NOMINAL,
        on_facility_research_alternative(Level.NOM),
        orbit,
        OperatingSchedule(),
        90,
    )
    res = solve_cyclic(case.network, case.schedule, 60.0, 0.01, 60)
    assert res.converged
    bal = energy_check(case, res)
    assert bal.relative < 1e-3
    summary = summarize(case, res)
    cam = next(r for r in summary.rows if r.node == "vis_camera")
    assert cam.max_c > cam.mean_c > cam.min_c
    assert cam.margin_hot_k is not None
    assert cam.guideline_hot_k == pytest.approx(55.0 - cam.max_c)
    fac = summary.facility
    assert fac.total_max_w >= fac.total_mean_w >= fac.total_min_w
    assert fac.total_max_w > fac.total_min_w


def test_power_schedule_average() -> None:
    """Orbit-average internal power matches the imaging window and eclipse arithmetic."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_NOMINAL)
    bnd = on_facility_baseline(False)
    env_only = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, None, N_STEPS)
    sched = OperatingSchedule(imaging_min_per_orbit=30.0)
    powered = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, sched, N_STEPS)
    power = float(np.sum(powered.steady_loads_w - env_only.steady_loads_w))
    p = powered.period_s
    frac_img = 1800.0 / p
    expected = frac_img * 50.0 + (1.0 - frac_img) * 10.0 / 0.9
    assert power == pytest.approx(expected, rel=2e-3)
    assert powered.internal_power_w == pytest.approx(expected, rel=2e-3)
    assert env_only.internal_power_w == 0.0
