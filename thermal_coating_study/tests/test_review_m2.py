"""Independent milestone-2 review checks of tcs.payload and tcs.boundaries.

Passing tests are hand calculations and conservation checks that do not reuse the author's
expected values. The last six tests were strict xfails for the defects described in
``research/reviews/m2_payload_model_review.md`` (B1, B2, S1, S2, S3, B3); they pass now
that the defects are fixed. Case (a) is re-recorded after the fixes.
"""

import math
from dataclasses import fields, replace

import numpy as np
import pytest
import tcs.payload as payload_mod
from tcs.boundaries import (
    BoundaryCase,
    CaseModel,
    Phase,
    TrayConfig,
    build_case,
    direction_index,
    full_operation,
    heat_flows,
    off_facility,
    on_facility_baseline,
    summarize,
)
from tcs.env import DEFAULT_ALTITUDE_M, ENV_COLD, ENV_HOT, ENV_NOMINAL, eclipse_fraction
from tcs.network import loads_at_times
from tcs.payload import LIMITS, DesignConfig, PadContact, PayloadModel, Pose, build_payload
from tcs.solve import solve_steady, solve_steady_branches
from tcs.types import (
    CORNER_HOT,
    CORNER_NOMINAL,
    SIGMA_W_PER_M2_K4,
    T_SPACE_K,
    Band,
    FinishState,
    OrbitCase,
    SteadyResult,
    c_to_k,
)

ALT = DEFAULT_ALTITUDE_M
N_STEPS = 72
N_PAYLOAD = 16
HOT_CFG = DesignConfig(finish_state=FinishState.AGED)
FIRST_LOOK_C: dict[str, float] = {
    "vis_camera": 89.3,
    "swir_camera": 90.1,
    "jetson": 102.8,
    "kick_port_jetson": 89.0,
    "kick_port_rest": 80.3,
    "camera_mount": 80.6,
    "vis_lens_barrel": 67.9,
    "vis_lens_front": 59.6,
    "motor_stator": 93.8,
    "kick_stbd": 68.2,
    "backstop": 65.0,
    "plate": 73.7,
    "eps": 90.4,
    "cover": 56.8,
}
MOUNT_G = 0.05
STRAP_HOT = 1.0 / (1.0 / 0.15 + 1.0 / 0.3)


def _case_a(
    cfg: DesignConfig = HOT_CFG,
) -> tuple[PayloadModel, CaseModel, SteadyResult]:
    """Build and solve case (a): beta +75, hot, full power, isolated mount, hot corner."""
    model = build_payload(cfg, CORNER_HOT)
    orbit = OrbitCase(75.0, ALT, ENV_HOT)
    case = build_case(
        model, cfg, CORNER_HOT, on_facility_baseline(True), orbit, full_operation(), N_STEPS
    )
    res = solve_steady(case.network, case.steady_loads_w)
    assert res.converged
    return model, case, res


def _temps_c(case: CaseModel, res: SteadyResult) -> dict[str, float]:
    """Return node temperatures in deg C by name."""
    names = case.network.node_names()
    return {n: float(t) - 273.15 for n, t in zip(names, res.temps_k, strict=True)}


def _finish_surfaces(model: PayloadModel) -> dict[str, tuple[float, float]]:
    """Return the optical pair of every exterior surface by name."""
    return {s.name: (s.optical.absorptance, s.optical.emittance) for s in model.exterior}


# ---------------------------------------------------------------------------------------
# Independent checks that pass.
# ---------------------------------------------------------------------------------------
def test_case_a_reproduces_first_look() -> None:
    """Case (a) after the fixes: recorded temperatures, about 2 W conducted into the facility."""
    _, case, res = _case_a()
    temps = _temps_c(case, res)
    for node, quoted in FIRST_LOOK_C.items():
        assert temps[node] == pytest.approx(quoted, abs=1.0), node
    flows = heat_flows(case, res.temps_k, res.switch_on)
    assert flows["mount"] == pytest.approx(2.2, abs=0.5)
    assert flows["facility_total"] == pytest.approx(6.5, abs=1.0)


def test_case_a_hand_chain() -> None:
    """Hand calculation of each temperature step of case (a) agrees within a few kelvin."""
    model, case, res = _case_a()
    temps = _temps_c(case, res)
    flows = heat_flows(case, res.temps_k, res.switch_on)
    # Camera: 5 W leaves through the bolts (0.1 W/K), the pad, the C-mount and radiation.
    bolts = flows["cond:vis_camera_mount"]
    assert temps["vis_camera"] - temps["camera_mount"] == pytest.approx(bolts / 0.1, abs=1e-6)
    radiated = 5.0 - bolts + flows["cond:vis_cmount"] - flows["cond:pad_vis"]
    assert 0.5 < radiated < 2.5
    # EPS: 5 W through 0.3 W/K; plate: mount flow through 0.05 W/K above the 30 C facility.
    assert temps["eps"] - temps["plate"] == pytest.approx(5.0 / 0.3, abs=0.1)
    assert temps["plate"] - 30.0 == pytest.approx(flows["mount"] / MOUNT_G, abs=1e-6)
    # Jetson: 25 W plus sunlight on its black outer face, less its own emission, through 2 W/K.
    jet = next(s for s in model.exterior if s.name == "jetson_outer")
    sun = ENV_HOT.solar_w_per_m2 * math.sin(math.radians(75.0))
    absorbed = jet.area_m2 * jet.optical.absorptance * sun
    emitted = jet.optical.emittance * jet.area_m2 * SIGMA_W_PER_M2_K4 * c_to_k(temps["jetson"]) ** 4
    rise = (25.0 + absorbed - emitted) / 2.0
    assert temps["jetson"] - temps["kick_port_jetson"] == pytest.approx(rise, abs=1.0)
    # Motor: 10 W less emission of its outer face by 0.3 W/K. The face sees the carrier
    # plane (f, 30 C), then 75 percent of the rest is hardware at 50 C, the rest space.
    mot = next(s for s in model.exterior if s.name == "motor_outer")
    f = on_facility_baseline(True).plane_view[2]
    t4 = c_to_k(temps["motor_stator"]) ** 4
    q_rad = mot.optical.emittance * mot.area_m2 * SIGMA_W_PER_M2_K4
    q_rad *= (
        (1.0 - f) * 0.25 * t4
        + (1.0 - f) * 0.75 * (t4 - c_to_k(50.0) ** 4)
        + f * (t4 - c_to_k(30.0) ** 4)
    )
    motor_rise = (10.0 - q_rad) / 0.3
    assert temps["motor_stator"] - temps["kick_stbd"] == pytest.approx(motor_rise, abs=2.0)
    # Strap: about 2 W of the 10 W camera heat (pads on the cameras); hot corner strap
    # 0.15 W/K rating in series with one 0.3 W/K bolted end (0.1 W/K).
    assert 0.5 < flows["cond:strap_camera"] < 3.0
    strap_rise = flows["cond:strap_camera"] / STRAP_HOT
    assert temps["end_fitting"] - temps["backstop"] == pytest.approx(strap_rise, abs=1e-6)


def test_camera_rise_comes_from_one_joint_and_one_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pads on the cameras (GIVEN) take more than 10 K off the camera; the joint less."""
    _, case, res = _case_a()
    base = _temps_c(case, res)["vis_camera"]
    with monkeypatch.context() as ctx:
        ctx.setattr(payload_mod, "G_CAMERA_MOUNT", Band(0.4, 0.4, 0.4))
        _, case_j, res_j = _case_a()
        assert base - _temps_c(case_j, res_j)["vis_camera"] > 1.0
    _, case_p, res_p = _case_a(replace(HOT_CFG, pad_contact=PadContact.LENS_BARREL))
    assert _temps_c(case_p, res_p)["vis_camera"] - base > 10.0
    assert base > 45.0


@pytest.mark.parametrize("pose", [Pose.OPERATING, Pose.STOWED])
def test_isothermal_surroundings_give_isothermal_payload(pose: Pose) -> None:
    """With every view filled by hardware at one temperature the payload sits at it."""
    cfg = DesignConfig(pose=pose, plate_exposed_area_m2=0.05)
    model = build_payload(cfg, CORNER_NOMINAL)
    t_k = c_to_k(17.0)
    bnd = BoundaryCase("iso", Phase.ON_FACILITY, np.eye(3), (1.0,) * 6, t_k, t_k, 1.0, None)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, OrbitCase(40.0, ALT, ENV_HOT), None, 36)
    res = solve_steady(case.network, case.steady_loads_w)
    assert res.converged
    assert float(np.max(np.abs(res.temps_k[:N_PAYLOAD] - t_k))) < 1e-6


@pytest.mark.parametrize("blocked", [0.0, 0.4, 1.0])
def test_exterior_links_cover_whole_hemisphere(blocked: float) -> None:
    """Space, sink and plane link factors of every exterior face sum to emittance times area."""
    cfg = DesignConfig(plate_exposed_area_m2=0.02)
    model = build_payload(cfg, CORNER_NOMINAL)
    bnd = replace(on_facility_baseline(True), blocked=(blocked,) * 6)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, OrbitCase(0.0, ALT, ENV_NOMINAL), None, 36)
    factors = {link.name: link.area_factor_m2 for link in case.network.rad_links}
    for surf in model.exterior:
        space, sink, plane = case.ext_links[surf.name]
        full = surf.optical.emittance * surf.area_m2
        p = bnd.plane_view[direction_index(surf.normal_body)]
        assert factors[space] == pytest.approx(full * (1.0 - p) * (1.0 - blocked), abs=1e-12)
        assert factors[sink] == pytest.approx(full * (1.0 - p) * blocked, abs=1e-12)
        assert factors[plane] == pytest.approx(full * p, abs=1e-12)


def test_port_face_load_hand_calc() -> None:
    """At beta +75 the port face absorbs (1 - f) a A S sin(beta) plus albedo and Earth IR.

    f is the carrier-plane view fraction of the port face, which blocks environment flux.
    """
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    orbit = OrbitCase(75.0, ALT, ENV_NOMINAL)
    bnd = on_facility_baseline(True)
    case = build_case(model, DesignConfig(), CORNER_NOMINAL, bnd, orbit, None, N_STEPS)
    port = next(s for s in model.exterior if s.name == "port_outer")
    flux = next(s for s in case.surfaces if s.name == "port_outer")
    clear = 1.0 - bnd.plane_view[3]
    sun = ENV_NOMINAL.solar_w_per_m2 * math.sin(math.radians(75.0))
    hand_solar = clear * port.area_m2 * port.optical.absorptance * sun
    assert float(np.mean(flux.absorbed_solar_w)) == pytest.approx(hand_solar, rel=1e-6)
    assert np.allclose(flux.incident_ir, ENV_NOMINAL.olr_w_per_m2 * 0.294, rtol=2e-3)
    hand_total = hand_solar + clear * port.area_m2 * (
        port.optical.absorptance * float(np.mean(flux.incident_albedo))
        + port.optical.emittance * ENV_NOMINAL.olr_w_per_m2 * 0.294
    )
    assert float(np.mean(flux.absorbed_w)) == pytest.approx(hand_total, rel=2e-3)


def test_opening_exchange_reciprocity() -> None:
    """Infrared flux absorbed through an opening matches the emission links out of it."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    for op in model.openings:
        absorbed = dict(op.ir_fractions)
        for link in model.cavity_links:
            ends = (link.node_a, link.node_b)
            if op.name not in ends:
                continue
            other = ends[1] if ends[0] == op.name else ends[0]
            if other in {o.name for o in model.openings}:
                continue
            assert link.area_factor_m2 == pytest.approx(op.area_m2 * absorbed[other], abs=1e-9)


def test_schedule_no_imaging_in_eclipse_and_average() -> None:
    """Cameras are off in eclipse and the orbit-average power follows the sunlit fraction."""
    cfg = DesignConfig()
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_NOMINAL)
    bnd = on_facility_baseline(True)
    sched = replace(full_operation(), jetson_eclipse_w=25.0)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, sched, 90)
    env = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, None, 90)
    t = case.schedule.t_s
    period = case.period_s
    ecl = eclipse_fraction(0.0, ALT)
    in_eclipse = np.abs(t - 0.5 * period) < 0.5 * ecl * period - 2.0
    i_cam = case.network.index("vis_camera")
    cam = case.schedule.q_w[:, i_cam] - loads_at_times(env.schedule, t)[:, i_cam]
    assert float(np.max(np.abs(cam[in_eclipse]))) < 1e-12
    assert float(np.max(cam)) == pytest.approx(5.0)
    power = case.steady_loads_w - env.steady_loads_w
    expected = (1.0 - ecl) * 50.0 + ecl * 25.0 / 0.9
    assert float(np.sum(power)) == pytest.approx(expected, rel=2e-3)
    assert float(power[case.network.index("jetson")]) == pytest.approx(25.0, rel=1e-6)


def test_summary_margins_are_raw_differences() -> None:
    """Summary margins are limit minus temperature with no added margin."""
    _, case, res = _case_a()
    temps = _temps_c(case, res)
    rows = {r.node: r for r in summarize(case, res).rows}
    assert len(rows) == N_PAYLOAD
    cam = rows["vis_camera"]
    assert cam.min_c == cam.max_c == cam.mean_c == pytest.approx(temps["vis_camera"])
    assert cam.margin_hot_k == pytest.approx(45.0 - temps["vis_camera"])
    assert cam.margin_survival_k == pytest.approx(temps["vis_camera"] + 25.0)
    assert cam.margin_turn_on_k == pytest.approx(temps["vis_camera"] + 5.0)
    assert rows["plate"].margin_hot_k is None


def test_tray_plate_radiative_equilibrium() -> None:
    """A decoupled edge-on tray sits at the two-sided flat-plate equilibrium temperature."""
    cfg = DesignConfig(pose=Pose.STOWED)
    model = build_payload(cfg, CORNER_NOMINAL)
    r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    tray = TrayConfig(1.0, "black_paint", 1.0e4, 0.0)
    orbit = OrbitCase(0.0, ALT, ENV_COLD)
    bnd = off_facility(r, tray, plane_view=(0.0,) * 6)
    case = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, None, N_STEPS)
    res = solve_steady(case.network, case.steady_loads_w)
    top = next(s for s in case.surfaces if s.name == "tray_top")
    assert float(np.max(top.incident_solar)) == 0.0
    flux = 0.95 * float(np.mean(top.incident_albedo)) + 0.90 * ENV_COLD.olr_w_per_m2 * 0.294
    hand_k = (flux / (0.90 * SIGMA_W_PER_M2_K4) + T_SPACE_K**4) ** 0.25
    assert float(res.temps_k[case.network.index("tray")]) == pytest.approx(hand_k, abs=0.3)


def test_heat_pipe_two_branches_only_near_band() -> None:
    """Two steady heat-pipe branches exist only with the colder end near the +/-2 C band."""
    cfg = DesignConfig(heat_pipe=True)
    model = build_payload(cfg, CORNER_NOMINAL)
    orbit = OrbitCase(0.0, ALT, ENV_COLD)
    seen_two = False
    for t_fac_c in range(-40, 21, 5):
        t_k = c_to_k(float(t_fac_c))
        bnd = replace(
            on_facility_baseline(False, mount_g_w_per_k=1.0), mount_temp_k=t_k, hardware_sink_k=t_k
        )
        case = build_case(model, cfg, CORNER_NOMINAL, bnd, orbit, full_operation(), 36)
        branches = solve_steady_branches(case.network, case.steady_loads_w)
        assert len(branches) >= 1
        if len(branches) < 2:
            continue
        seen_two = True
        i_a = case.network.index("kick_port_jetson")
        i_b = case.network.index("kick_stbd")
        for br in branches:
            colder_c = float(min(br.temps_k[i_a], br.temps_k[i_b])) - 273.15
            assert -3.5 < colder_c < 3.5
    assert seen_two


# ---------------------------------------------------------------------------------------
# Former defects (were strict xfail; fixed after the review).
# ---------------------------------------------------------------------------------------
def test_baseline_hot_case_does_not_sink_into_facility() -> None:
    """The owner-baseline hot case puts at most 10 percent of 50 W into the facility."""
    _, case, res = _case_a()
    flows = heat_flows(case, res.temps_k, res.switch_on)
    assert abs(flows["mount"]) <= 5.0


def test_lens_front_area_matches_aperture() -> None:
    """Lens-front radiating areas are within 50 percent of the aperture areas."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    area = {s.name: s.area_m2 for s in model.cavity_surfaces}
    vis = 0.25 * math.pi * payload_mod.VIS_APERTURE_D_M**2
    swir = 0.25 * math.pi * payload_mod.SWIR_APERTURE_D_M**2
    assert area["lens_vis_front"] <= 1.5 * vis
    assert area["lens_swir_front"] <= 1.5 * swir


def test_stowed_lens_fronts_look_at_cover() -> None:
    """Stowed lens fronts see the cover more than the +x opening around it."""
    vf = build_payload(DesignConfig(pose=Pose.STOWED), CORNER_NOMINAL).cavity_vf
    j_open = vf.names.index("open_x")
    j_cover = vf.names.index("cover_inner")
    for name in ("lens_vis_front", "lens_swir_front"):
        i = vf.names.index(name)
        assert float(vf.f[i, j_open]) < 0.40
        assert float(vf.f[i, j_cover]) > 0.40
        assert float(vf.f[i, j_cover]) > float(vf.f[i, j_open])


def test_jetson_limits_split_die_and_cooled_surface() -> None:
    """The Jetson node carries the 90 C die limit and the plate under it the 80 C limit."""
    assert LIMITS["jetson"].hot_operating_k == pytest.approx(c_to_k(90.0))
    assert LIMITS["kick_port_jetson"].hot_operating_k == pytest.approx(c_to_k(80.0))


def test_kickplate_finish_can_differ_per_face() -> None:
    """Some design field changes the port kickplate finish without the starboard one."""
    base = _finish_surfaces(build_payload(DesignConfig(), CORNER_NOMINAL))
    port_only = False
    for field in fields(DesignConfig):
        if not field.name.endswith("_finish"):
            continue
        changed_cfg = replace(DesignConfig(), **{field.name: "polished_al"})
        changed = _finish_surfaces(build_payload(changed_cfg, CORNER_NOMINAL))
        if {k for k in base if base[k] != changed[k]} == {"port_outer"}:
            port_only = True
    assert port_only


def test_pad_contact_is_a_design_input() -> None:
    """The gap-pad contact node is selectable in DesignConfig."""
    assert any("pad" in field.name for field in fields(DesignConfig))
