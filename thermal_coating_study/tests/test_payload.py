"""Tests for tcs.payload: GIVEN values, areas, capacitance, conductors, finishes, cavity."""

import math
from dataclasses import fields, replace

import numpy as np
import pytest
from tcs.payload import (
    GIVEN_MASSES_KG,
    HEAT_PIPE,
    LIMITS,
    STRAP_CAMERA,
    STRAP_JETSON,
    VIS_APERTURE_D_M,
    DesignConfig,
    PadContact,
    PayloadModel,
    Pose,
    PowerState,
    build_payload,
    cover_rect_m,
    eps_loss_w,
    owner_radiating_area_m2,
    with_kickplate_finish,
)
from tcs.types import CORNER_COLD, CORNER_HOT, CORNER_NOMINAL, Conductor, Corner, Level, c_to_k

EDGES: set[str] = {
    "ext:port_edge_z",
    "ext:stbd_edge_z",
    "ext:backstop_edge_z",
    "ext:port_edge_xp",
    "ext:stbd_edge_xp",
    "ext:port_edge_xm",
    "ext:stbd_edge_xm",
}
FINISH_FIELDS: dict[str, set[str]] = {
    "port_kickplate_finish": {"ext:port_outer"},
    "starboard_kickplate_finish": {"ext:stbd_outer"},
    "backstop_finish": {"ext:backstop_outer"},
    "edge_finish": EDGES,
    "cover_finish": {"ext:cover_outer"},
    "plate_finish": {"ext:plate_exposed"},
    "cavity_finish": {
        "cav:port_inner",
        "cav:stbd_inner",
        "cav:backstop_inner",
        "cav:plate_inner",
        "cav:cover_inner",
    },
    "assembly_finish": {
        "cav:assembly",
        "cav:lens_vis_front",
        "cav:lens_swir_front",
        "cav:lens_vis_barrel",
        "cav:lens_swir_barrel",
        "cav:vis_camera_body",
        "cav:swir_camera_body",
    },
    "jetson_outer_finish": {"ext:jetson_outer"},
    "motor_outer_finish": {"ext:motor_outer"},
}


def _conductor(model: PayloadModel, name: str) -> Conductor:
    """Return a conductor by name."""
    return next(c for c in model.conductors if c.name == name)


def _opticals(model: PayloadModel) -> dict[str, tuple[float, float]]:
    """Return absorptance and emittance of every exterior and cavity surface."""
    out = {f"ext:{s.name}": (s.optical.absorptance, s.optical.emittance) for s in model.exterior}
    for c in model.cavity_surfaces:
        out[f"cav:{c.name}"] = (c.optical.absorptance, c.optical.emittance)
    return out


def test_owner_radiating_area() -> None:
    """Kickplates plus backstop less the two footprints is 0.06485 m^2."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    assert owner_radiating_area_m2(model) == pytest.approx(0.06485, abs=1e-12)


def test_edge_faces() -> None:
    """The exposed kickplate and backstop edges are exterior faces on their plate nodes."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    ext = {s.name: s for s in model.exterior}
    assert {f"ext:{n}" for n in ext if "_edge_" in n} == EDGES
    total = sum(s.area_m2 for n, s in ext.items() if "_edge_" in n)
    assert total == pytest.approx(2 * 0.0025 + 0.0015625 + 4 * 0.001875)
    assert ext["port_edge_z"].node == "kick_port_rest"
    assert ext["backstop_edge_z"].node == "backstop"
    assert np.allclose(ext["stbd_edge_xp"].normal_body, [1.0, 0.0, 0.0])


def test_total_capacitance() -> None:
    """Total heat capacity is within 3 percent of 4832 J/K."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    assert model.total_capacitance_j_per_k() == pytest.approx(4832.0, rel=0.03)
    assert len(model.nodes) == 16


def test_camera_strap_rating_plus_one_end_joint() -> None:
    """Camera strap is the 0.2 W/K rating in series with one bolted end, with an override."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    assert _conductor(model, STRAP_CAMERA).g_w_per_k == pytest.approx(1.0 / (5.0 + 1.25))
    hot = build_payload(DesignConfig(), CORNER_HOT)
    assert _conductor(hot, STRAP_CAMERA).g_w_per_k == pytest.approx(0.1)
    cold = build_payload(DesignConfig(), CORNER_COLD)
    assert _conductor(cold, STRAP_CAMERA).g_w_per_k == pytest.approx(1.0 / (4.0 + 1.0 / 3.0))
    over = build_payload(DesignConfig(camera_strap_g_w_per_k=0.5), CORNER_HOT)
    assert _conductor(over, STRAP_CAMERA).g_w_per_k == pytest.approx(0.5)


def test_jetson_strap_two_end_joints_and_override() -> None:
    """Jetson strap has two bolted ends; its own override does not touch the camera strap."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    assert _conductor(model, STRAP_JETSON).g_w_per_k == pytest.approx(1.0 / 7.5)
    over = build_payload(DesignConfig(jetson_strap_g_w_per_k=0.3), CORNER_NOMINAL)
    assert _conductor(over, STRAP_JETSON).g_w_per_k == pytest.approx(0.3)
    assert _conductor(over, STRAP_CAMERA).g_w_per_k == pytest.approx(0.16)
    with pytest.raises(ValueError):
        build_payload(DesignConfig(jetson_strap_g_w_per_k=0.0), CORNER_NOMINAL)


def test_strap_parts_follow_their_own_corner_fields() -> None:
    """The strap rating follows corner.links and its end joint follows corner.joints."""
    mixed = Corner("MIX", Level.NOM, Level.NOM, Level.LOW, Level.HIGH)
    model = build_payload(DesignConfig(), mixed)
    assert _conductor(model, STRAP_CAMERA).g_w_per_k == pytest.approx(1.0 / (4.0 + 1.0 / 0.3))


def test_corrected_conductor_bands() -> None:
    """Motor path, C-mount, camera joint and front element bands follow the notes and review."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    bands = dict(model.conductor_bands)
    assert (bands["motor_path"].lo, bands["motor_path"].nom, bands["motor_path"].hi) == (
        0.01,
        0.02,
        0.15,
    )
    assert (bands["vis_cmount"].lo, bands["vis_cmount"].nom, bands["vis_cmount"].hi) == (
        0.03,
        0.15,
        0.5,
    )
    cam = bands["vis_camera_mount"]
    assert (cam.lo, cam.nom, cam.hi) == (0.1, 0.4, 1.0)
    assert bands["vis_front_barrel"].lo == 0.03
    assert bands["backstop_port"].nom == pytest.approx(0.739, abs=0.01)
    assert bands[STRAP_CAMERA].nom == pytest.approx(0.16)


def test_pad_contact_option() -> None:
    """The pads join the end fitting to the cameras by default, or to the lens barrels."""
    base = build_payload(DesignConfig(pad_contact=PadContact.LENS_BARREL), CORNER_NOMINAL)
    assert DesignConfig().pad_contact is PadContact.CAMERA
    assert _conductor(base, "pad_vis").node_a == "vis_lens_barrel"
    assert _conductor(base, "pad_swir").node_a == "swir_lens"
    cam = build_payload(DesignConfig(), CORNER_HOT)
    assert _conductor(cam, "pad_vis").node_a == "vis_camera"
    assert _conductor(cam, "pad_swir").node_a == "swir_camera"
    assert _conductor(cam, "pad_vis").g_w_per_k == pytest.approx(2.25)
    assert _conductor(cam, "pad_swir").g_w_per_k == pytest.approx(1.125)


def test_given_masses_powers_limits() -> None:
    """GIVEN masses, powers and limits carry the INPUTS.md values."""
    expected_mass = {
        "total": 6.1,
        "vis_camera": 0.065,
        "swir_camera": 0.035,
        "vis_lens": 0.260,
        "swir_lens": 0.109,
        "camera_mount": 0.200,
        "end_fitting": 0.100,
        "jetson": 0.400,
        "motor": 0.489,
    }
    assert dict(GIVEN_MASSES_KG) == expected_mass
    full = PowerState.full()
    assert (full.jetson_w, full.vis_camera_w, full.swir_camera_w, full.motor_w, full.eps_w) == (
        25.0,
        5.0,
        5.0,
        10.0,
        5.0,
    )
    assert full.total_w() == pytest.approx(50.0)
    assert eps_loss_w(45.0) == pytest.approx(5.0)
    assert PowerState.unpowered().total_w() == 0.0
    assert PowerState.idle().jetson_w == 10.0
    expected_c = {
        "vis_lens_front": (-20.0, -20.0, 60.0),
        "vis_lens_barrel": (-20.0, -20.0, 60.0),
        "swir_lens": (-20.0, -20.0, 60.0),
        "vis_camera": (-25.0, -5.0, 45.0),
        "swir_camera": (-50.0, -20.0, 85.0),
        "motor_stator": (-30.0, -20.0, 70.0),
    }
    for node, (surv, turn, hot) in expected_c.items():
        lim = LIMITS[node]
        assert lim.cold_survival_k == pytest.approx(c_to_k(surv))
        assert lim.min_turn_on_k == pytest.approx(c_to_k(turn))
        assert lim.hot_operating_k == pytest.approx(c_to_k(hot))
    assert LIMITS["jetson"].cold_survival_k is None
    assert LIMITS["jetson"].min_turn_on_k == pytest.approx(c_to_k(-20.0))
    assert LIMITS["jetson"].hot_operating_k == pytest.approx(c_to_k(90.0))
    assert LIMITS["kick_port_jetson"].hot_operating_k == pytest.approx(c_to_k(80.0))
    assert LIMITS["kick_port_jetson"].cold_survival_k is None


def test_finish_fields_change_only_their_surfaces() -> None:
    """Each finish field changes exactly the surfaces it names."""
    finish_names = {f.name for f in fields(DesignConfig) if f.name.endswith("_finish")}
    assert finish_names == set(FINISH_FIELDS)
    base_cfg = DesignConfig(plate_exposed_area_m2=0.05)
    base = _opticals(build_payload(base_cfg, CORNER_NOMINAL))
    for name, expected in FINISH_FIELDS.items():
        cfg = replace(base_cfg, **{name: "polished_al"})
        changed = _opticals(build_payload(cfg, CORNER_NOMINAL))
        diff = {k for k in base if base[k] != changed[k]}
        assert diff == expected, name


def test_with_kickplate_finish_sets_both() -> None:
    """The helper sets both kickplates and nothing else."""
    cfg = with_kickplate_finish(DesignConfig(), "silver_teflon_10mil")
    assert cfg.port_kickplate_finish == cfg.starboard_kickplate_finish == "silver_teflon_10mil"
    assert replace(cfg, port_kickplate_finish="az93", starboard_kickplate_finish="az93") == (
        DesignConfig()
    )


def test_cavity_view_factors() -> None:
    """Cavity is closed, rows sum to 1 and the lens fronts see +z more when operating."""
    view_open_z: dict[Pose, float] = {}
    for pose in (Pose.OPERATING, Pose.STOWED):
        vf = build_payload(DesignConfig(pose=pose), CORNER_NOMINAL).cavity_vf
        assert vf.leak_fraction < 1e-3
        assert np.allclose(vf.f.sum(axis=1), 1.0, atol=1e-9)
        lens = [vf.names.index("lens_vis_front"), vf.names.index("lens_swir_front")]
        j = vf.names.index("open_z")
        area = vf.areas_m2[lens]
        view_open_z[pose] = float(np.sum(area * vf.f[lens, j]) / np.sum(area))
    assert view_open_z[Pose.OPERATING] > 0.8
    assert view_open_z[Pose.STOWED] < 0.1


def test_imaging_nodes_own_radiating_area() -> None:
    """Every imaging node except the end fitting radiates; lens fronts have the aperture area."""
    for pose in (Pose.OPERATING, Pose.STOWED):
        model = build_payload(DesignConfig(pose=pose), CORNER_NOMINAL)
        area: dict[str, float] = {}
        for s in model.cavity_surfaces:
            area[s.node] = area.get(s.node, 0.0) + s.area_m2
        assert area["vis_lens_front"] == pytest.approx(0.25 * math.pi * VIS_APERTURE_D_M**2)
        assert area["vis_lens_barrel"] == pytest.approx(0.40 * 0.12 * 0.17, rel=1e-9)
        assert area["vis_camera"] == pytest.approx(0.25 * 0.12 * 0.17, rel=1e-9)
        assert area["camera_mount"] > area["vis_lens_barrel"]
        box = 2.0 * (0.12 * 0.10 + 0.12 * 0.07 + 0.10 * 0.07)
        imaging = sum(area[n] for n in model.imaging_nodes if n in area)
        assert imaging == pytest.approx(box, rel=1e-9)
        assert "end_fitting" not in area


def test_cavity_link_names_unique_and_prefixed() -> None:
    """Cavity radiation links carry the cav: prefix and unique names."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    names = [link.name for link in model.cavity_links]
    assert len(set(names)) == len(names)
    assert all(n.startswith("cav:") for n in names)


def test_cover_band_centred_on_stowed_lens_fronts() -> None:
    """The GIVEN cover is centred on the stowed lens fronts; the rest of +x is open."""
    y_lo, y_hi, z_lo, z_hi = cover_rect_m()
    assert 0.5 * (z_lo + z_hi) == pytest.approx(0.075)
    assert 0.5 * (y_lo + y_hi) == pytest.approx(0.0)
    assert z_hi - z_lo == pytest.approx(0.050)
    assert y_hi - y_lo == pytest.approx(0.100)
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    area = {s.name: s.area_m2 for s in model.cavity_surfaces}
    assert area["cover_inner"] == pytest.approx(0.005)
    assert area["open_x"] == pytest.approx(0.125 * 0.15 - 0.005)


def test_openings_fractions_sum_to_one() -> None:
    """Absorbed plus escaping fractions of every opening sum to 1."""
    model = build_payload(DesignConfig(), CORNER_NOMINAL)
    assert {o.name for o in model.openings} == {"open_z", "open_x"}
    for op in model.openings:
        assert sum(f for _, f in op.solar_fractions) + op.solar_escape == pytest.approx(1.0)
        assert sum(f for _, f in op.ir_fractions) + op.ir_escape == pytest.approx(1.0)


def test_heat_pipe_and_lens_switch() -> None:
    """Heat pipe replaces the Jetson strap; the lens switch puts the strap in series."""
    model = build_payload(DesignConfig(heat_pipe=True, lens_strap_switch=True), CORNER_NOMINAL)
    names = [c.name for c in model.conductors]
    assert STRAP_JETSON not in names
    pipe = _conductor(model, HEAT_PIPE).switch
    assert pipe is not None
    assert pipe.g_on_w_per_k == pytest.approx(0.37)
    assert pipe.g_off_w_per_k == pytest.approx(0.016)
    assert pipe.t_on_k == pytest.approx(c_to_k(2.0))
    sw = _conductor(model, STRAP_CAMERA).switch
    assert sw is not None
    assert sw.g_on_w_per_k == pytest.approx(1.0 / (1.0 / 0.16 + 1.0 / 0.9))
    assert sw.g_off_w_per_k < 0.02
    assert math.isinf(sw.q_max_w)


def test_cover_fraction_bounds() -> None:
    """Without the cover the whole +x face is open; with it the cover is a node face."""
    model = build_payload(DesignConfig(lens_cover=False), CORNER_NOMINAL)
    area = {s.name: s.area_m2 for s in model.cavity_surfaces}
    assert "cover_inner" not in area
    assert area["open_x"] == pytest.approx(0.125 * 0.15)
    assert "cover_outer" not in {s.name for s in model.exterior}
    caps = {n.name: n.capacitance_j_per_k for n in model.nodes}
    assert caps["cover"] == pytest.approx(0.05 * 0.1 * 0.00625 * 2700.0 * 896.0)
