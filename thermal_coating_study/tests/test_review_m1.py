"""Independent milestone-1 review checks of the physics core (env, finishes, radiation, solvers).

Every reference value here is derived in this file by a method that differs from the module
under test. The checks of the seven should-fix defects found by the review (see
``research/reviews/m1_physics_core_review.md``) were strict xfails and are now ordinary
regression tests.
"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from tcs import env
from tcs.finishes import FINISHES, get_finish, optical
from tcs.network import (
    compile_network,
    conductor_flows,
    link_conductances,
    loads_at_times,
    node_residual,
    radiation_flows,
    residual_jacobian,
    schedule_at,
    steady_loads,
    validate,
)
from tcs.radiation import box_patches, gebhart, radiation_links, rect_patch, view_factors
from tcs.solve import solve_cyclic, solve_steady, solve_transient
from tcs.types import (
    CORNER_COLD,
    CORNER_HOT,
    CORNER_NOMINAL,
    SIGMA_W_PER_M2_K4,
    Attitude,
    Conductor,
    EnvParams,
    FinishState,
    FloatArray,
    LoadSchedule,
    Network,
    Node,
    OrbitCase,
    Patch,
    RadLink,
    SwitchSense,
    ThermalSwitch,
    ViewFactors,
)

H = 410.0e3
R_E = 6378.14e3
R_S = R_E + 30.0e3
R_SAT = R_E + H
UNIT = EnvParams("UNIT", 1.0, 1.0, 1.0)
# LVLH normals: nadir, ram, wake, -y, +y, zenith.
FACES: FloatArray = np.array(
    [[0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64
)  # np.ndarray[float64, (6, 3)]
NADIR, RAM, WAKE, MINUS_Y, PLUS_Y, ZENITH = range(6)


def _vec(x: float, y: float, z: float) -> FloatArray:
    """Return a float64 3-vector."""
    return np.array([x, y, z], dtype=np.float64)


def _sun_lvlh_inertial(u: float, beta: float) -> tuple[FloatArray, bool]:
    """Return the Sun vector in LVLH and the sunlit flag from an inertial orbit model."""
    e1 = _vec(1.0, 0.0, 0.0)
    e2 = _vec(0.0, 1.0, 0.0)
    h_hat = np.cross(e1, e2)
    sun = math.cos(beta) * e1 + math.sin(beta) * h_hat
    r_hat = math.cos(u) * e1 + math.sin(u) * e2
    v_hat = -math.sin(u) * e1 + math.cos(u) * e2
    z_ax = -r_hat
    y_ax = np.cross(z_ax, v_hat)
    r_vec = R_SAT * r_hat
    along = float(r_vec @ sun)
    off_axis = float(np.linalg.norm(r_vec - along * sun))
    lit = not (along < 0.0 and off_axis < R_E)
    return np.array([sun @ v_hat, sun @ y_ax, sun @ z_ax]), lit


def _cone_grid(n_alpha: int, n_psi: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ray directions into the Earth disc, their solid angles and the hit normals."""
    rho = math.asin(R_S / R_SAT)
    alpha = (np.arange(n_alpha) + 0.5) * rho / n_alpha
    psi = (np.arange(n_psi) + 0.5) * 2.0 * math.pi / n_psi
    a2, p2 = np.meshgrid(alpha, psi, indexing="ij")
    dirs = np.stack([np.sin(a2) * np.cos(p2), np.sin(a2) * np.sin(p2), np.cos(a2)], axis=-1)
    dirs = dirs.reshape(-1, 3)  # np.ndarray[float64, (M, 3)]
    d_omega = (np.sin(a2) * (rho / n_alpha) * (2.0 * math.pi / n_psi)).ravel()
    center = _vec(0.0, 0.0, R_SAT)
    b = dirs @ center
    dist = b - np.sqrt(np.clip(b**2 - (R_SAT**2 - R_S**2), 0.0, None))
    normals = (dirs * dist[:, None] - center) / R_S  # np.ndarray[float64, (M, 3)]
    return dirs, d_omega, normals


def _tilted(gamma_deg: float, azimuth_rad: float) -> FloatArray:
    """Return a unit normal at angle gamma from nadir with a given azimuth about nadir."""
    g = math.radians(gamma_deg)
    return _vec(
        math.sin(g) * math.cos(azimuth_rad), math.sin(g) * math.sin(azimuth_rad), math.cos(g)
    )


# --------------------------------------------------------------------------- env


def test_sun_vector_and_eclipse_from_inertial_orbit() -> None:
    """Direct solar and the sunlit flag follow an inertial-frame orbit built here."""
    n_steps = 48
    for beta_deg in (60.0, 20.0, -35.0):
        fh = env.face_fluxes(FACES, OrbitCase(beta_deg, H, UNIT), n_steps)
        for k in range(n_steps):
            sun, lit = _sun_lvlh_inertial(2.0 * math.pi * k / n_steps, math.radians(beta_deg))
            assert bool(fh.sunlit[k]) == lit
            expected = np.clip(FACES @ sun, 0.0, None) * float(lit)
            np.testing.assert_allclose(fh.solar_w_per_m2[k], expected, atol=1e-12)


def test_positive_beta_lights_minus_y_and_time_zero_is_noon() -> None:
    """At positive beta the -y face is lit, +y is dark, and t = 0 has the Sun at zenith side."""
    fh = env.face_fluxes(FACES, OrbitCase(50.0, H, UNIT), 4)
    assert fh.t_s[0] == 0.0
    assert fh.solar_w_per_m2[0, ZENITH] == pytest.approx(math.cos(math.radians(50.0)))
    assert fh.solar_w_per_m2[0, MINUS_Y] == pytest.approx(math.sin(math.radians(50.0)))
    assert float(fh.solar_w_per_m2[:, PLUS_Y].max()) == 0.0
    assert fh.solar_w_per_m2[1, WAKE] == pytest.approx(math.cos(math.radians(50.0)))
    assert fh.solar_w_per_m2[1, RAM] == 0.0


def test_named_attitudes_put_documented_face_on_ram() -> None:
    """Each named attitude maps the documented body face to ram and keeps +z on nadir."""
    ram = _vec(1.0, 0.0, 0.0)
    on_ram = {
        Attitude.XVV_POS: _vec(1.0, 0.0, 0.0),
        Attitude.XVV_NEG: _vec(-1.0, 0.0, 0.0),
        Attitude.YVV_POS: _vec(0.0, 1.0, 0.0),
        Attitude.YVV_NEG: _vec(0.0, -1.0, 0.0),
    }
    for attitude, body_face in on_ram.items():
        r = env.attitude_matrix(attitude)
        np.testing.assert_allclose(r @ body_face, ram, atol=1e-12)
        np.testing.assert_allclose(r @ _vec(0.0, 0.0, 1.0), _vec(0.0, 0.0, 1.0), atol=1e-12)
        assert float(np.linalg.det(r)) == pytest.approx(1.0)
    r_neg = env.attitude_matrix(Attitude.XVV_NEG)
    np.testing.assert_allclose(r_neg @ _vec(0.0, 1.0, 0.0), _vec(0.0, -1.0, 0.0), atol=1e-12)


def test_view_factor_tilted_plates_against_solid_angle_integral() -> None:
    """The closed-form Earth view factor matches a solid-angle integral for tilted plates."""
    dirs, d_omega, _ = _cone_grid(500, 900)
    for gamma in (0.0, 15.0, 19.3, 40.0, 75.0, 90.0, 105.0, 120.0, 140.0, 155.0, 161.0, 175.0):
        for azimuth in (0.0, 1.1, 4.0):
            n = _tilted(gamma, azimuth)
            mine = float((np.clip(dirs @ n, 0.0, None) * d_omega).sum() / math.pi)
            assert env.earth_view_factor(3.0 * n, H) == pytest.approx(mine, abs=2e-6)


def test_albedo_against_solid_angle_integral() -> None:
    """Albedo on side and partly-viewing tilted faces matches an independent integration."""
    dirs, d_omega, normals = _cone_grid(240, 480)
    faces = np.array(
        [FACES[MINUS_Y], FACES[PLUS_Y], FACES[RAM], _tilted(120.0, -0.5 * math.pi), FACES[NADIR]]
    )  # np.ndarray[float64, (5, 3)]
    weights = np.clip(dirs @ faces.T, 0.0, None) * d_omega[:, None] / math.pi  # (M, 5)
    n_steps = 36
    for beta_deg in (0.0, 60.0):
        fh = env.face_fluxes(faces, OrbitCase(beta_deg, H, UNIT), n_steps, sza_correction=False)
        mine = np.empty((n_steps, faces.shape[0]))  # np.ndarray[float64, (T, 5)]
        for k in range(n_steps):
            sun, _ = _sun_lvlh_inertial(2.0 * math.pi * k / n_steps, math.radians(beta_deg))
            mine[k] = np.clip(normals @ sun, 0.0, None) @ weights
        np.testing.assert_allclose(fh.albedo_w_per_m2, mine, atol=5e-5)
        np.testing.assert_allclose(fh.albedo_w_per_m2.mean(axis=0), mine.mean(axis=0), rtol=2e-3)


def test_sza_correction_adds_polynomial_to_albedo() -> None:
    """The default correction scales albedo by (a + c(SZA)) / a with the TM polynomial."""
    coeff = (1.3798e-3, -2.1793e-5, 6.0372e-8, 4.9115e-9)
    n_steps = 72
    orbit = OrbitCase(60.0, H, env.ENV_COLD)
    on = env.face_fluxes(FACES, orbit, n_steps).albedo_w_per_m2
    off = env.face_fluxes(FACES, orbit, n_steps, sza_correction=False).albedo_w_per_m2
    u = 2.0 * math.pi * np.arange(n_steps) / n_steps
    sza = np.degrees(np.arccos(np.clip(math.cos(math.radians(60.0)) * np.cos(u), -1.0, 1.0)))
    z = np.clip(sza, 0.0, 90.0)
    corr = coeff[0] * z + coeff[1] * z**2 + coeff[2] * z**3 + coeff[3] * z**4
    scale = (env.ENV_COLD.albedo + corr) / env.ENV_COLD.albedo
    np.testing.assert_allclose(on, off * scale[:, None], rtol=1e-12, atol=1e-12)
    ratio = on[:, NADIR].mean() / off[:, NADIR].mean()
    assert ratio == pytest.approx(1.74, abs=0.02)


def test_eclipse_edge_sampling_error_is_at_most_one_step() -> None:
    """The sampled eclipse duration is within one step, and side-face solar within 0.7 %."""
    period = env.orbit_period_s(H)
    for n_steps, rel_tol in ((90, 0.03), (360, 0.007)):
        worst_s = 0.0
        worst_rel = 0.0
        for beta_deg in np.arange(2.0, 69.5, 1.5):
            fh = env.face_fluxes(FACES[MINUS_Y], OrbitCase(float(beta_deg), H, UNIT), n_steps)
            frac = env.eclipse_fraction(float(beta_deg), H)
            worst_s = max(worst_s, abs((1.0 - float(fh.sunlit.mean()) - frac) * period))
            exact = math.sin(math.radians(float(beta_deg))) * (1.0 - frac)
            worst_rel = max(worst_rel, abs(float(fh.solar_w_per_m2.mean()) / exact - 1.0))
        assert worst_s <= period / n_steps * 1.001
        assert worst_rel < rel_tol


def test_envelope_sets_take_each_parameter_at_its_own_90_min_extreme() -> None:
    """ENV_HOT and ENV_COLD equal the per-parameter extremes of the 90-minute paired sets."""
    hot = [env.ENV_SETS[f"HOT_90min_{k}"] for k in ("maxAlb", "comb", "maxOLR")]
    cold = [env.ENV_SETS[f"COLD_90min_{k}"] for k in ("minAlb", "comb", "minOLR")]
    assert env.ENV_HOT.albedo == max(e.albedo for e in hot)
    assert env.ENV_HOT.olr_w_per_m2 == max(e.olr_w_per_m2 for e in hot)
    assert env.ENV_COLD.albedo == min(e.albedo for e in cold)
    assert env.ENV_COLD.olr_w_per_m2 == min(e.olr_w_per_m2 for e in cold)
    assert all(e.solar_w_per_m2 == env.ENV_HOT.solar_w_per_m2 == 1414.0 for e in hot)
    assert all(e.solar_w_per_m2 == env.ENV_COLD.solar_w_per_m2 == 1322.0 for e in cold)


def test_envelope_bounds_paired_sets_by_a_few_kelvin() -> None:
    """A nadir plate under the envelope is 1 to 7 K beyond the worst 90-minute paired set."""
    sigma = SIGMA_W_PER_M2_K4

    def plate_temp(e: EnvParams, absorptance: float, emittance: float) -> float:
        """Return the orbit-average equilibrium temperature of an adiabatic-backed plate."""
        fh = env.face_fluxes(FACES[NADIR], OrbitCase(0.0, H, e), 120)
        q = absorptance * float((fh.solar_w_per_m2 + fh.albedo_w_per_m2).mean())
        q += emittance * float(fh.earth_ir_w_per_m2.mean())
        return float((q / (emittance * sigma)) ** 0.25)

    for absorptance, emittance in ((0.16, 0.91), (0.70, 0.855)):
        hot_pairs = [env.ENV_SETS[f"HOT_90min_{k}"] for k in ("maxAlb", "comb", "maxOLR")]
        cold_pairs = [env.ENV_SETS[f"COLD_90min_{k}"] for k in ("minAlb", "comb", "minOLR")]
        d_hot = plate_temp(env.ENV_HOT, absorptance, emittance) - max(
            plate_temp(e, absorptance, emittance) for e in hot_pairs
        )
        d_cold = plate_temp(env.ENV_COLD, absorptance, emittance) - min(
            plate_temp(e, absorptance, emittance) for e in cold_pairs
        )
        assert 1.0 < d_hot < 7.0
        assert -7.0 < d_cold < -1.0


# ---------------------------------------------------------------------- finishes


def test_finish_bands_match_inputs_8a1() -> None:
    """Band ends equal the INPUTS.md section 8A.1 values typed here by the reviewer."""
    az = get_finish("az93")
    assert (az.absorptance_new.nom, az.absorptance_aged.nom, az.absorptance_aged.hi) == (
        0.15,
        0.16,
        0.18,
    )
    assert (az.emittance.lo, az.emittance.nom) == (0.87, 0.91)
    t10 = get_finish("silver_teflon_10mil")
    assert (t10.absorptance_new.nom, t10.absorptance_aged.hi) == (0.09, 0.11)
    assert (t10.emittance.lo, t10.emittance.nom) == (0.80, 0.85)
    t5 = get_finish("silver_teflon_5mil")
    assert (t5.absorptance_new.nom, t5.absorptance_aged.hi) == (0.08, 0.10)
    assert (t5.emittance.lo, t5.emittance.nom) == (0.74, 0.78)
    ca = get_finish("clear_anodize")
    assert (ca.absorptance_new.lo, ca.absorptance_new.hi) == (0.27, 0.70)
    assert (ca.emittance.lo, ca.emittance.hi) == (0.67, 0.88)
    assert ca.absorptance_aged.lo == pytest.approx(0.28)
    assert ca.absorptance_aged.hi == pytest.approx(0.76)
    ba = get_finish("black_anodize")
    assert (ba.absorptance_new.nom, ba.absorptance_new.hi) == (0.70, 0.90)
    assert (ba.emittance.lo, ba.emittance.hi) == (0.82, 0.89)
    assert optical(get_finish("polished_al"), FinishState.NEW, CORNER_NOMINAL).absorptance == 0.14
    assert optical(get_finish("polished_al"), FinishState.NEW, CORNER_NOMINAL).emittance == 0.03
    ranges = {
        "chromate": (0.24, 0.50, 0.04, 0.14),
        "vda_tape": (0.08, 0.20, 0.02, 0.04),
        "electroless_nickel": (0.39, 0.42, 0.07, 0.09),
        "bare_copper": (0.30, 0.32, 0.02, 0.04),
    }
    for name, (a_lo, a_hi, e_lo, e_hi) in ranges.items():
        f = get_finish(name)
        assert (f.absorptance_new.lo, f.absorptance_new.hi) == (a_lo, a_hi)
        assert (f.emittance.lo, f.emittance.hi) == (e_lo, e_hi)
    assert get_finish("bare_copper").absorptance_aged.hi == 0.55


def test_corners_and_aging_point_the_right_way() -> None:
    """The hot corner has the higher absorptance and lower emittance; aging never brightens."""
    for finish in FINISHES.values():
        for state in FinishState:
            hot = optical(finish, state, CORNER_HOT)
            nom = optical(finish, state, CORNER_NOMINAL)
            cold = optical(finish, state, CORNER_COLD)
            assert hot.absorptance >= nom.absorptance >= cold.absorptance
            assert hot.emittance <= nom.emittance <= cold.emittance
        for corner in (CORNER_COLD, CORNER_NOMINAL, CORNER_HOT):
            new = optical(finish, FinishState.NEW, corner)
            aged = optical(finish, FinishState.AGED, corner)
            assert aged.absorptance >= new.absorptance
            assert aged.emittance == new.emittance


def test_clear_anodize_nominal_is_the_reviewed_value() -> None:
    """The clear anodize nominal equals the nominal carried by the coatings review."""
    nom = optical(get_finish("clear_anodize"), FinishState.NEW, CORNER_NOMINAL)
    assert nom.absorptance == pytest.approx(0.40, abs=0.02)
    assert nom.emittance == pytest.approx(0.84, abs=0.02)


# --------------------------------------------------------------------- radiation


def _inward_box(size: FloatArray) -> list[Patch]:
    """Return the six inward-facing walls of a box at the origin, one surface per wall."""
    return [
        rect_patch(p.name, p.name, p.origin, p.edge_v, p.edge_u)
        for p in box_patches("w", _vec(0.0, 0.0, 0.0), size)
    ]


def _link_net_flows(links: tuple[RadLink, ...], temps: dict[str, float]) -> dict[str, float]:
    """Return the net radiative heat leaving each node through a set of links, W."""
    out = dict.fromkeys(temps, 0.0)
    for link in links:
        q = SIGMA_W_PER_M2_K4 * link.area_factor_m2
        q *= temps[link.node_a] ** 4 - temps[link.node_b] ** 4
        out[link.node_a] += q
        out[link.node_b] -= q
    return out


def test_gebhart_two_surface_hand_case() -> None:
    """A convex body in an enclosure gives A1 / (1/e1 + (A1/A2)(1/e2 - 1)) = 4/11 m^2."""
    f = np.array([[0.0, 1.0], [0.25, 0.75]])
    eps = np.array([0.5, 0.25])
    areas = np.array([1.0, 4.0])
    b = gebhart(f, eps)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-14)
    assert eps[0] * areas[0] * b[0, 1] == pytest.approx(4.0 / 11.0, rel=1e-13)
    assert eps[1] * areas[1] * b[1, 0] == pytest.approx(4.0 / 11.0, rel=1e-13)
    links = radiation_links(ViewFactors(("s1", "s2"), areas, f, 0.0), eps, ["n1", "n2"])
    assert len(links) == 1
    assert links[0].area_factor_m2 == pytest.approx(4.0 / 11.0, rel=1e-13)


def test_links_match_radiosity_solution_for_3_4_5_duct() -> None:
    """Links reproduce the radiosity-method heat flows of a 3-4-5 triangular duct."""
    areas = np.array([3.0, 4.0, 5.0])
    f = np.array([[0.0, 1.0 / 3.0, 2.0 / 3.0], [0.25, 0.0, 0.75], [0.4, 0.6, 0.0]])
    eps = np.array([0.8, 0.3, 0.55])
    vf = ViewFactors(("a", "b", "c"), areas, f, 0.0)

    def radiosity_flows(temps: FloatArray) -> FloatArray:
        """Return the net heat leaving each surface from the radiosity equations."""
        e_b = SIGMA_W_PER_M2_K4 * temps**4
        j = np.linalg.solve(np.eye(3) - (1.0 - eps)[:, None] * f, eps * e_b)
        out: FloatArray = areas * (j - f @ j)
        return out

    temps = np.array([350.0, 250.0, 300.0])
    got = _link_net_flows(radiation_links(vf, eps, ["a", "b", "c"]), dict(zip("abc", temps)))
    np.testing.assert_allclose([got[k] for k in "abc"], radiosity_flows(temps), rtol=1e-12)
    assert sum(got.values()) == pytest.approx(0.0, abs=1e-9)
    merged = radiation_links(vf, eps, ["a", "m", "m"])
    assert [link.name for link in merged] == ["rad:a:m"]
    temps_m = np.array([350.0, 280.0, 280.0])
    q_a = _link_net_flows(merged, {"a": 350.0, "m": 280.0})["a"]
    assert q_a == pytest.approx(radiosity_flows(temps_m)[0], rel=1e-12)


def _gauss_parallel_strip(x_lo: float, x_hi: float) -> float:
    """Return F from a 1 x 2 floor to a ceiling strip 1 m above it by Gauss quadrature."""
    g, w = np.polynomial.legendre.leggauss(20)

    def nodes(a: float, b: float) -> tuple[FloatArray, FloatArray]:
        """Return Gauss nodes and weights on an interval."""
        return 0.5 * (b - a) * g + 0.5 * (a + b), 0.5 * (b - a) * w

    xs, wx = nodes(-0.5, 0.5)
    ys, wy = nodes(-1.0, 1.0)
    xt, wxt = nodes(x_lo, x_hi)
    yt, wyt = nodes(-1.0, 1.0)
    dx = xs[:, None, None, None] - xt[None, None, :, None]
    dy = ys[None, :, None, None] - yt[None, None, None, :]
    kernel = 1.0 / (math.pi * (dx**2 + dy**2 + 1.0) ** 2)
    wts = wx[:, None, None, None] * wy[None, :, None, None]
    wts = wts * wxt[None, None, :, None] * wyt[None, None, None, :]
    return float((kernel * wts).sum() / 2.0)


def test_monte_carlo_view_factor_to_offset_strips() -> None:
    """Ray-cast factors to two unequal ceiling strips match Gauss quadrature."""
    walls = [p for p in _inward_box(_vec(1.0, 2.0, 1.0)) if p.name != "w:+z"]
    strip_a = rect_patch("cA", "cA", _vec(-0.5, -1.0, 0.5), _vec(0.0, 2.0, 0.0), _vec(0.3, 0, 0))
    strip_b = rect_patch("cB", "cB", _vec(-0.2, -1.0, 0.5), _vec(0.0, 2.0, 0.0), _vec(0.7, 0, 0))
    vf = view_factors([*walls, strip_a, strip_b], 200_000, 5)
    floor = vf.names.index("w:-z")
    assert vf.leak_fraction == 0.0
    assert vf.f[floor, vf.names.index("cA")] == pytest.approx(
        _gauss_parallel_strip(-0.5, -0.2), abs=2.5e-3
    )
    assert vf.f[floor, vf.names.index("cB")] == pytest.approx(
        _gauss_parallel_strip(-0.2, 0.5), abs=2.5e-3
    )
    g = vf.areas_m2[:, None] * vf.f
    np.testing.assert_allclose(g, g.T, atol=1e-8)
    np.testing.assert_allclose(vf.f.sum(axis=1), 1.0, atol=1e-9)


def test_box_resting_on_a_wall_needs_cut_out_and_no_contact_face() -> None:
    """A box on a wall is leak-free only if its contact face and footprint are left out."""
    cube = _inward_box(_vec(1.0, 1.0, 1.0))
    box = list(box_patches("box", _vec(0.0, 0.0, -0.35), _vec(0.4, 0.4, 0.3)))
    naive = view_factors([*cube, *box], 60_000, 4, max_leak=0.5)
    assert naive.leak_fraction == pytest.approx(0.2, abs=0.01)

    def strip(name: str, x0: float, x1: float, y0: float, y1: float) -> Patch:
        """Return one upward-facing floor strip."""
        return rect_patch(
            name, "w:-z", _vec(x0, y0, -0.5), _vec(x1 - x0, 0.0, 0.0), _vec(0.0, y1 - y0, 0.0)
        )

    floor = [
        strip("f1", -0.5, -0.2, -0.5, 0.5),
        strip("f2", 0.2, 0.5, -0.5, 0.5),
        strip("f3", -0.2, 0.2, -0.5, -0.2),
        strip("f4", -0.2, 0.2, 0.2, 0.5),
    ]
    good = view_factors(
        [p for p in cube if p.name != "w:-z"] + floor + [p for p in box if p.name != "box:-z"],
        60_000,
        4,
    )
    assert good.leak_fraction == 0.0
    assert good.areas_m2[good.names.index("box")] == pytest.approx(0.64)
    assert good.areas_m2[good.names.index("w:-z")] == pytest.approx(0.84)


def test_thin_two_sided_partition_view_factors() -> None:
    """Each side of a zero-thickness partition is seen only by the wall it faces."""
    walls = _inward_box(_vec(2.0, 1.0, 1.0))
    left = rect_patch("pl", "part_l", _vec(0.0, -0.5, -0.5), _vec(0, 0, 1.0), _vec(0, 1.0, 0))
    right = rect_patch("pr", "part_r", _vec(0.0, -0.5, -0.5), _vec(0, 1.0, 0), _vec(0, 0, 1.0))
    vf = view_factors([*walls, left, right], 60_000, 3)
    wall_l = vf.names.index("w:-x")
    wall_r = vf.names.index("w:+x")
    assert vf.f[wall_l, vf.names.index("part_r")] == 0.0
    assert vf.f[wall_r, vf.names.index("part_l")] == 0.0
    assert vf.f[wall_l, vf.names.index("part_l")] == pytest.approx(0.1998, abs=0.006)
    assert vf.f[wall_r, vf.names.index("part_r")] == pytest.approx(0.1998, abs=0.006)


def test_back_side_hit_is_rejected_or_not_credited_to_the_front() -> None:
    """A one-sided free-standing patch must not couple to surfaces behind it."""
    walls = _inward_box(_vec(2.0, 1.0, 1.0))
    right = rect_patch("pr", "part_r", _vec(0.0, -0.5, -0.5), _vec(0, 1.0, 0), _vec(0, 0, 1.0))
    try:
        vf = view_factors([*walls, right], 60_000, 3)
    except ValueError, RuntimeError:
        return
    assert vf.f[vf.names.index("w:-x"), vf.names.index("part_r")] == 0.0


def test_reciprocity_failure_is_not_silent() -> None:
    """An enclosure that cannot be made reciprocal raises instead of returning a matrix."""
    big = rect_patch("big", "big", _vec(-1.0, -1.0, 0.0), _vec(2.0, 0, 0), _vec(0, 2.0, 0))
    small = rect_patch("small", "small", _vec(-0.25, -0.25, 0.5), _vec(0, 0.5, 0), _vec(0.5, 0, 0))
    try:
        vf = view_factors([big, small], 20_000, 1)
    except ValueError, RuntimeError:
        return
    g = vf.areas_m2[:, None] * vf.f
    assert abs(float(g[0, 1] - g[1, 0])) < 1e-6


# ------------------------------------------------------------ network and solve


def _node(name: str, cap: float, temp_k: float = 300.0) -> Node:
    """Return a diffusion node."""
    return Node(name, cap, False, temp_k)


def _bound(name: str, temp_k: float) -> Node:
    """Return a boundary node."""
    return Node(name, 0.0, True, temp_k)


def _rc(cap: float, g: float, t_b: float) -> Network:
    """Return one diffusion node tied to one boundary node by a conductor."""
    return Network(
        (_node("a", cap, t_b), _bound("b", t_b)), (Conductor("ab", "a", "b", g, None),), ()
    )


def _random_switched_network(seed: int) -> Network:
    """Return a random 11-node network with radiation and three switches, two limited."""
    rng = np.random.default_rng(seed)
    n_free = 9
    nodes = [_node(f"n{i}", float(rng.uniform(1.0, 500.0))) for i in range(n_free)]
    nodes += [_bound("space", 3.0), _bound("fac", 288.0)]
    names = [n.name for n in nodes]
    conds: list[Conductor] = []
    rads: list[RadLink] = [RadLink("rs", "n0", "space", 0.03)]
    for i in range(n_free):
        j = int(rng.integers(0, len(nodes)))
        j = (i + 1) % len(nodes) if j == i else j
        conds.append(Conductor(f"c{i}", names[i], names[j], float(rng.uniform(0.02, 3.0)), None))
        k = int(rng.integers(0, len(nodes)))
        if k != i:
            rads.append(RadLink(f"r{i}", names[i], names[k], float(rng.uniform(1e-3, 0.05))))
    sw_a = ThermalSwitch(2.0, 0.02, 275.0, 273.0, SwitchSense.COLDER_END, 3.0, True)
    sw_b = ThermalSwitch(1.0, 0.01, 275.0, 273.0, SwitchSense.NODE_A, math.inf, False)
    sw_c = ThermalSwitch(5.0, 0.03, 275.0, 273.0, SwitchSense.NODE_B, 0.5, True)
    conds.append(Conductor("s1", "n1", "n2", 0.0, sw_a))
    conds.append(Conductor("s2", "n3", "n4", 0.0, sw_b))
    conds.append(Conductor("s3", "n5", "fac", 0.0, sw_c))
    return Network(tuple(nodes), tuple(conds), tuple(rads))


def test_jacobian_matches_central_differences_on_random_switched_network() -> None:
    """The analytic Jacobian equals central differences with saturated limited switches."""
    net = _random_switched_network(42)
    validate(net)
    cn = compile_network(net)
    rng = np.random.default_rng(7)
    for _ in range(8):
        temps = rng.uniform(150.0, 400.0, cn.n)
        loads = rng.uniform(-5.0, 20.0, cn.n)
        states = tuple(bool(x) for x in rng.integers(0, 2, 3))
        g, q_max = link_conductances(cn, states)
        res, jac = residual_jacobian(cn, temps, loads, g, q_max, with_jacobian=True)
        assert jac is not None
        fd = np.empty_like(jac)
        for j in range(cn.n):
            step = np.zeros(cn.n)
            step[j] = 1e-4
            up, _ = residual_jacobian(cn, temps + step, loads, g, q_max, with_jacobian=False)
            dn, _ = residual_jacobian(cn, temps - step, loads, g, q_max, with_jacobian=False)
            fd[:, j] = (up - dn) / 2e-4
        np.testing.assert_allclose(jac, fd, atol=1e-7 * max(1.0, float(np.abs(jac).max())))
        assert float(res.sum()) == pytest.approx(float(loads.sum()), abs=1e-9)


def test_soft_limit_never_exceeds_q_max_and_steady_solution_balances() -> None:
    """A limited switch carries at most q_max, and the steady residual closes."""
    net = _random_switched_network(42)
    rng = np.random.default_rng(3)
    loads = np.concatenate([rng.uniform(0.0, 10.0, 9), [0.0, 0.0]])
    res = solve_steady(net, loads, (True, False, True))
    assert res.converged
    assert float(np.abs(node_residual(net, res.temps_k, loads, (True, False, True))).max()) < 1e-6
    cn = compile_network(net)
    g, q_max = link_conductances(cn, (True, False, True))
    q_lin = g * (res.temps_k[cn.cond_a] - res.temps_k[cn.cond_b])
    limited = np.isfinite(q_max)
    assert int(limited.sum()) == 2
    assert bool(np.any(np.abs(q_lin[limited]) > q_max[limited]))
    flows = conductor_flows(net, res.temps_k, (True, False, True))
    assert bool(np.all(np.abs(flows[limited]) <= q_max[limited]))


def test_stiff_network_transient_matches_radau_reference() -> None:
    """Tiny capacitance, a radiation-only node, a weak link and a 500 W step stay accurate."""
    net = Network(
        (
            _node("plate", 900.0),
            _node("tiny", 1e-6),
            _node("radonly", 50.0),
            _node("slow", 300.0),
            _node("hot", 20.0),
            _bound("space", 3.0),
            _bound("fac", 288.15),
        ),
        (
            Conductor("p_t", "plate", "tiny", 5.0, None),
            Conductor("t_f", "tiny", "fac", 0.3, None),
            Conductor("weak", "plate", "slow", 0.02, None),
            Conductor("p_h", "plate", "hot", 0.2, None),
        ),
        (
            RadLink("p_s", "plate", "space", 0.05),
            RadLink("ro_p", "radonly", "plate", 0.004),
            RadLink("ro_s", "radonly", "space", 0.002),
            RadLink("h_s", "hot", "space", 0.001),
        ),
    )
    caps = np.array([900.0, 1e-6, 50.0, 300.0, 20.0])
    knots = [0.0, 1000.0, 1000.001, 2000.0, 2000.001, 3000.0]
    q = np.zeros((5, 7))  # np.ndarray[float64, (M, N)]
    q[:, 0] = 10.0
    q[2:4, 4] = 500.0
    sched = LoadSchedule(np.array(knots[:5]), q, None)
    start = solve_steady(net, q[0]).temps_k

    def rhs(t: float, y: FloatArray) -> FloatArray:
        """Return dT/dt of the diffusion nodes."""
        temps = np.concatenate([y, [3.0, 288.15]])
        out: FloatArray = node_residual(net, temps, schedule_at(sched, t), ())[:5] / caps
        return out

    y = start[:5].copy()
    for t0, t1 in zip(knots[:-1], knots[1:]):
        y = solve_ivp(rhs, (t0, t1), y, method="Radau", rtol=1e-9, atol=1e-9).y[:, -1]
    out = solve_transient(net, sched, start, 3000.0, 15.0)
    fine = solve_transient(net, sched, start, 3000.0, 3.75)
    np.testing.assert_allclose(out.temps_k[-1, :5], y, atol=0.15)
    np.testing.assert_allclose(fine.temps_k[-1, :5], y, atol=0.015)
    assert float(out.temps_k[:, 4].max()) > 1400.0


def test_cycle_energy_balance_and_periodic_wrap() -> None:
    """Over a converged cycle the load energy equals the energy radiated to the sink."""
    period = 5566.0
    net = Network(
        (_node("plate", 900.0), _node("inner", 150.0), _bound("space", 3.0)),
        (Conductor("link", "plate", "inner", 0.2, None),),
        (RadLink("r", "plate", "space", 0.05), RadLink("ri", "inner", "plate", 0.01)),
    )
    t = np.array([0.0, 0.6 * period, 0.6 * period + 1e-3, period - 1e-3])
    q = np.zeros((4, 3))  # np.ndarray[float64, (M, N)]
    q[:2, 0] = 30.0
    q[2:, 0] = 5.0
    q[:, 1] = 2.0
    sched = LoadSchedule(t, q, period)
    assert schedule_at(sched, period)[0] == pytest.approx(30.0)
    assert schedule_at(sched, 3.0 * period + 0.3 * period)[0] == pytest.approx(30.0)
    assert schedule_at(sched, period - 0.5e-3)[0] == pytest.approx(17.5)
    assert steady_loads(sched)[0] == pytest.approx(0.6 * 30.0 + 0.4 * 5.0, abs=1e-4)
    out = solve_cyclic(net, sched, 15.0, 1e-6, 400)
    assert out.converged
    loads = loads_at_times(sched, out.t_s)
    to_space = np.array([radiation_flows(net, temps)[0] for temps in out.temps_k])
    e_in = float(np.trapezoid(loads[:, 0] + loads[:, 1], out.t_s))
    e_out = float(np.trapezoid(to_space, out.t_s))
    assert e_out == pytest.approx(e_in, rel=1e-4)


def test_load_step_on_a_large_capacitance_node_integrates() -> None:
    """A 1 ms load step on a 50 kJ/K node integrates without a Newton failure."""
    sched = LoadSchedule(
        np.array([0.0, 1000.0, 1000.001]), np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]]), None
    )
    out = solve_transient(_rc(5.0e4, 1.0, 300.0), sched, np.array([300.0, 300.0]), 3000.0, 15.0)
    exact = 300.0 + 10.0 * (1.0 - math.exp(-(3000.0 - 1000.0005) / 5.0e4))
    assert out.temps_k[-1, 0] == pytest.approx(exact, abs=1e-3)


def test_cyclic_converged_means_within_tolerance_of_periodic_state() -> None:
    """A converged cyclic result lies within tol_k of the analytic periodic mean."""
    cap, g, t_b, q0, q1, period = 2.0e4, 0.5, 280.0, 10.0, 8.0, 5566.0
    m = 90
    ts = np.arange(m) * period / m
    q = np.zeros((m, 2))  # np.ndarray[float64, (M, N)]
    q[:, 0] = q0 + q1 * np.sin(2.0 * math.pi * ts / period)
    tol = 0.01
    out = solve_cyclic(
        _rc(cap, g, t_b), LoadSchedule(ts, q, period), 62.0, tol, 400, np.array([250.0, t_b])
    )
    assert out.converged
    mean = float(np.trapezoid(out.temps_k[:, 0], out.t_s)) / period
    assert abs(mean - (t_b + q0 / g)) < tol
