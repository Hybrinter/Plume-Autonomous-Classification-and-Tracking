"""Tests for tcs.env: view factors, eclipse, attitudes and per-face flux.

The tests after the helper ``_vec`` are independent review checks: every reference value
is derived here by a method that differs from the module under test.
"""

import math
import time

import numpy as np
import pytest
from tcs import env
from tcs.types import Attitude, EnvParams, FloatArray, OrbitCase

H = env.DEFAULT_ALTITUDE_M
UNIT = EnvParams("UNIT", 1.0, 1.0, 1.0)
# Flux sets of the hot and cold example cases (study.json), entered here explicitly.
HOT = EnvParams("HOT", 1414.0, 0.31, 274.0)
COLD = EnvParams("COLD", 1322.0, 0.16, 200.0)
R_E = 6378.14e3
R_S = R_E + 30.0e3
R_SAT = R_E + H

# LVLH face normals: nadir, ram, wake, -y (port in +XVV), +y (starboard), zenith.
FACES: FloatArray = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)  # np.ndarray[float64, (6, 3)]
NADIR, RAM, WAKE, MINUS_Y, PLUS_Y, ZENITH = range(6)


def _tilted(gamma_deg: float) -> FloatArray:
    """Return a normal at angle gamma from nadir, tilted toward ram."""
    g = math.radians(gamma_deg)
    return np.array([math.sin(g), 0.0, math.cos(g)])


def test_constants_match_scoping() -> None:
    """Earth radius, mu and altitude match the scoping script."""
    assert env.R_EARTH_M == 6378.14e3
    assert env.MU_EARTH_M3_PER_S2 == 3.986004418e14
    assert env.DEFAULT_ALTITUDE_M == 410.0e3
    assert env.orbit_period_s(H) == pytest.approx(5566.0, abs=0.5)


def test_view_factors_410km() -> None:
    """Nadir, side and zenith view factors at 410 km."""
    assert env.earth_view_factor(FACES[NADIR], H) == pytest.approx(0.8912, abs=5e-4)
    for i in (RAM, WAKE, MINUS_Y, PLUS_Y):
        assert env.earth_view_factor(FACES[i], H) == pytest.approx(0.2939, abs=5e-4)
    assert env.earth_view_factor(FACES[ZENITH], H) == 0.0


def test_view_factor_tilted_plates() -> None:
    """Tilted-plate view factors match the scoping and review numeric integrations."""
    ref_400 = {0.0: 0.8939, 45.0: 0.6693, 60.0: 0.5460, 100.0: 0.2216, 110.0: 0.1552}
    for gamma, f in ref_400.items():
        assert env.earth_view_factor(_tilted(gamma), 400.0e3) == pytest.approx(f, abs=2e-4)
    ref_410 = {110.0: 0.153, 120.0: 0.098, 135.0: 0.036, 150.0: 0.005, 162.0: 0.0}
    for gamma, f in ref_410.items():
        assert env.earth_view_factor(_tilted(gamma), H) == pytest.approx(f, abs=1e-3)


def test_view_factor_continuous_at_disk_edges() -> None:
    """The closed form is continuous where the plate horizon starts and stops cutting."""
    rho = math.degrees(math.asin(env.R_SOURCE_M / (env.R_EARTH_M + H)))
    for edge in (90.0 - rho, 90.0 + rho):
        lo = env.earth_view_factor(_tilted(edge - 1e-6), H)
        hi = env.earth_view_factor(_tilted(edge + 1e-6), H)
        assert lo == pytest.approx(hi, abs=1e-6)


def test_eclipse_durations_410km() -> None:
    """Eclipse minutes at 410 km match the checked scripts."""
    period_min = env.orbit_period_s(H) / 60.0
    for beta, minutes in ((0.0, 36.07), (30.0, 34.39), (60.0, 24.12), (75.0, 0.0)):
        assert env.eclipse_fraction(beta, H) * period_min == pytest.approx(minutes, abs=0.01)
        assert env.eclipse_fraction(-beta, H) == env.eclipse_fraction(beta, H)


def test_no_eclipse_above_full_sun_threshold() -> None:
    """No eclipse above asin(R / (R + h)) in the closed form or the time series."""
    threshold = math.degrees(math.asin(env.R_EARTH_M / (env.R_EARTH_M + H)))
    assert threshold == pytest.approx(69.98, abs=0.01)
    for beta in (threshold + 0.01, 72.0, 75.0, 89.0):
        assert env.eclipse_fraction(beta, H) == 0.0
        fh = env.face_fluxes(FACES, OrbitCase(beta, H, UNIT), 360)
        assert bool(fh.sunlit.all())
    assert env.eclipse_fraction(threshold - 0.5, H) > 0.0


def test_sunlit_series_matches_eclipse_fraction() -> None:
    """The time-series sunlit flag reproduces the closed-form eclipse fraction."""
    for beta in (0.0, 30.0, 60.0):
        fh = env.face_fluxes(FACES, OrbitCase(beta, H, UNIT), 3600)
        frac = 1.0 - float(fh.sunlit.mean())
        assert frac == pytest.approx(env.eclipse_fraction(beta, H), abs=1e-3)


def test_time_grid() -> None:
    """Time starts at orbit noon, is uniform and excludes the endpoint."""
    fh = env.face_fluxes(FACES, OrbitCase(0.0, H, UNIT), 360)
    assert fh.t_s[0] == 0.0
    assert fh.t_s.shape == (360,)
    assert fh.t_s[-1] == pytest.approx(fh.period_s * 359 / 360)
    assert fh.solar_w_per_m2[0, ZENITH] == pytest.approx(1.0)
    assert fh.solar_w_per_m2.shape == (360, 6)


def test_direct_solar_high_beta() -> None:
    """At beta +75 the -y face gets 0.966 S and +y none; mirrored at beta -75."""
    s = 1367.0
    e = EnvParams("S", s, 0.3, 240.0)
    plus = env.face_fluxes(FACES, OrbitCase(75.0, H, e), 360).solar_w_per_m2.mean(axis=0)
    minus = env.face_fluxes(FACES, OrbitCase(-75.0, H, e), 360).solar_w_per_m2.mean(axis=0)
    assert plus[MINUS_Y] / s == pytest.approx(0.966, abs=5e-4)
    assert plus[PLUS_Y] == 0.0
    assert minus[PLUS_Y] / s == pytest.approx(0.966, abs=5e-4)
    assert minus[MINUS_Y] == 0.0


def test_direct_solar_orbit_average() -> None:
    """Orbit-average direct solar matches the review table and closed forms."""
    port_60 = math.sin(math.radians(60.0)) * (1.0 - env.eclipse_fraction(60.0, H))
    ref = {
        0.0: {RAM: 0.2136, WAKE: 0.2136, NADIR: 0.0192, ZENITH: 0.3183, MINUS_Y: 0.0},
        60.0: {RAM: 0.1341, NADIR: 0.0432, ZENITH: 0.1592, MINUS_Y: port_60, PLUS_Y: 0.0},
    }
    for beta, row in ref.items():
        avg = env.face_fluxes(FACES, OrbitCase(beta, H, UNIT), 7200).solar_w_per_m2.mean(0)
        for face, value in row.items():
            assert avg[face] == pytest.approx(value, abs=3e-4)


def test_beta_sign_symmetry() -> None:
    """Fluxes at -beta equal fluxes at +beta with the +y and -y faces swapped."""
    swap = [NADIR, RAM, WAKE, PLUS_Y, MINUS_Y, ZENITH]
    for beta in (30.0, 60.0, 75.0):
        p = env.face_fluxes(FACES, OrbitCase(beta, H, HOT), 360)
        m = env.face_fluxes(FACES, OrbitCase(-beta, H, HOT), 360)
        np.testing.assert_allclose(m.solar_w_per_m2, p.solar_w_per_m2[:, swap], atol=1e-9)
        np.testing.assert_allclose(m.albedo_w_per_m2, p.albedo_w_per_m2[:, swap], atol=1e-9)
        np.testing.assert_allclose(m.earth_ir_w_per_m2, p.earth_ir_w_per_m2[:, swap], atol=1e-9)
        np.testing.assert_array_equal(m.sunlit, p.sunlit)


def test_albedo_unit_matches_scoping() -> None:
    """Unit albedo orbit averages (no SZA correction) match the scoping tables."""
    ref = {
        0.0: {NADIR: 0.2832, RAM: 0.0933, WAKE: 0.0933, MINUS_Y: 0.0931, PLUS_Y: 0.0931},
        60.0: {NADIR: 0.1424, RAM: 0.0470, WAKE: 0.0470, MINUS_Y: 0.0572, PLUS_Y: 0.0372},
    }
    for beta, row in ref.items():
        fh = env.face_fluxes(FACES, OrbitCase(beta, H, UNIT), 360, sza_correction=False)
        avg = fh.albedo_w_per_m2.mean(axis=0)
        for face, value in row.items():
            assert avg[face] == pytest.approx(value, abs=3e-4)
        assert float(np.abs(fh.albedo_w_per_m2[:, ZENITH]).max()) == 0.0


def test_albedo_hot_envelope_matches_scoping() -> None:
    """HOT envelope albedo with the SZA correction matches the scoping table (W/m^2)."""
    ref = {
        0.0: {NADIR: 141.0, RAM: 47.0, MINUS_Y: 46.0, PLUS_Y: 46.0},
        60.0: {NADIR: 86.0, RAM: 28.0, MINUS_Y: 35.0, PLUS_Y: 22.0},
    }
    for beta, row in ref.items():
        avg = env.face_fluxes(FACES, OrbitCase(beta, H, HOT), 360).albedo_w_per_m2
        for face, value in row.items():
            assert float(avg[:, face].mean()) == pytest.approx(value, abs=0.6)


def test_earth_ir_is_view_factor_times_olr() -> None:
    """Earth IR on each face equals the view factor times OLR at every time."""
    rots = env.random_rotations(3, 7)
    normals = np.vstack([FACES, (rots @ FACES[NADIR]), _tilted(130.0)[None, :]])
    fh = env.face_fluxes(normals, OrbitCase(20.0, H, COLD), 90)
    for j, n in enumerate(normals):
        expected = env.earth_view_factor(n, H) * COLD.olr_w_per_m2
        np.testing.assert_allclose(fh.earth_ir_w_per_m2[:, j], expected, rtol=1e-12)


def test_face_fluxes_speed() -> None:
    """Ten faces and 360 steps take well under one second."""
    normals = env.random_rotations(10, 3)[:, :, 0]
    start = time.perf_counter()
    env.face_fluxes(normals, OrbitCase(45.0, H, HOT), 360)
    assert time.perf_counter() - start < 0.5


def _assert_proper(mats: FloatArray) -> None:
    """Assert each matrix is orthonormal with determinant +1."""
    eye = np.broadcast_to(np.eye(3), mats.shape)
    np.testing.assert_allclose(mats @ np.swapaxes(mats, 1, 2), eye, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(mats), 1.0, atol=1e-12)


def test_attitude_matrices() -> None:
    """Attitude matrices are proper rotations with the documented face mapping."""
    mats = np.stack([env.attitude_matrix(a) for a in Attitude])
    _assert_proper(mats)
    np.testing.assert_array_equal(env.attitude_matrix(Attitude.XVV_POS), np.eye(3))
    ex, ey, ez = np.eye(3)
    r = env.attitude_matrix(Attitude.XVV_NEG)
    np.testing.assert_allclose(r @ -ex, ex, atol=1e-12)
    np.testing.assert_allclose(r @ ey, -ey, atol=1e-12)
    r = env.attitude_matrix(Attitude.YVV_POS)
    np.testing.assert_allclose(r @ ey, ex, atol=1e-12)
    np.testing.assert_allclose(r @ ex, -ey, atol=1e-12)
    r = env.attitude_matrix(Attitude.YVV_NEG)
    np.testing.assert_allclose(r @ -ey, ex, atol=1e-12)
    for a in Attitude:
        np.testing.assert_allclose(env.attitude_matrix(a) @ ez, ez, atol=1e-12)


def test_axis_aligned_rotations() -> None:
    """The 24 axis-aligned rotations are proper and distinct."""
    mats = env.axis_aligned_rotations()
    assert mats.shape == (24, 3, 3)
    _assert_proper(mats)
    assert len({m.round().astype(int).tobytes() for m in mats}) == 24


def test_random_rotations() -> None:
    """Random rotations are proper, seeded and roughly uniform."""
    mats = env.random_rotations(2000, 11)
    assert mats.shape == (2000, 3, 3)
    _assert_proper(mats)
    np.testing.assert_array_equal(mats, env.random_rotations(2000, 11))
    assert not np.array_equal(mats, env.random_rotations(2000, 12))
    np.testing.assert_allclose(mats.mean(axis=0), np.zeros((3, 3)), atol=0.05)


def test_face_fluxes_weights_of_one_change_nothing() -> None:
    """Sun and Earth weights of exactly 1 give the unweighted result bit for bit."""
    orbit = OrbitCase(40.0, H, HOT)
    ref = env.face_fluxes(FACES, orbit, 90)
    n_cap = env.earth_cap(H)[0].shape[0]
    got = env.face_fluxes(
        FACES, orbit, 90, True, np.ones((90, FACES.shape[0])), np.ones((n_cap, FACES.shape[0]))
    )
    assert np.array_equal(got.solar_w_per_m2, ref.solar_w_per_m2)
    assert np.array_equal(got.albedo_w_per_m2, ref.albedo_w_per_m2)
    assert np.array_equal(got.earth_ir_w_per_m2, ref.earth_ir_w_per_m2)


def test_face_fluxes_zero_and_half_weights() -> None:
    """Zero weights remove the band; a uniform Earth weight of 0.5 halves IR and albedo."""
    orbit = OrbitCase(20.0, H, HOT)
    ref = env.face_fluxes(FACES, orbit, 60)
    n_cap = env.earth_cap(H)[0].shape[0]
    f = FACES.shape[0]
    none = env.face_fluxes(FACES, orbit, 60, True, np.zeros((60, f)), np.zeros((n_cap, f)))
    assert float(np.max(none.solar_w_per_m2)) == 0.0
    assert float(np.max(none.albedo_w_per_m2)) == 0.0
    assert float(np.max(none.earth_ir_w_per_m2)) == 0.0
    half = env.face_fluxes(FACES, orbit, 60, True, None, np.full((n_cap, f), 0.5))
    np.testing.assert_allclose(half.earth_ir_w_per_m2, 0.5 * ref.earth_ir_w_per_m2, rtol=1e-12)
    np.testing.assert_allclose(half.albedo_w_per_m2, 0.5 * ref.albedo_w_per_m2, rtol=1e-12)
    assert np.array_equal(half.solar_w_per_m2, ref.solar_w_per_m2)


def test_sun_directions_match_face_fluxes() -> None:
    """The exposed Sun grid is the one face_fluxes uses."""
    t_s, period, sun, sunlit = env.sun_directions(30.0, H, 72)
    ref = env.face_fluxes(FACES, OrbitCase(30.0, H, UNIT), 72)
    assert np.array_equal(t_s, ref.t_s) and period == ref.period_s
    assert np.array_equal(sunlit, ref.sunlit)
    np.testing.assert_allclose(np.linalg.norm(sun, axis=1), 1.0, rtol=1e-14)
    lit = env.sunlit_fraction(30.0, H, 72)
    direct = np.clip(sun @ FACES.T, 0.0, None) * lit[:, None]
    np.testing.assert_allclose(direct, ref.solar_w_per_m2, rtol=1e-14, atol=0.0)


def test_earth_cap_samples() -> None:
    """Sub-sample weights sum to 1 per element and the sub-points surround the element."""
    _, dhat, _ = env.earth_cap(H)
    dirs, weights = env.earth_cap_samples(H, 4)
    assert dirs.shape == (dhat.shape[0], 16, 3) and weights.shape == (dhat.shape[0], 16)
    np.testing.assert_allclose(np.sum(weights, axis=1), 1.0, rtol=1e-12)
    mean = np.einsum("nk,nkd->nd", weights, dirs)
    mean = mean / np.linalg.norm(mean, axis=1, keepdims=True)
    assert float(np.min(np.einsum("nd,nd->n", mean, dhat))) > math.cos(math.radians(2.0))
    with pytest.raises(ValueError):
        env.earth_cap_samples(H, 0)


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


def _tilted_az(gamma_deg: float, azimuth_rad: float) -> FloatArray:
    """Return a unit normal at angle gamma from nadir with a given azimuth about nadir."""
    g = math.radians(gamma_deg)
    return _vec(
        math.sin(g) * math.cos(azimuth_rad), math.sin(g) * math.sin(azimuth_rad), math.cos(g)
    )


def test_sun_vector_and_eclipse_from_inertial_orbit() -> None:
    """Direct solar and the sunlit flag follow an inertial-frame orbit built here."""
    n_steps = 48
    for beta_deg in (60.0, 20.0, -35.0):
        fh = env.face_fluxes(FACES, OrbitCase(beta_deg, H, UNIT), n_steps)
        part = env.sunlit_fraction(beta_deg, H, n_steps)
        for k in range(n_steps):
            sun, lit = _sun_lvlh_inertial(2.0 * math.pi * k / n_steps, math.radians(beta_deg))
            assert bool(fh.sunlit[k]) == lit
            if part[k] in (0.0, 1.0):
                assert part[k] == float(lit)
            expected = np.clip(FACES @ sun, 0.0, None) * float(part[k])
            np.testing.assert_allclose(fh.solar_w_per_m2[k], expected, atol=1e-12)


def test_positive_beta_lights_minus_y_and_time_zero_is_noon() -> None:
    """At positive beta the -y face is lit, +y is dark, and t = 0 has the Sun at zenith side."""
    fh = env.face_fluxes(FACES, OrbitCase(50.0, H, UNIT), 4)
    assert fh.t_s[0] == 0.0
    assert fh.solar_w_per_m2[0, ZENITH] == pytest.approx(math.cos(math.radians(50.0)))
    assert fh.solar_w_per_m2[0, MINUS_Y] == pytest.approx(math.sin(math.radians(50.0)))
    assert float(fh.solar_w_per_m2[:, PLUS_Y].max()) == 0.0
    part = float(env.sunlit_fraction(50.0, H, 4)[1])
    assert bool(fh.sunlit[1]) and 0.5 < part < 1.0
    assert fh.solar_w_per_m2[1, WAKE] == pytest.approx(math.cos(math.radians(50.0)) * part)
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
            n = _tilted_az(gamma, azimuth)
            mine = float((np.clip(dirs @ n, 0.0, None) * d_omega).sum() / math.pi)
            assert env.earth_view_factor(3.0 * n, H) == pytest.approx(mine, abs=2e-6)


def test_albedo_against_solid_angle_integral() -> None:
    """Albedo on side and partly-viewing tilted faces matches an independent integration."""
    dirs, d_omega, normals = _cone_grid(240, 480)
    faces = np.array(
        [FACES[MINUS_Y], FACES[PLUS_Y], FACES[RAM], _tilted_az(120.0, -0.5 * math.pi), FACES[NADIR]]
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
    orbit = OrbitCase(60.0, H, COLD)
    on = env.face_fluxes(FACES, orbit, n_steps).albedo_w_per_m2
    off = env.face_fluxes(FACES, orbit, n_steps, sza_correction=False).albedo_w_per_m2
    u = 2.0 * math.pi * np.arange(n_steps) / n_steps
    sza = np.degrees(np.arccos(np.clip(math.cos(math.radians(60.0)) * np.cos(u), -1.0, 1.0)))
    z = np.clip(sza, 0.0, 90.0)
    corr = coeff[0] * z + coeff[1] * z**2 + coeff[2] * z**3 + coeff[3] * z**4
    scale = (COLD.albedo + corr) / COLD.albedo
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


SUNLIT_BETAS: tuple[float, ...] = (0.0, 30.0, 45.0, 60.0, 69.0, 75.0, -45.0)


def test_sunlit_fraction_mean_range_and_edges() -> None:
    """The fraction averages to 1 - eclipse fraction and is 0 or 1 away from the edges."""
    for beta in SUNLIT_BETAS:
        for n in (7, 360, 361, 1000):
            lit = env.sunlit_fraction(beta, H, n)
            assert lit.shape == (n,)
            assert abs(float(lit.mean()) - (1.0 - env.eclipse_fraction(beta, H))) <= 1e-12
            assert float(lit.min()) >= 0.0 and float(lit.max()) <= 1.0
            assert int(np.count_nonzero((lit != 0.0) & (lit != 1.0))) <= 4


def test_sunlit_fraction_no_eclipse_is_all_ones() -> None:
    """Above the full-sun beta every sample is wholly sunlit."""
    assert np.array_equal(env.sunlit_fraction(75.0, H, 360), np.ones(360))


def test_sunlit_fraction_agrees_with_flag_away_from_edges() -> None:
    """Where the fraction is exactly 0 or 1 it equals the boolean sunlit flag."""
    for beta in SUNLIT_BETAS:
        for n in (7, 360, 361, 1000):
            lit = env.sunlit_fraction(beta, H, n)
            sunlit = env.sun_directions(beta, H, n)[3]
            whole = (lit == 0.0) | (lit == 1.0)
            assert np.array_equal(lit[whole] == 1.0, sunlit[whole])


def test_sunlit_fraction_against_fine_flag() -> None:
    """Each interval fraction matches the flag sampled finely inside that interval."""
    n, sub = 36, 2000
    lit = env.sunlit_fraction(30.0, H, n)
    fine = env.sun_directions(30.0, H, n * sub)[3].astype(np.float64)
    fine = np.roll(fine, sub // 2).reshape(n, sub).mean(axis=1)
    np.testing.assert_allclose(lit, fine, atol=1.0 / sub)


def _direct_mean(normals: FloatArray, beta_deg: float, n_steps: int) -> FloatArray:
    """Return the orbit-mean unit direct solar from the Sun grid and the sunlit fraction."""
    sun = env.sun_directions(beta_deg, H, n_steps)[2]
    lit = env.sunlit_fraction(beta_deg, H, n_steps)
    out: FloatArray = np.mean(np.clip(sun @ normals.T, 0.0, None) * lit[:, None], axis=0)
    return out


def test_direct_solar_mean_converges_with_edge_weighting() -> None:
    """Orbit-mean direct solar of face_fluxes at 360 steps is close to 23040 steps.

    The -y face has a constant cosine, so only the eclipse edge contributes and the
    match is exact to rounding. On faces whose Sun cosine crosses zero in sunlight the
    sampled kink of max(0, n . s) leaves a second-order residual of about (pi / n)^2 / 3
    (2.5e-5 relative at n = 360); the eclipse-edge sample adds a second-order term too.
    """
    s3 = 1.0 / math.sqrt(3.0)
    normals = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [-s3, s3, -s3]]
    )  # np.ndarray[float64, (5, 3)]
    for beta in (0.0, 30.0, 45.0):
        coarse = env.face_fluxes(normals, OrbitCase(beta, H, UNIT), 360, False)
        a = coarse.solar_w_per_m2.mean(axis=0)
        b = _direct_mean(normals, beta, 23040)
        assert a[0] == pytest.approx(b[0], rel=1e-12, abs=1e-15)
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=0.0)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-5)
