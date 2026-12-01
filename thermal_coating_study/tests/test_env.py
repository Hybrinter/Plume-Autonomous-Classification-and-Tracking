"""Tests for tcs.env: view factors, eclipse, attitudes and per-face flux."""

import math
import time

import numpy as np
import pytest
from tcs import env
from tcs.types import Attitude, EnvParams, FloatArray, OrbitCase

H = env.DEFAULT_ALTITUDE_M
UNIT = EnvParams("UNIT", 1.0, 1.0, 1.0)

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
        p = env.face_fluxes(FACES, OrbitCase(beta, H, env.ENV_HOT), 360)
        m = env.face_fluxes(FACES, OrbitCase(-beta, H, env.ENV_HOT), 360)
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
        avg = env.face_fluxes(FACES, OrbitCase(beta, H, env.ENV_HOT), 360).albedo_w_per_m2
        for face, value in row.items():
            assert float(avg[:, face].mean()) == pytest.approx(value, abs=0.6)


def test_earth_ir_is_view_factor_times_olr() -> None:
    """Earth IR on each face equals the view factor times OLR at every time."""
    rots = env.random_rotations(3, 7)
    normals = np.vstack([FACES, (rots @ FACES[NADIR]), _tilted(130.0)[None, :]])
    fh = env.face_fluxes(normals, OrbitCase(20.0, H, env.ENV_COLD), 90)
    for j, n in enumerate(normals):
        expected = env.earth_view_factor(n, H) * env.ENV_COLD.olr_w_per_m2
        np.testing.assert_allclose(fh.earth_ir_w_per_m2[:, j], expected, rtol=1e-12)


def test_face_fluxes_speed() -> None:
    """Ten faces and 360 steps take well under one second."""
    normals = env.random_rotations(10, 3)[:, :, 0]
    start = time.perf_counter()
    env.face_fluxes(normals, OrbitCase(45.0, H, env.ENV_HOT), 360)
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


def test_env_sets() -> None:
    """ENV_SETS holds the three main sets and the TM paired sets."""
    assert env.ENV_SETS["HOT"] is env.ENV_HOT
    assert env.ENV_SETS["NOMINAL"] is env.ENV_NOMINAL
    assert env.ENV_SETS["COLD"] is env.ENV_COLD
    assert env.ENV_HOT.solar_w_per_m2 == 1414.0
    assert env.ENV_NOMINAL.solar_w_per_m2 == 1367.0
    assert env.ENV_COLD.solar_w_per_m2 == 1322.0
    cold = env.ENV_SETS["COLD_90min_minOLR"]
    assert (cold.solar_w_per_m2, cold.albedo, cold.olr_w_per_m2) == (1322.0, 0.30, 200.0)
    hot = env.ENV_SETS["HOT_90min_maxAlb"]
    assert (hot.solar_w_per_m2, hot.albedo, hot.olr_w_per_m2) == (1414.0, 0.31, 204.0)
    assert len([k for k in env.ENV_SETS if k.count("_") == 2]) == 42
    for key, e in env.ENV_SETS.items():
        assert e.name == key


def test_face_fluxes_weights_of_one_change_nothing() -> None:
    """Sun and Earth weights of exactly 1 give the unweighted result bit for bit."""
    orbit = OrbitCase(40.0, H, env.ENV_HOT)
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
    orbit = OrbitCase(20.0, H, env.ENV_HOT)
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
    direct = np.clip(sun @ FACES.T, 0.0, None) * sunlit[:, None]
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
