"""Tests of the parts of tcs.env.face_fluxes: face_view, face_units and scale_fluxes give,
bit for bit, the single-call form of before the split (kept here as the reference), and
the Earth cap is computed once per altitude.
"""

import math

import numpy as np
import pytest
from tcs import env
from tcs.types import EnvParams, FloatArray, FluxHistory, OrbitCase

H = env.DEFAULT_ALTITUDE_M
HOT = EnvParams("HOT", 1414.0, 0.31, 274.0)
COLD = EnvParams("COLD", 1322.0, 0.16, 200.0)


def _reference(
    normals_lvlh: FloatArray,
    orbit: OrbitCase,
    n_steps: int,
    sza_correction: bool,
    sun_weight: FloatArray | None,
    earth_weight: FloatArray | None,
) -> FluxHistory:
    """The single-call face_fluxes of before the split (copy of its body)."""
    normals = np.atleast_2d(np.asarray(normals_lvlh, dtype=np.float64))
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    unit_n = normals / lengths
    e = orbit.env
    altitude = orbit.altitude_m
    beta = math.radians(orbit.beta_deg)
    t_s, period, sun, sunlit = env.sun_directions(orbit.beta_deg, altitude, n_steps)
    lit = env.sunlit_fraction(orbit.beta_deg, altitude, n_steps)
    u = 2.0 * math.pi * t_s / period
    cos_sub = math.cos(beta) * np.cos(u)
    solar = e.solar_w_per_m2 * np.clip(sun @ unit_n.T, 0.0, None) * lit[:, None]
    if sun_weight is not None:
        solar = solar * np.asarray(sun_weight, dtype=np.float64).reshape(solar.shape)
    vf = np.array([env.earth_view_factor(n, altitude) for n in unit_n], dtype=np.float64)
    n_pt, dhat, base_w = env._earth_cap_grid(altitude)
    w = base_w[:, None] * np.clip(dhat @ unit_n.T, 0.0, None)
    w_sum = w.sum(axis=0)
    scale = np.where(w_sum > 0.0, vf / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    w = w * scale[None, :]
    seen = vf
    if earth_weight is not None:
        full = w.sum(axis=0)
        w = w * np.asarray(earth_weight, dtype=np.float64).reshape(w.shape)
        part = w.sum(axis=0)
        seen = vf * np.where(full > 0.0, part / np.where(full > 0.0, full, 1.0), 0.0)
    earth_ir = np.tile(e.olr_w_per_m2 * seen, (n_steps, 1))
    unit_alb = np.empty((n_steps, unit_n.shape[0]), dtype=np.float64)
    for start in range(0, n_steps, 120):
        stop = min(n_steps, start + 120)
        lam = np.clip(n_pt @ sun[start:stop].T, 0.0, None)
        unit_alb[start:stop] = lam.T @ w
    albedo_u = np.full(n_steps, e.albedo, dtype=np.float64)
    if sza_correction:
        sza_deg = np.degrees(np.arccos(np.clip(cos_sub, -1.0, 1.0)))
        albedo_u = albedo_u + env._sza_correction(sza_deg)
    albedo = e.solar_w_per_m2 * albedo_u[:, None] * unit_alb
    return FluxHistory(t_s, period, sunlit, solar, albedo, earth_ir)


def _equal(a: FluxHistory, b: FluxHistory) -> None:
    """Every array of two histories is bit-for-bit equal."""
    assert a.period_s == b.period_s
    for name in ("t_s", "sunlit", "solar_w_per_m2", "albedo_w_per_m2", "earth_ir_w_per_m2"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


@pytest.mark.parametrize(("beta", "steps", "sza"), [(0.0, 150, True), (60.0, 241, False)])
def test_face_fluxes_equals_the_single_call_form(beta: float, steps: int, sza: bool) -> None:
    """face_fluxes with and without weights equals the reference bit for bit."""
    rng = np.random.default_rng(7)
    normals = rng.normal(size=(9, 3)) * rng.uniform(0.5, 2.0, size=(9, 1))
    n_cap = env.earth_cap(H)[0].shape[0]
    sun_w = rng.uniform(0.0, 1.0, size=(steps, 9))
    earth_w = rng.uniform(0.0, 1.0, size=(n_cap, 9))
    for sw, ew in ((None, None), (sun_w, earth_w)):
        orbit = OrbitCase(beta, H, HOT)
        got = env.face_fluxes(normals, orbit, steps, sza, sw, ew)
        _equal(got, _reference(normals, orbit, steps, sza, sw, ew))


def test_one_unit_part_serves_every_flux_set() -> None:
    """scale_fluxes of one face_units gives each flux set's face_fluxes bit for bit."""
    rng = np.random.default_rng(3)
    normals = rng.normal(size=(5, 3))
    units = env.face_units(env.face_view(normals, H, None), 35.0, 130, None)
    for params in (HOT, COLD):
        for sza in (True, False):
            ref = _reference(normals, OrbitCase(35.0, H, params), 130, sza, None, None)
            _equal(env.scale_fluxes(units, params, sza), ref)


def test_earth_cap_is_computed_once_per_altitude(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cap grid and its sub-points are built once per altitude; the arrays are read-only."""
    calls: list[float] = []
    grid = env._earth_cap_grid
    samples = env._cap_samples_grid

    def counted(altitude_m: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Count and compute."""
        calls.append(altitude_m)
        return grid(altitude_m)

    def counted_samples(altitude_m: float, n_sub: int) -> tuple[FloatArray, FloatArray]:
        """Count and compute."""
        calls.append(-altitude_m)
        return samples(altitude_m, n_sub)

    monkeypatch.setattr(env, "_earth_cap_grid", counted)
    monkeypatch.setattr(env, "_cap_samples_grid", counted_samples)
    env._earth_cap.cache_clear()
    env._cap_samples.cache_clear()
    try:
        for _ in range(3):
            env.earth_cap(H)
            env.face_fluxes(np.array([0.0, 0.0, 1.0]), OrbitCase(10.0, H, HOT), 12)
            env.earth_cap_samples(H, 2)
        env.earth_cap(H + 1.0e3)
        assert calls == [H, -H, H + 1.0e3]
        n_pt, _, _ = env.earth_cap(H)
        assert not n_pt.flags.writeable
        assert not env.earth_cap_samples(H, 2)[0].flags.writeable
    finally:
        env._earth_cap.cache_clear()
        env._cap_samples.cache_clear()


@pytest.mark.parametrize("beta", [0.0, 40.0, 75.0])
def test_live_steps_keep_every_lit_step(beta: float) -> None:
    """A step outside _live_steps has every cap cosine <= 0."""
    n_pt, _, _ = env.earth_cap(H)
    _, _, sun, _ = env.sun_directions(beta, H, 1440)
    live = env._live_steps(sun, H)
    lit = np.flatnonzero((n_pt @ sun.T > 0.0).any(axis=0))
    assert set(lit.tolist()) <= set(live.tolist())
    assert live.size < 1440 or beta > 60.0


@pytest.mark.parametrize(
    ("beta", "steps"), [(10.0, 1440), (70.0, 97), (70.0, 98), (-35.0, 360), (0.0, 241)]
)
def test_compact_product_equals_the_full_product(beta: float, steps: int) -> None:
    """Dropping empty columns and dark steps gives the full product bit for bit."""
    rng = np.random.default_rng(11)
    normals = np.vstack([rng.normal(size=(6, 3)), [[0.0, 0.0, -1.0]]])
    n_pt, _, _ = env.earth_cap(H)
    earth_w = rng.uniform(0.0, 1.0, size=(n_pt.shape[0], 7))
    earth_w[rng.uniform(size=n_pt.shape[0]) < 0.5] = 0.0
    view = env.face_view(normals, H, earth_w)
    assert view.cols.size < 7
    _, _, sun, _ = env.sun_directions(beta, H, steps)
    full = np.empty((steps, 7))
    for start in range(0, steps, 120):
        lam = np.clip(n_pt @ sun[start : start + 120].T, 0.0, None)
        full[start : start + 120] = lam.T @ view.w
    got = env._cap_product(view, sun)
    assert np.array_equal(got.view(np.int64), full.view(np.int64))
