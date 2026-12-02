"""Tests of the unit and scale parts of the incident loads: one (cap x time) product per
view and beta serves every flux set, and the result is bit for bit that of the single
``face_fluxes`` call of before the split (kept here as the reference).
"""

import dataclasses
import math

import numpy as np
import pytest
from tcs import env
from tcs.cases import envload
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import (
    Frames,
    LoadView,
    SurfaceLoads,
    incident_loads,
    prepare_view,
    scale_loads,
    unit_loads,
)
from tcs.cases.point import Point
from tcs.geometry.shapes import Surface, make_rect
from tcs.geometry.sky import make_cap
from tcs.geometry.visibility import compute_visibility
from tcs.resolve.refloads import flux_params
from tcs.types import EnvParams, FloatArray, OrbitCase

H = 410.0e3
HOT = EnvParams("hot", 1414.0, 0.31, 274.0)
COLD = EnvParams("cold", 1322.0, 0.16, 200.0)
STEPS = 150
IDENT = Frames(np.eye(3), np.eye(3))


def _reference(
    view: LoadView, beta: float, params: EnvParams, n_steps: int, sza: bool, clear: bool
) -> SurfaceLoads:
    """incident_loads of before the split (copy of its body)."""
    _, _, sun, _ = env.sun_directions(beta, view.altitude_m, n_steps)
    sun_w = envload._weights(view, sun, None)
    normals = view.normals_lvlh
    earth_w = view.earth_weight
    n_f = normals.shape[0]
    if clear:
        normals = np.concatenate([normals, normals])
        sun_w = np.concatenate([sun_w, np.ones_like(sun_w)], axis=1)
        earth_w = np.concatenate([earth_w, np.ones_like(earth_w)], axis=1)
    orbit = OrbitCase(beta, view.altitude_m, params)
    h = env.face_fluxes(normals, orbit, n_steps, sza, sun_w, earth_w)
    incident = envload._history(view, h, slice(0, n_f))
    return SurfaceLoads(incident, envload._history(view, h, slice(n_f, 2 * n_f)) if clear else None)


def _view() -> LoadView:
    """Two facing plates and a sky region: every weight is non-trivial."""
    a = Surface(
        "a",
        make_rect(
            np.array([-0.1, -0.1, 0.0]), np.array([0.2, 0.0, 0.0]), np.array([0.0, 0.2, 0.0])
        ),
    )
    b = Surface(
        "b",
        make_rect(
            np.array([-0.1, 0.15, 0.0]), np.array([0.0, 0.0, 0.3]), np.array([0.2, 0.0, 0.0])
        ),
    )
    cap = make_cap(np.array([0.3, -1.0, 0.4]), math.radians(25.0))
    return prepare_view(compute_visibility((a, b), 800), IDENT, (cap,), H)  # fmt: skip


def _equal(a: SurfaceLoads, b: SurfaceLoads) -> None:
    """Incident and clear histories are bit-for-bit equal."""
    pairs = [(a.incident, b.incident)]
    assert (a.clear is None) == (b.clear is None)
    if a.clear is not None and b.clear is not None:
        pairs.append((a.clear, b.clear))
    for x, y in pairs:
        for name in ("t_s", "sunlit", "solar_w_per_m2", "albedo_w_per_m2", "earth_ir_w_per_m2"):
            assert np.array_equal(getattr(x, name), getattr(y, name)), name


def _count(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the (cap x time) products of tcs.env."""
    calls: list[int] = []
    product = env._cap_product

    def counted(n_pt: FloatArray, sun: FloatArray, w: FloatArray) -> FloatArray:
        """Count and compute."""
        calls.append(sun.shape[0])
        return product(n_pt, sun, w)

    monkeypatch.setattr(env, "_cap_product", counted)
    return calls


@pytest.mark.parametrize("clear", [False, True])
def test_two_flux_sets_one_product_same_bits(clear: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """One unit part per view and beta; each flux set equals the old incident_loads."""
    view = _view()
    refs = {p.name: _reference(view, 40.0, p, STEPS, True, clear) for p in (HOT, COLD)}
    calls = _count(monkeypatch)
    unit = unit_loads(view, 40.0, STEPS, clear)
    for params in (HOT, COLD):
        _equal(scale_loads(view, unit, params, True), refs[params.name])
    assert calls == [STEPS]
    _equal(incident_loads(view, 40.0, HOT, STEPS, True, clear), refs["hot"])


def test_assembler_one_product_per_beta(
    corner_setup: EnvSetup, corner_points: dict[str, Point], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three flux sets at two betas cost two products; the loads equal incident_loads."""
    asm = Assembler(corner_setup)
    base = corner_points["st_60"]
    calls = _count(monkeypatch)
    study = corner_setup.study
    steps = corner_setup.configs.loads.flux_steps_per_orbit
    for beta in (15.0, -45.0):
        for flux in ("high_albedo", "high_combined", "high_olr"):
            p = dataclasses.replace(base, flux=flux, beta_deg=beta)
            got = asm.incident(p)
            params = flux_params(study, flux)
            sza = study.orbit.albedo_sza_correction
            _equal(got, incident_loads(asm.view(p), beta, params, steps, sza, False))
    assert len(calls) == 2 + 6
