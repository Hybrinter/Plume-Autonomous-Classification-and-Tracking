"""Tests of tcs.cases.envload: loads without blockers equal the kept face_fluxes, shading by a
plate and by sky regions, the frame rule, cylinder facets and the view store.

Tolerances: solar and Earth infrared of a lone face are compared exactly or to 1e-12
relative; albedo to 1e-12 relative (the matrix product sums in another order when the
facet count differs).
"""

import math
import pickle

import numpy as np
import pytest
from tcs.cases import envload
from tcs.cases.envload import (
    Frames,
    ViewStore,
    earth_views,
    free_frames,
    incident_loads,
    orbit_mean,
    prepare_view,
    station_frames,
)
from tcs.env import earth_view_factor, face_fluxes
from tcs.geometry.shapes import (
    CylinderSide,
    Surface,
    make_axis_rect,
    make_cylinder,
    make_rect,
)
from tcs.geometry.sky import SkyRegion, make_cap
from tcs.geometry.transform import transform_surface
from tcs.geometry.visibility import compute_visibility
from tcs.types import Attitude, EnvParams, OrbitCase

H = 410.0e3
HOT = EnvParams("hot", 1414.0, 0.31, 274.0)
STEPS = 120
IDENT = Frames(np.eye(3), np.eye(3))


def _plate(normal: np.ndarray, sid: str = "a") -> Surface:
    """A 0.2 m square plate at the origin with a given unit normal."""
    n = normal / np.linalg.norm(normal)
    seed = np.array([0.0, 1.0, 0.0]) if abs(n[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    u = seed - np.dot(seed, n) * n
    u = 0.2 * u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = 0.2 * v / np.linalg.norm(v)
    return Surface(sid, make_rect(-0.5 * (u + v), u, v))


def _loads(
    surfaces: tuple[Surface, ...],
    beta: float,
    regions: tuple[SkyRegion, ...] = (),
    frames: Frames = IDENT,
    dirs: int = 2000,
) -> tuple[np.ndarray, ...]:
    """Incident and clear histories of every surface as arrays."""
    vmap = compute_visibility(surfaces, dirs)
    view = prepare_view(vmap, frames, regions, H)
    out = incident_loads(view, beta, HOT, STEPS, True, True)
    assert out.clear is not None
    i, c = out.incident, out.clear
    return (
        i.solar_w_per_m2, i.albedo_w_per_m2, i.earth_ir_w_per_m2,
        c.solar_w_per_m2, c.albedo_w_per_m2, c.earth_ir_w_per_m2,
    )  # fmt: skip


NORMALS = [
    np.array([0.0, 0.0, 1.0]),
    np.array([0.0, -1.0, 0.0]),
    np.array([1.0, 0.0, 0.0]),
    np.array([0.3, -0.5, 0.8]),
    np.array([0.2, 0.1, -0.97]),
]


@pytest.mark.parametrize("beta", [0.0, 45.0, 75.0])
@pytest.mark.parametrize("k", range(len(NORMALS)))
def test_lone_face_equals_face_fluxes(beta: float, k: int) -> None:
    """A face with nothing in the way gets exactly the kept face_fluxes."""
    plate = _plate(NORMALS[k])
    ref = face_fluxes(NORMALS[k] / np.linalg.norm(NORMALS[k]), OrbitCase(beta, H, HOT), STEPS)
    got = _loads((plate,), beta)
    for incident, expected in ((got[0], ref.solar_w_per_m2), (got[3], ref.solar_w_per_m2)):
        np.testing.assert_allclose(incident, expected, rtol=1e-12, atol=0.0)
    for incident, expected in ((got[1], ref.albedo_w_per_m2), (got[4], ref.albedo_w_per_m2)):
        np.testing.assert_allclose(incident, expected, rtol=1e-12, atol=1e-12)
    for incident, expected in ((got[2], ref.earth_ir_w_per_m2), (got[5], ref.earth_ir_w_per_m2)):
        np.testing.assert_allclose(incident, expected, rtol=1e-12, atol=0.0)


def test_earth_view_nadir_and_side() -> None:
    """Earth view 0.891 nadir and 0.294 side at 410 km, seen equal to clear."""
    faces = (_plate(np.array([0.0, 0.0, 1.0]), "n"),)
    seen, clear = earth_views(prepare_view(compute_visibility(faces, 500), IDENT, (), H))
    assert seen[0] == pytest.approx(0.8912, abs=5e-4) and seen[0] == clear[0]
    faces = (_plate(np.array([0.0, 1.0, 0.0]), "s"),)
    seen, clear = earth_views(prepare_view(compute_visibility(faces, 500), IDENT, (), H))
    assert seen[0] == pytest.approx(0.2939, abs=5e-4) and seen[0] == clear[0]


def test_behind_a_plate_no_direct_sun() -> None:
    """At beta 90 the Sun is on -y all orbit; a large plate on that side shades a -y face."""
    face = _plate(np.array([0.0, -1.0, 0.0]))
    blocker = Surface("b", make_axis_rect("+y", (-3.0, 3.0), -0.3, (-3.0, 3.0)), receive_only=True)
    got = _loads((face, blocker), 90.0)
    assert float(np.max(got[0][:, 0])) == 0.0
    np.testing.assert_allclose(got[3][:, 0], HOT.solar_w_per_m2, rtol=1e-12)
    assert float(np.mean(got[2][:, 0])) < float(np.mean(got[5][:, 0]))


def test_sun_inside_a_region() -> None:
    """The Sun inside a cap gives zero direct solar; incident_clear is unchanged."""
    face = _plate(np.array([0.0, -1.0, 0.0]))
    cap = make_cap(np.array([0.0, -1.0, 0.0]), math.radians(20.0))
    got = _loads((face,), 90.0, (cap,))
    assert float(np.max(got[0])) == 0.0
    np.testing.assert_allclose(got[3][:, 0], HOT.solar_w_per_m2, rtol=1e-12)


def test_nadir_cap_removes_its_part_of_the_earth_view() -> None:
    """A 30 deg cap on nadir removes sin^2(30 deg) of a nadir face's Earth view.

    The cap lies inside the Earth disc, so the view of it from a face looking at its
    centre is sin^2(30 deg) = 0.25 (closed form). Tolerance 2e-3: region membership is
    tested on 8 x 8 sub-points of each element of the kept 100-ring grid, which resolves
    the cap edge to about 0.4 deg of nadir angle (a view of about sin 60 deg x 0.007 rad /
    2 = 3e-3 at worst, mostly cancelling around the ring); the found error is 1.5e-3.
    """
    face = _plate(np.array([0.0, 0.0, 1.0]))
    cap = make_cap(np.array([0.0, 0.0, 1.0]), math.radians(30.0))
    got = _loads((face,), 0.0, (cap,))
    olr = HOT.olr_w_per_m2
    removed = (float(got[5][0, 0]) - float(got[2][0, 0])) / olr
    assert removed == pytest.approx(0.25, abs=2e-3)
    assert float(np.mean(got[1])) < float(np.mean(got[4]))


def test_cap_over_the_whole_earth_disc() -> None:
    """A 75 deg nadir cap covers the whole Earth disc: no Earth infrared and no albedo."""
    face = _plate(np.array([0.0, 0.3, 1.0]))
    cap = make_cap(np.array([0.0, 0.0, 1.0]), math.radians(75.0))
    got = _loads((face,), 30.0, (cap,))
    assert float(np.max(got[1])) == 0.0 and float(np.max(got[2])) == 0.0
    assert float(np.max(got[4])) > 0.0 and float(np.max(got[5])) > 0.0


def test_turning_placement_and_regions_together_changes_nothing() -> None:
    """Turn the face and the regions by Q in the site frame and the site-to-LVLH rotation by
    Q^T: the loads are the same (lone face, so the map is 1 above the horizon)."""
    q = free_frames(9).r_site_to_lvlh
    face = _plate(np.array([0.3, -0.5, 0.8]))
    regions = (
        make_cap(np.array([0.0, -1.0, 0.2]), 0.5),
        make_cap(np.array([0.4, 0.2, 1.0]), 0.3),
    )
    base = _loads((face,), 45.0, regions)
    turned_regions = tuple(make_cap(q @ r.toward, r.half_angle_rad) for r in regions)
    turned = transform_surface(face, q, np.zeros(3))
    got = _loads((turned,), 45.0, turned_regions, Frames(q.T, np.eye(3)))
    for a, b in zip(got, base, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    assert float(np.mean(base[2])) < float(np.mean(base[5]))


def test_station_and_free_frames() -> None:
    """Station frames keep the site as station axes; free frames turn both."""
    st = station_frames(Attitude.XVV_NEG)
    assert np.allclose(st.r_site_to_station, np.eye(3))
    assert np.allclose(st.r_site_to_lvlh @ [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
    fr = free_frames(5)
    assert np.array_equal(fr.r_site_to_lvlh, fr.r_site_to_station)
    with pytest.raises(ValueError):
        free_frames(24)


def _barrel(axis: np.ndarray) -> Surface:
    """An isolated barrel, r 0.05 m, length 0.2 m."""
    return Surface("c", make_cylinder(np.zeros(3), axis, 0.05, 0.2, CylinderSide.OUT))


def test_cylinder_axis_on_the_sun_line_gets_no_direct_sun() -> None:
    """At beta 90 the Sun is on -y; a barrel with its axis on y gets no direct Sun."""
    got = _loads((_barrel(np.array([0.0, 1.0, 0.0])),), 90.0)
    assert float(np.max(got[0])) < 1e-9


def test_cylinder_across_the_sun_gets_s_over_pi() -> None:
    """A barrel across the Sun gets S / pi per unit area within the 12-facet error.

    The 12 facets give ``S / 12 sum_k max(0, cos(phi_k - phi_s))``; that sum is exact to
    1e-12 here. Against the continuous ``S 2 r L / (2 pi r L) = S / pi`` it lies between
    (1 + 2 cos 30 + 2 cos 60) / 12 = 0.31100 (Sun on a facet centre) and
    (2 cos 15 + 2 cos 45 + 2 cos 75) / 12 = 0.32198 (Sun between two facets), that is
    -2.3 % to +1.2 % of 1 / pi = 0.31831.
    """
    barrel = _barrel(np.array([1.0, 0.0, 0.0]))
    got = _loads((barrel,), 90.0)
    per_area = float(got[0][0, 0])
    sun = np.array([0.0, -1.0, 0.0])
    phi = 2.0 * math.pi * (np.arange(12) + 0.5) / 12.0
    e1, e2 = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    normals = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    exact = HOT.solar_w_per_m2 * float(np.mean(np.maximum(normals @ sun, 0.0)))
    assert per_area == pytest.approx(exact, rel=1e-12)
    assert 0.31100 * HOT.solar_w_per_m2 <= per_area + 1e-9
    assert per_area <= 0.32198 * HOT.solar_w_per_m2 + 1e-9
    assert per_area == pytest.approx(HOT.solar_w_per_m2 / math.pi, rel=0.023)


def test_orbit_mean_and_closed_form_earth_view() -> None:
    """Orbit-mean Earth infrared of a lone face is OLR times the closed-form view factor."""
    n = np.array([0.0, -1.0, 0.0])
    got = _loads((_plate(n),), 0.0)
    vmap = compute_visibility((_plate(n),), 200)
    loads = incident_loads(prepare_view(vmap, IDENT, (), H), 0.0, HOT, STEPS, True, False)
    assert loads.clear is None
    mean = orbit_mean(loads.incident)
    assert mean[2][0] == pytest.approx(HOT.olr_w_per_m2 * earth_view_factor(n, H), rel=1e-12)
    assert float(got[2][0, 0]) == pytest.approx(float(mean[2][0]), rel=1e-12)


def test_view_store_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """One view per (geometry key, frame key, environment, altitude); a store does not
    pickle."""
    vmap = compute_visibility((_plate(np.array([0.0, 0.0, 1.0])),), 200)
    calls: list[int] = []
    real = envload.prepare_view

    def counted(*args: object) -> object:
        """Count and build."""
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(envload, "prepare_view", counted)
    store = ViewStore()
    frames = station_frames(Attitude.XVV_POS)
    first = store.view("g", ("A", "XVV_POS"), "e", vmap, frames, (), H)
    again = store.view("g", ("A", "XVV_POS"), "e", vmap, station_frames(Attitude.XVV_POS), (), H)
    assert again is first and len(calls) == 1
    others = [
        store.view("g", ("A", "XVV_POS"), "other", vmap, frames, (), H),
        store.view("g", ("O", 0), "e", vmap, IDENT, (), H),
        store.view("g", ("A", "YVV_POS"), "e", vmap, frames, (), H),
        store.view("h", ("A", "XVV_POS"), "e", vmap, frames, (), H),
        store.view("g", ("A", "XVV_POS"), "e", vmap, frames, (), H + 1.0),
    ]
    assert len({id(v) for v in [first, *others]}) == 6
    assert len(calls) == 6 and len(store) == 6
    with pytest.raises(TypeError):
        pickle.dumps(store)
