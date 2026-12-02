"""Tests for tcs.radiation: Gebhart factors, links and the closed-form view factors.

The unit-cube enclosure is built from the closed forms (rows normalised to 1), so these
tests do not depend on a ray tracer. The last two tests are independent review checks
against hand and radiosity solutions.
"""

import numpy as np
import pytest
from tcs.radiation import (
    gebhart,
    parallel_rect_view_factor,
    perpendicular_rect_view_factor,
    radiation_links,
)
from tcs.types import SIGMA_W_PER_M2_K4, FloatArray, RadLink, ViewFactors

CUBE_NAMES = ("w:-x", "w:+x", "w:-y", "w:+y", "w:-z", "w:+z")


def _net_flows(links: tuple[RadLink, ...], temps: dict[str, float]) -> dict[str, float]:
    """Return the net radiative heat leaving each node, W."""
    out = dict.fromkeys(temps, 0.0)
    for link in links:
        q = (
            SIGMA_W_PER_M2_K4
            * link.area_factor_m2
            * (temps[link.node_a] ** 4 - temps[link.node_b] ** 4)
        )
        out[link.node_a] += q
        out[link.node_b] -= q
    return out


@pytest.fixture(scope="module")
def cube() -> ViewFactors:
    """Closed unit cube, one surface per face, view factors from the closed forms."""
    par = parallel_rect_view_factor(1.0, 1.0, 1.0)
    perp = perpendicular_rect_view_factor(1.0, 1.0, 1.0)
    f = np.array(
        [
            [0.0 if a == b else (par if a[-1] == b[-1] else perp) for b in CUBE_NAMES]
            for a in CUBE_NAMES
        ]
    )  # np.ndarray[float64, (6, 6)]
    f = f / f.sum(axis=1, keepdims=True)
    return ViewFactors(names=CUBE_NAMES, areas_m2=np.ones(6), f=f, leak_fraction=0.0)


def test_closed_forms_unit_cube() -> None:
    """Closed forms reproduce the published unit-cube values."""
    assert parallel_rect_view_factor(1.0, 1.0, 1.0) == pytest.approx(0.19982, abs=1e-5)
    assert perpendicular_rect_view_factor(1.0, 1.0, 1.0) == pytest.approx(0.20004, abs=1e-5)


def test_gebhart_rows_and_black_limit(cube: ViewFactors) -> None:
    """Gebhart rows sum to 1 and equal F for a black enclosure."""
    eps = np.array([0.1, 0.9, 0.5, 0.3, 1.0, 0.05])
    b = gebhart(cube.f, eps)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(gebhart(cube.f, np.ones(6)), cube.f, atol=1e-14)


@pytest.mark.parametrize(("e1", "e2"), [(0.9, 0.9), (0.85, 0.05), (1.0, 0.3)])
def test_gebhart_parallel_plates(e1: float, e2: float) -> None:
    """Infinite parallel plates give the classical effective emittance."""
    vf = ViewFactors(
        names=("a", "b"),
        areas_m2=np.array([1.0, 1.0]),
        f=np.array([[0.0, 1.0], [1.0, 0.0]]),
        leak_fraction=0.0,
    )
    links = radiation_links(vf, np.array([e1, e2]), ["a", "b"])
    assert len(links) == 1
    assert links[0].name == "rad:a:b"
    expected = 1.0 / (1.0 / e1 + 1.0 / e2 - 1.0)
    assert links[0].area_factor_m2 == pytest.approx(expected, rel=1e-12)


def test_links_equal_temperature_and_conservation(cube: ViewFactors) -> None:
    """Links carry no heat at equal temperature and agree with direct Gebhart flows."""
    eps = np.array([0.9, 0.2, 0.5, 0.8, 0.05, 0.6])
    nodes = list(cube.names)
    links = radiation_links(cube, eps, nodes)
    assert len(links) == 15
    equal = _net_flows(links, dict.fromkeys(nodes, 250.0))
    assert max(abs(q) for q in equal.values()) == 0.0
    temps = np.array([250.0, 300.0, 200.0, 280.0, 310.0, 230.0])
    net = _net_flows(links, dict(zip(nodes, temps.tolist(), strict=True)))
    b = gebhart(cube.f, eps)
    emit = eps * cube.areas_m2 * SIGMA_W_PER_M2_K4 * temps**4
    direct = emit - b.T @ emit
    got = np.array([net[n] for n in nodes])
    np.testing.assert_allclose(got, direct, atol=1e-6 * float(np.abs(emit).max()))
    assert abs(float(got.sum())) < 1e-9 * float(np.abs(emit).max())


def test_three_surface_conservation() -> None:
    """A three-surface enclosure conserves energy over its links."""
    a = np.array([1.0, 2.0, 1.5])
    f12, f13 = 0.4, 0.6
    f21 = a[0] * f12 / a[1]
    f31 = a[0] * f13 / a[2]
    f23 = 1.0 - f21
    f32 = a[1] * f23 / a[2]
    f = np.array([[0.0, f12, f13], [f21, 0.0, f23], [f31, f32, 1.0 - f31 - f32]])
    vf = ViewFactors(names=("s1", "s2", "s3"), areas_m2=a, f=f, leak_fraction=0.0)
    links = radiation_links(vf, np.array([0.8, 0.3, 0.6]), ["n1", "n2", "n3"])
    assert [link.name for link in links] == ["rad:n1:n2", "rad:n1:n3", "rad:n2:n3"]
    net = _net_flows(links, {"n1": 320.0, "n2": 260.0, "n3": 200.0})
    assert abs(sum(net.values())) < 1e-12
    assert net["n1"] > 0.0
    assert net["n3"] < 0.0


def test_links_merge_shared_node(cube: ViewFactors) -> None:
    """Surfaces on one node merge into one link and drop their mutual exchange."""
    eps = np.full(6, 0.7)
    nodes = ["plate", "plate", "y", "y", "z", "z"]
    merged = radiation_links(cube, eps, nodes)
    full = radiation_links(cube, eps, list(cube.names))
    assert [link.name for link in merged] == ["rad:plate:y", "rad:plate:z", "rad:y:z"]
    by_name = {link.name: link.area_factor_m2 for link in full}
    expected = sum(
        by_name[f"rad:{min(p, q)}:{max(p, q)}"] for p in ("w:-x", "w:+x") for q in ("w:-y", "w:+y")
    )
    assert merged[0].area_factor_m2 == pytest.approx(expected, rel=1e-12)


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
    got = _net_flows(radiation_links(vf, eps, ["a", "b", "c"]), dict(zip("abc", temps)))
    np.testing.assert_allclose([got[k] for k in "abc"], radiosity_flows(temps), rtol=1e-12)
    assert sum(got.values()) == pytest.approx(0.0, abs=1e-9)
    merged = radiation_links(vf, eps, ["a", "m", "m"])
    assert [link.name for link in merged] == ["rad:a:m"]
    temps_m = np.array([350.0, 280.0, 280.0])
    q_a = _net_flows(merged, {"a": 350.0, "m": 280.0})["a"]
    assert q_a == pytest.approx(radiosity_flows(temps_m)[0], rel=1e-12)
