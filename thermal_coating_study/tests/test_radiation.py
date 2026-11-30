"""Tests for tcs.radiation: patches, Monte Carlo view factors, Gebhart factors, links."""

import numpy as np
import pytest
from tcs.radiation import (
    absorbed_fractions,
    box_patches,
    box_patches_split,
    gebhart,
    parallel_rect_view_factor,
    perpendicular_rect_view_factor,
    radiation_links,
    rect_patch,
    view_factors,
)
from tcs.types import SIGMA_W_PER_M2_K4, FloatArray, Patch, RadLink, ViewFactors

SEED = 20261125


def _vec(x: float, y: float, z: float) -> FloatArray:
    """Return a float64 3-vector."""
    return np.array([x, y, z], dtype=np.float64)


def _inward_box(size: FloatArray, skip: str | None = None) -> list[Patch]:
    """Return the six inward faces of a box at the origin, one surface per face."""
    out: list[Patch] = []
    for p in box_patches("w", _vec(0.0, 0.0, 0.0), size):
        if p.name == skip:
            continue
        out.append(rect_patch(p.name, p.name, p.origin, p.edge_v, p.edge_u))
    return out


def _idx(vf: ViewFactors, name: str) -> int:
    """Return the matrix index of a surface name."""
    return int(vf.names.index(name))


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


def _check_vf(vf: ViewFactors) -> None:
    """Assert unit row sums and reciprocity."""
    np.testing.assert_allclose(vf.f.sum(axis=1), 1.0, atol=1e-9)
    g = vf.areas_m2[:, None] * vf.f
    np.testing.assert_allclose(g, g.T, atol=1e-9 * float(vf.areas_m2.max()))


@pytest.fixture(scope="module")
def box_a() -> ViewFactors:
    """Closed 1 x 2 x 1 m box, one surface per face."""
    return view_factors(_inward_box(_vec(1.0, 2.0, 1.0)), 600_000, SEED)


@pytest.fixture(scope="module")
def box_b() -> ViewFactors:
    """Closed 0.5 x 1 x 2 m box, one surface per face."""
    return view_factors(_inward_box(_vec(0.5, 1.0, 2.0)), 600_000, SEED + 1)


@pytest.fixture(scope="module")
def cube() -> ViewFactors:
    """Closed unit cube, one surface per face."""
    return view_factors(_inward_box(_vec(1.0, 1.0, 1.0)), 400_000, SEED + 2)


def test_closed_forms_unit_cube() -> None:
    """Closed forms reproduce the published unit-cube values."""
    assert parallel_rect_view_factor(1.0, 1.0, 1.0) == pytest.approx(0.19982, abs=1e-5)
    assert perpendicular_rect_view_factor(1.0, 1.0, 1.0) == pytest.approx(0.20004, abs=1e-5)


def test_rect_patch_rejects_bad_edges() -> None:
    """Zero or oblique edges are rejected."""
    with pytest.raises(ValueError):
        rect_patch("p", "s", _vec(0, 0, 0), _vec(0, 0, 0), _vec(0, 1, 0))
    with pytest.raises(ValueError):
        rect_patch("p", "s", _vec(0, 0, 0), _vec(1, 0, 0), _vec(1, 1, 0))


def test_box_patches_face_outward() -> None:
    """Every box face normal points away from the box center."""
    center = _vec(0.1, -0.2, 0.3)
    patches = box_patches("b", center, _vec(0.2, 0.3, 0.4))
    assert len(patches) == 6
    for p in patches:
        mid = p.origin + 0.5 * (p.edge_u + p.edge_v)
        assert float(np.dot(np.cross(p.edge_u, p.edge_v), mid - center)) > 0.0


def test_box_patches_split_renames_one_face() -> None:
    """Only the selected face gets the other surface name."""
    patches = box_patches_split("ia", "lens", 0, 1, _vec(0, 0, 0), _vec(1, 1, 1))
    lens = [p for p in patches if p.surface == "lens"]
    assert len(lens) == 1
    assert lens[0].name == "lens:+x"
    assert float(np.cross(lens[0].edge_u, lens[0].edge_v)[0]) > 0.0


def test_parallel_rectangles_match_closed_form(box_a: ViewFactors, box_b: ViewFactors) -> None:
    """Opposed faces match the parallel-rectangle formula within 1 percent."""
    exact_a = parallel_rect_view_factor(2.0, 1.0, 1.0)
    exact_b = parallel_rect_view_factor(1.0, 2.0, 0.5)
    got_a = box_a.f[_idx(box_a, "w:-x"), _idx(box_a, "w:+x")]
    got_b = box_b.f[_idx(box_b, "w:-x"), _idx(box_b, "w:+x")]
    assert got_a == pytest.approx(exact_a, rel=0.01)
    assert got_b == pytest.approx(exact_b, rel=0.01)


def test_perpendicular_rectangles_match_closed_form(box_a: ViewFactors, box_b: ViewFactors) -> None:
    """Adjacent faces match the common-edge formula within 1 percent."""
    exact_a = perpendicular_rect_view_factor(2.0, 1.0, 1.0)
    exact_b = perpendicular_rect_view_factor(2.0, 1.0, 0.5)
    got_a = box_a.f[_idx(box_a, "w:-x"), _idx(box_a, "w:-z")]
    got_b = box_b.f[_idx(box_b, "w:-x"), _idx(box_b, "w:+y")]
    assert got_a == pytest.approx(exact_a, rel=0.01)
    assert got_b == pytest.approx(exact_b, rel=0.01)


def test_cube(cube: ViewFactors) -> None:
    """A closed cube has 0.2000 adjacent and 0.1998 opposite factors."""
    _check_vf(cube)
    assert cube.leak_fraction < 1e-3
    np.testing.assert_allclose(np.diag(cube.f), 0.0, atol=0.0)
    for i, a in enumerate(cube.names):
        for j, b in enumerate(cube.names):
            if i == j:
                continue
            expected = 0.19982 if a[-1] == b[-1] else 0.20004
            assert cube.f[i, j] == pytest.approx(expected, abs=2e-3)


def test_box_inside_cube() -> None:
    """A convex inner box has no self view and shades the walls from each other."""
    walls = _inward_box(_vec(1.0, 1.0, 1.0))
    inner = list(box_patches("inner", _vec(0.05, 0.0, -0.1), _vec(0.4, 0.3, 0.5)))
    vf = view_factors(walls + inner, 100_000, SEED + 3)
    _check_vf(vf)
    k = _idx(vf, "inner")
    assert vf.f[k, k] == 0.0
    assert vf.leak_fraction < 1e-3
    wall_idx = [i for i, n in enumerate(vf.names) if n != "inner"]
    wall_to_wall = vf.f[np.ix_(wall_idx, wall_idx)].sum(axis=1)
    assert bool(np.all(wall_to_wall < 0.99))
    np.testing.assert_allclose(vf.f[k, wall_idx].sum(), 1.0, atol=1e-9)


def test_facing_patches_have_self_view() -> None:
    """Two facing patches of one surface see each other as a self view factor."""
    walls = _inward_box(_vec(1.0, 1.0, 1.0))
    merged = [
        rect_patch(
            p.name, "xpair" if p.name.endswith("x") else p.surface, p.origin, p.edge_u, p.edge_v
        )
        for p in walls
    ]
    vf = view_factors(merged, 50_000, SEED + 4)
    k = _idx(vf, "xpair")
    assert vf.f[k, k] == pytest.approx(0.1998, abs=0.01)


def test_missing_face_leaks() -> None:
    """A cube with one face removed leaks the view factor to that face."""
    patches = _inward_box(_vec(1.0, 1.0, 1.0), skip="w:+z")
    vf = view_factors(patches, 100_000, SEED + 5, max_leak=0.5)
    assert vf.leak_fraction == pytest.approx(0.20004, abs=0.005)
    _check_vf(vf)
    with pytest.raises(ValueError, match=r"leak fraction 0\.2"):
        view_factors(patches, 20_000, SEED + 5)
    with pytest.raises(ValueError):
        view_factors(patches, 20_000, SEED + 5, max_leak=1.5)


def _partition(face: str) -> Patch:
    """Return one side of a zero-thickness partition at x = 0 in a 2 x 1 x 1 m box."""
    corner = _vec(0.0, -0.5, -0.5)
    if face == "-x":
        return rect_patch("pl", "part_l", corner, _vec(0, 0, 1.0), _vec(0, 1.0, 0))
    return rect_patch("pr", "part_r", corner, _vec(0, 1.0, 0), _vec(0, 0, 1.0))


@pytest.mark.parametrize("order", ["lr", "rl"])
def test_thin_partition_independent_of_patch_order(order: str) -> None:
    """Coincident back-to-back patches: each side is seen only by the wall it faces."""
    sides = [_partition("-x"), _partition("+x")]
    if order == "rl":
        sides.reverse()
    vf = view_factors([*_inward_box(_vec(2.0, 1.0, 1.0)), *sides], 60_000, SEED + 7)
    assert vf.leak_fraction == 0.0
    _check_vf(vf)
    exact = parallel_rect_view_factor(1.0, 1.0, 1.0)
    assert vf.f[_idx(vf, "w:-x"), _idx(vf, "part_r")] == 0.0
    assert vf.f[_idx(vf, "w:+x"), _idx(vf, "part_l")] == 0.0
    assert vf.f[_idx(vf, "w:-x"), _idx(vf, "part_l")] == pytest.approx(exact, abs=0.006)
    assert vf.f[_idx(vf, "w:+x"), _idx(vf, "part_r")] == pytest.approx(exact, abs=0.006)


def test_back_side_hit_counts_as_leak() -> None:
    """Rays reaching the back of a one-sided patch are misses, never credited to it."""
    patches = [*_inward_box(_vec(2.0, 1.0, 1.0)), _partition("+x")]
    with pytest.raises(ValueError, match="w:-x"):
        view_factors(patches, 30_000, SEED + 8)
    vf = view_factors(patches, 30_000, SEED + 8, max_leak=0.5)
    wall = _idx(vf, "w:-x")
    assert vf.f[wall, _idx(vf, "part_r")] == 0.0
    assert vf.leak_fraction == pytest.approx(parallel_rect_view_factor(1.0, 1.0, 1.0), abs=0.01)


def test_reciprocity_failure_raises() -> None:
    """Two open plates that cannot be made reciprocal raise ValueError."""
    big = rect_patch("big", "big", _vec(-1.0, -1.0, 0.0), _vec(2.0, 0, 0), _vec(0, 2.0, 0))
    small = rect_patch("small", "small", _vec(-0.25, -0.25, 0.5), _vec(0, 0.5, 0), _vec(0.5, 0, 0))
    with pytest.raises(ValueError, match="leak fraction"):
        view_factors([big, small], 20_000, 1)
    with pytest.raises(ValueError, match="reciprocal"):
        view_factors([big, small], 20_000, 1, max_leak=1.0)


def test_determinism() -> None:
    """The same seed gives identical results and another seed differs."""
    patches = _inward_box(_vec(1.0, 0.5, 0.7))
    first = view_factors(patches, 20_000, 7)
    second = view_factors(patches, 20_000, 7)
    other = view_factors(patches, 20_000, 8)
    assert np.array_equal(first.f, second.f)
    assert first.leak_fraction == second.leak_fraction
    assert not np.array_equal(first.f, other.f)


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


def test_absorbed_fractions_open_cavity() -> None:
    """Absorbed fractions sum to 1 and equal the Gebhart row of the opening."""
    walls = _inward_box(_vec(1.0, 1.0, 1.0))
    patches = [
        rect_patch(p.name, "opening" if p.name == "w:+z" else p.name, p.origin, p.edge_u, p.edge_v)
        for p in walls
    ]
    vf = view_factors(patches, 50_000, SEED + 6)
    alpha = np.array([0.15 if n != "opening" else 1.0 for n in vf.names])
    frac = absorbed_fractions(vf, alpha, "opening")
    np.testing.assert_allclose(frac.sum(), 1.0, atol=1e-12)
    np.testing.assert_allclose(frac, gebhart(vf.f, alpha)[_idx(vf, "opening")], atol=0.0)
    assert 0.0 < frac[_idx(vf, "opening")] < 1.0
    with pytest.raises(ValueError):
        absorbed_fractions(vf, alpha, "missing")
