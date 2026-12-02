"""Tests of tcs.resolve.exchange against gray-body network solutions, sinks, finish life
and the absorption bookkeeping (rule E3)."""

import math
from pathlib import Path

import numpy as np
import pytest
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.place import SurfaceKind, place
from tcs.geometry.sky import make_patch, split_all
from tcs.inputs.graph_schema import NO_PROVENANCE, Finish
from tcs.inputs.load import load_environment, load_graph
from tcs.resolve.exchange import (
    Exchange,
    Life,
    absorption,
    build_exchange,
    g300_w_per_k,
    ir_links,
    surface_optics,
    surface_shares,
)
from tcs.settings import Configs
from tcs.solve import solve_steady
from tcs.types import SIGMA_W_PER_M2_K4, Network, Node, RadLink
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
AGES = Finish("c", 0.2, 0.3, 0.85, None, NO_PROVENANCE)


def _ex(
    f: np.ndarray,
    areas: list[float],
    nodes: list[str],
    split: np.ndarray | None = None,
    region_nodes: tuple[str, ...] = (),
) -> Exchange:
    """Exchange from a closed matrix with an escaped column."""
    n = len(areas)
    sp = np.ones((n, 1)) if split is None else split
    ids = [f"s{i}" for i in range(n)]
    return build_exchange(ids, nodes, np.array(areas), f, sp, list(region_nodes))


def _link(links: tuple[RadLink, ...], a: str, b: str) -> float:
    """Area factor of one link, 0 if absent."""
    name = f"rad:{min(a, b)}:{max(a, b)}"
    return next((link.area_factor_m2 for link in links if link.name == name), 0.0)


def test_two_surface_enclosure() -> None:
    """Concentric surfaces: link equals the two-surface network formula."""
    a1, a2, e1, e2 = 0.5, 2.0, 0.3, 0.8
    f = np.array([[0.0, 1.0, 0.0], [a1 / a2, 1.0 - a1 / a2, 0.0]])
    links = ir_links(_ex(f, [a1, a2], ["a", "b"]), np.array([e1, e2]))
    expected = 1.0 / ((1.0 - e1) / (e1 * a1) + 1.0 / a1 + (1.0 - e2) / (e2 * a2))
    assert _link(links, "a", "b") == pytest.approx(expected, rel=1e-12)
    assert _link(links, "a", "space") == 0.0


def test_three_surface_enclosure_against_radiosity() -> None:
    """A long triangular duct: net flows from the links equal the radiosity solution.

    Radiosity method: ``J_i = eps_i Eb_i + (1 - eps_i) sum_j F_ij J_j`` and
    ``q_i = A_i eps_i / (1 - eps_i) (Eb_i - J_i)``; crossed strings for F.
    """
    lengths = np.array([1.0, 2.0, 2.5])
    eps = np.array([0.3, 0.6, 0.9])
    temps = np.array([300.0, 400.0, 500.0])
    f = np.zeros((3, 4))
    for i in range(3):
        for j in range(3):
            if i != j:
                k = 3 - i - j
                f[i, j] = (lengths[i] + lengths[j] - lengths[k]) / (2.0 * lengths[i])
    eb = SIGMA_W_PER_M2_K4 * temps**4
    j_rad = np.linalg.solve(np.eye(3) - (1.0 - eps)[:, None] * f[:, :3], eps * eb)
    q_ref = lengths * eps / (1.0 - eps) * (eb - j_rad)
    links = ir_links(_ex(f, list(lengths), ["a", "b", "c"]), eps)
    names = ["a", "b", "c"]
    q = np.zeros(3)
    for i in range(3):
        for j in range(3):
            if i != j:
                q[i] += (
                    SIGMA_W_PER_M2_K4
                    * _link(links, names[i], names[j])
                    * (temps[i] ** 4 - temps[j] ** 4)
                )
    np.testing.assert_allclose(q, q_ref, rtol=1e-10)
    assert float(np.sum(q)) == pytest.approx(0.0, abs=1e-9)


def test_face_that_sees_only_sky_gets_eps_area_to_space() -> None:
    """A lone face: link to space = emittance x area; to a region node likewise."""
    f = np.array([[0.0, 1.0]])
    links = ir_links(_ex(f, [0.03], ["a"]), np.array([0.85]))
    assert _link(links, "a", "space") == pytest.approx(0.85 * 0.03, rel=1e-14)
    split = np.array([[0.25, 0.75]])
    links = ir_links(_ex(f, [0.03], ["a"], split, ("station",)), np.array([0.85]))
    assert _link(links, "a", "space") == pytest.approx(0.25 * 0.85 * 0.03, rel=1e-14)
    assert _link(links, "a", "station") == pytest.approx(0.75 * 0.85 * 0.03, rel=1e-14)


def test_regions_on_one_node_merge_and_add_to_its_surfaces() -> None:
    """Two regions on one node are one sink; a near surface on that node adds to the link."""
    f = np.array([[0.0, 0.2, 0.8], [0.1, 0.0, 0.9]])
    split = np.array([[0.5, 0.3, 0.2], [1.0, 0.0, 0.0]])
    ex = _ex(f, [1.0, 2.0], ["a", "station"], split, ("station", "station"))
    assert ex.sinks == ("space", "station")
    assert ex.f.shape == (2, 4)
    assert ex.f[0, 3] == pytest.approx(0.8 * 0.5)
    np.testing.assert_allclose(np.sum(ex.f, axis=1), 1.0, rtol=1e-14)
    links = ir_links(ex, np.array([1.0, 1.0]))
    assert _link(links, "a", "station") == pytest.approx(1.0 * (0.2 + 0.8 * 0.5), rel=1e-12)


def test_infrared_links_identical_at_both_lives() -> None:
    """Emittance does not depend on life, so the links are identical."""
    table = {"c": AGES, "glass": Finish("glass", 0.9, 0.9, 0.84, None, NO_PROVENANCE)}
    finishes = ["c", "glass", "c"]
    a_bol, e_bol = surface_optics(finishes, table, Life.BOL)
    a_eol, e_eol = surface_optics(finishes, table, Life.EOL)
    assert np.array_equal(e_bol, e_eol) and a_eol[0] == 0.3 and a_eol[1] == 0.9
    assert a_bol[0] == 0.2 and a_bol[1] == 0.9 and e_bol[0] == 0.85
    f = np.array([[0.0, 0.3, 0.1, 0.6], [0.2, 0.0, 0.2, 0.6], [0.05, 0.1, 0.0, 0.85]])
    ex = _ex(f, [1.0, 1.5, 2.0], ["a", "b", "c"])
    assert ir_links(ex, e_bol) == ir_links(ex, e_eol)


def test_sunlit_plate_absorbs_in_the_ratio_of_absorptances() -> None:
    """A plate with no second surface absorbs a times the incident power at each life."""
    ex = _ex(np.array([[0.0, 1.0]]), [0.04], ["a"])
    out = {}
    for life in (Life.BOL, Life.EOL):
        alpha, _ = surface_optics(["c"], {"c": AGES}, life)
        out[life] = float(np.array([100.0]) @ absorption(ex, alpha).to_nodes[:, 0])
    assert out[Life.BOL] == pytest.approx(20.0, rel=1e-14)
    assert out[Life.BOL] / out[Life.EOL] == pytest.approx(0.2 / 0.3, rel=1e-14)


def test_absorbed_plus_lost_is_incident() -> None:
    """Rule E3 per band on a random open enclosure, to 1e-12."""
    rng = np.random.default_rng(3)
    f = rng.random((5, 6))
    f[np.arange(5), np.arange(5)] = 0.0
    f = f / np.sum(f, axis=1, keepdims=True)
    a = rng.uniform(0.05, 0.95, 5)
    ab = absorption(_ex(f, list(rng.uniform(0.1, 1.0, 5)), ["a", "a", "b", "c", "d"]), a)
    np.testing.assert_allclose(np.sum(ab.to_nodes, axis=1) + ab.lost, 1.0, rtol=1e-12)
    shares = surface_shares(_ex(f, [1.0] * 5, ["a"] * 5), a)
    np.testing.assert_allclose(np.sum(shares, axis=1), 1.0, rtol=1e-12)


def test_unknown_finish_is_refused() -> None:
    """A finish id that the table lacks raises ValueError."""
    with pytest.raises(ValueError, match="not defined"):
        surface_optics(["c", "x"], {"c": AGES}, Life.BOL)


def test_g300() -> None:
    """g300 = 4 sigma 300^3 ea."""
    assert g300_w_per_k(0.0125) == pytest.approx(4 * SIGMA_W_PER_M2_K4 * 2.7e7 * 0.0125)


def test_two_hemispheres_at_one_temperature(configs: Configs) -> None:
    """Sky regions over both hemispheres on boundary nodes at T: nothing reaches space and
    the unpowered payload settles at T.

    Tolerance: every map direction belongs to one of the two closed patches, so the space
    share of the split is exactly 0 whatever the map resolution; the links to space are
    absent (not merely small) and the steady solve is held to the solver's 1e-6 W.
    """
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    env = load_environment(ROOT / "environments" / "on_facility.json").value
    assert graph is not None and env is not None
    placed = place(graph, env, "operating")
    payload = tuple(p.surface for p in placed.surfaces if p.kind is SurfaceKind.PAYLOAD)
    nodes = [p.node for p in placed.surfaces if p.kind is SurfaceKind.PAYLOAD]
    geo = geometry_of(payload, GeometrySettings(2000, 1, 300))
    regions = (
        make_patch((0.0, 2.0 * math.pi), (0.0, 0.5 * math.pi)),
        make_patch((0.0, 2.0 * math.pi), (-0.5 * math.pi, 0.0)),
    )
    split = split_all(geo.visibility, np.eye(3), regions)
    assert float(np.max(split[:, 0])) == 0.0
    ex = build_exchange(
        [s.id for s in payload], nodes, geo.trace.areas_m2, geo.trace.final, split,
        ["upper", "lower"],
    )  # fmt: skip
    links = ir_links(ex, np.full(len(payload), 0.85))
    assert not any("space" in link.name for link in links)
    t_k = 250.0
    names = sorted({n for link in links for n in (link.node_a, link.node_b)})
    net_nodes = tuple(Node(n, 1.0, n in ("upper", "lower"), t_k) for n in names)
    result = solve_steady(Network(net_nodes, (), links), np.zeros(len(names)), configs.steady)
    assert result.converged
    np.testing.assert_allclose(result.temps_k, t_k, rtol=1e-9)
