"""Tests of the interactive view: page data, the written page, and a browser check.

The browser check (``test_browser_real_example``) resolves the installed example with a
reduced trace (2000 rays per surface, 200 map directions, 36 sample points), writes the
full page and a heat-flow variant with synthetic flows, and drives both in Chromium
through ``view_browser_check.js``. It is skipped when Node or its Playwright package is
not available. Screenshots go to the folder named by ``TCS_VIEW_SHOTS`` or to the test's
temporary folder.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tcs.cases.envload import ViewStore
from tcs.check_cmd import geometry_settings
from tcs.geometry.cache import geometry_key, load_geometry, save_geometry
from tcs.geometry.checks import static_checks, traced_checks
from tcs.geometry.place import place
from tcs.inputs.graph_schema import Provenance
from tcs.inputs.load import Inputs, load_inputs, read_inputs_sections
from tcs.inputs.validate import ValidationReport, validate_all
from tcs.inputs.validate_tables import FinishRow, ProvenanceRow, ProvenanceTable
from tcs.report.flow_rows import FlowKind, FlowRow
from tcs.report.heatflow_page import FlowPage, page_base, write_flow_files
from tcs.report.html_view import (
    flows_block,
    render_view_html,
    view_data,
    write_view_html,
    write_view_html_full,
    write_view_page,
)
from tcs.report.html_view_data import finish_records, link_pairs, prov_record, validation_record
from tcs.resolve.build import BuildResult, build_resolved, poses_used
from tcs.resolve.exchange import Exchange, build_exchange, ir_links
from tcs.resolve.resolved import (
    Bands,
    Checks,
    FileRef,
    JsonValue,
    RadEntry,
    ReferenceLoad,
    Resolved,
    ResolvedConductor,
    ResolvedNode,
    ResolvedSurface,
    SkyShare,
)
from tcs.settings import Configs
from tcs.types import Finding, Severity
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "view_browser_check.js"

IDS = ("j1", "j2", "p1", "c1", "n1")
NODES = ("jetson", "jetson", "plate", "cover", "facility")
AREAS = np.array([0.01, 0.008, 0.02, 0.015, 0.05])


def _exchange() -> Exchange:
    """Small exchange: five surfaces, sinks space and station."""
    rng = np.random.default_rng(7)
    final = rng.uniform(0.05, 1.0, (5, 6))
    np.fill_diagonal(final[:, :5], 0.0)
    final /= final.sum(axis=1, keepdims=True)
    split = np.tile(np.array([[0.7, 0.3]]), (5, 1))
    return build_exchange(IDS, NODES, AREAS, final, split, ["station"])


def _geometry(k: int) -> dict[str, JsonValue]:
    """Placed shape record for surface k."""
    if k == 2:
        return {"shape": "disc", "center_m": [0.0, 0.0, 0.1], "normal": [0.0, 0.0, 1.0],
                "radius_m": 0.05, "holes": []}  # fmt: skip
    if k == 3:
        return {"shape": "cylinder", "center_m": [0.0, 0.0, 0.2], "axis": [0.0, 0.0, 1.0],
                "radius_m": 0.03, "length_m": 0.1, "side": "out", "holes": []}  # fmt: skip
    hole: JsonValue = {"shape": "rect", "corner_m": [0.02, -0.1, 0.02],
                       "edge_u_m": [0.02, 0.0, 0.0], "edge_v_m": [0.0, 0.0, 0.02]}  # fmt: skip
    return {"shape": "rect", "corner_m": [0.0, -0.1 * (k + 1), 0.0], "edge_u_m": [0.1, 0.0, 0.0],
            "edge_v_m": [0.0, 0.0, 0.1], "holes": [hole] if k == 0 else []}  # fmt: skip


def synthetic_result(env: str = "on_facility", pose: str = "operating") -> BuildResult:
    """A small BuildResult with the node names of the example."""
    ex = _exchange()
    nodes = (
        ResolvedNode("jetson", "diffusion", "payload", "Jetson", "electronics", 0.2, 140.0, 0.018,
                     {"imaging": 25.0}, {"hot_operating_c": 80.0}, {}),
        ResolvedNode("plate", "diffusion", "payload", "Plate", "structure", 0.9, 765.0, 0.02, {},
                     {}, {}),
        ResolvedNode("cover", "diffusion", "payload", None, None, 0.1, 75.0, 0.015, {}, {}, {}),
        ResolvedNode("facility", "boundary", "environment", "PC", None, None, None, 0.05, {}, {},
                     {"high": 45.0, "low": -35.0}),
        ResolvedNode("station", "boundary", "environment", "Station", None, None, None, 0.0, {},
                     {}, {"high": 50.0, "low": -50.0}),
    )  # fmt: skip
    conductors = (
        ResolvedConductor("eps_plate", "jetson", "plate", 0.7, (1.2, 1.7), None),
        ResolvedConductor("cover_plate", "cover", "plate", None, (),
                          {"g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016}),
        ResolvedConductor("mount", "plate", "facility", 0.05, (), None),
    )  # fmt: skip
    surfaces = tuple(
        ResolvedSurface(
            IDS[k], NODES[k], "near" if k == 4 else "payload",
            "disc" if k == 2 else ("cylinder" if k == 3 else "rect"),
            None if k == 3 else (0.0, -1.0, 0.0), (0.0, 0.0, 1.0) if k == 3 else None,
            (0.0, 0.0, 0.0), float(AREAS[k]), 0.0004 if k == 0 else 0.0,
            "pcb_conformal" if k in (1, 4) else "silver_teflon_10mil", 0.0,
            (("space", 0.6), ("j2", 0.1)), 0.6,
            (("station", 0.2),), 0.3, 0.4, _geometry(k),
        )
        for k in range(5)
    )  # fmt: skip
    eps = np.full(5, 0.9)
    links = ir_links(ex, eps)
    radiation = tuple(
        RadEntry(link.name, link.node_a, link.node_b, link.area_factor_m2,
                 6.1 * link.area_factor_m2)
        for link in links
    )  # fmt: skip
    absorbed = {"bol": 1.5, "eol": 1.7}
    ref = ReferenceLoad(
        "high_combined",
        "XVV_POS",
        None,
        0.0,
        "j1",
        Bands(1.0, 0.5, 2.0),
        Bands(2.0, 0.5, 2.5),
        absorbed,
    )
    resolved = Resolved(
        FileRef("baseline", "0" * 64), FileRef(env, "1" * 64), pose, {"attitude": "XVV_POS"},
        {"rays_per_surface": 1000}, {"mass_kg": 1.2}, nodes, conductors, surfaces,
        (SkyShare("starboard", "station", 0.125),), radiation, (ref,),
        Checks(0.0, 0.0, 0.001, 0.002, 0.0, 1e-12),
    )  # fmt: skip
    return BuildResult(resolved, ex, (Finding("G8", Severity.INFO, "x", "note </script>"),))


def synthetic_report() -> ValidationReport:
    """A report with each table filled once and a duplicated finding."""
    f = Finding("S7", Severity.WARN, "baseline.json:conductors[a]", "check the unit")
    return ValidationReport(
        (f, f, Finding("O1", Severity.INFO, "baseline.json", "finishes")),
        (FinishRow("j2", "jetson", "pcb_conformal", 0.008, 0.25, 0.8, 0.85, 0.9, -40.0),),
        ProvenanceTable({"GIVEN": 3}, (ProvenanceRow("a", "ASSUMED", None, None),), ()),
    )


def example_inputs() -> Inputs:
    """The installed example files, loaded."""
    envs = sorted((ROOT / "environments").glob("*.json"))
    return load_inputs(ROOT / "graphs" / "baseline.json", envs, ROOT / "study.json")


def _page_json(text: str) -> dict[str, JsonValue]:
    """The embedded data of a written page."""
    m = re.search(r'<script id="view-data" type="application/json">(.*?)</script>', text, re.S)
    assert m is not None
    data = json.loads(m.group(1))
    assert isinstance(data, dict)
    return data


def _assert_self_contained(text: str) -> None:
    """No external reference of any kind, ASCII only, LF only."""
    assert text.isascii()
    assert "\r" not in text
    for bad in ("http://", "https://", "//cdn", "@import", "<link", "fetch(", "XMLHttpRequest"):
        assert bad not in text, bad
    for m in re.finditer(r"""(?:src|href)\s*=\s*["']([^"']*)""", text):
        assert m.group(1).startswith("#"), m.group(0)
    for m in re.finditer(r"url\(([^)]*)\)", text):
        assert m.group(1).startswith("#"), m.group(0)


def _keys(value: JsonValue) -> list[str]:
    """Every object key of a JSON value, nested ones included."""
    if isinstance(value, dict):
        return [k for key, item in value.items() for k in (key, *_keys(item))]
    if isinstance(value, list):
        return [k for item in value for k in _keys(item)]
    return []


def assert_no_coating(text: str) -> None:
    """The page code has no coating word or selector, and its data no coating key.

    Text values of the data (notes and sources of the inputs) may still name one.
    """
    data = _page_json(text)
    code = re.sub(r'(<script id="view-data" type="application/json">).*?(</script>)', "", text,
                  flags=re.S)  # fmt: skip
    assert "coating" not in code.lower() and "sel-coating" not in text
    assert 'id="sel-life"' in code
    assert not [k for k in _keys(data) if "coating" in k.lower()]


def test_prov_record_drops_absent_fields() -> None:
    """Only present provenance fields are written."""
    assert prov_record(Provenance("GIVEN", None, "n")) == {"tag": "GIVEN", "note": "n"}
    assert prov_record(Provenance(None, None, None)) == {}


def test_link_pairs_sum_to_links() -> None:
    """With at most three terms per link the pairs add up to the link factor."""
    ex = _exchange()
    eps = np.array([0.9, 0.8, 0.85, 0.3, 0.7])
    pairs = link_pairs(ex, eps)
    links = {link.name: link.area_factor_m2 for link in ir_links(ex, eps)}
    assert set(pairs) == set(links)
    for name, rows in pairs.items():
        assert isinstance(rows, list) and 1 <= len(rows) <= 3
        values = [float(r[2]) for r in rows if isinstance(r, list) and isinstance(r[2], float)]
        assert values == sorted(values, reverse=True)
        assert sum(values) == pytest.approx(links[name], rel=1e-5)
    jp = pairs["rad:jetson:plate"]
    assert isinstance(jp, list) and {r[0] for r in jp if isinstance(r, list)} == {"j1", "j2"}
    assert [r[1] for r in pairs["rad:jetson:space"] if isinstance(r, list)][0] == "space"


def test_flows_block_layout() -> None:
    """Flow rows become compact lists; temperatures are one map node -> values."""
    rows = [
        FlowRow(FlowKind.CONDUCTOR, "eps_plate", "jetson", "plate", 1.5, 1.0, 2.0),
        FlowRow(FlowKind.POWER, "jetson", "jetson", None, 25.0, 25.0, 25.0),
        FlowRow(FlowKind.ENV_SOLAR, "j1", "jetson", None, 0.5, 0.0, 1.0),
    ]
    block = flows_block(("on_facility", "operating", "eol"), ("of_imaging_hot", "high_combined"),
                        rows, {"jetson": (30.0, 25.0, 35.0)})  # fmt: skip
    assert list(block) == ["environment", "pose", "life", "case", "flux", "temps_c", "rows"]
    assert block["case"] == "of_imaging_hot" and block["life"] == "eol"
    assert block["flux"] == "high_combined"
    assert block["rows"] == [["conductor", "eps_plate", "jetson", "plate", 1.5, 1.0, 2.0],
                             ["power", "jetson", "jetson", None, 25.0, 25.0, 25.0],
                             ["env_solar", "j1", "jetson", None, 0.5, 0.0, 1.0]]  # fmt: skip
    assert block["temps_c"] == {"jetson": [30.0, 25.0, 35.0]}
    bound = flows_block(("on_facility", "operating", None), ("of_hot_bound", "high_combined"),
                        [], {})  # fmt: skip
    assert bound["life"] is None and bound["rows"] == []


def test_validation_record_removes_duplicates() -> None:
    """Findings are listed once and counted by severity; the finish rows carry the optics."""
    report = synthetic_report()
    rec = validation_record(report, report.findings)
    assert list(rec) == ["counts", "finishes", "findings", "provenance"]
    assert rec["counts"] == {"ERROR": 0, "WARN": 1, "INFO": 1}
    assert isinstance(rec["findings"], list) and len(rec["findings"]) == 2
    assert rec["finishes"] == [
        {"surface": "j2", "node": "jetson", "finish": "pcb_conformal", "area_m2": 0.008,
         "share": 0.25, "absorptance_bol": 0.8, "absorptance_eol": 0.85, "emittance": 0.9,
         "min_temp_c": -40.0}
    ]  # fmt: skip


def test_finish_records_of_the_example() -> None:
    """A finish record holds the absorptance per life, the emittance and the minimum."""
    graph = example_inputs().graph
    assert graph is not None
    recs = finish_records(graph.finishes)
    teflon = recs["silver_teflon_10mil"]
    assert isinstance(teflon, dict)
    assert teflon["absorptance"] == {"bol": 0.08, "eol": 0.1}
    assert teflon["emittance"] == 0.81 and teflon["min_temp_c"] == -40.0


def test_hook_page_structure_and_determinism(tmp_path: Path) -> None:
    """The hook writes a self-contained, deterministic page with every scene."""
    results = [
        ("on_facility", synthetic_result()),
        ("transfer", synthetic_result("transfer", "stowed")),
    ]
    path = write_view_html(tmp_path / "baseline", results, synthetic_report())
    assert path == tmp_path / "baseline" / "view.html"
    first = path.read_bytes()
    write_view_html(tmp_path / "baseline", results, synthetic_report())
    assert path.read_bytes() == first
    text = first.decode("utf-8")
    _assert_self_contained(text)
    assert "coating" not in text.lower() and "swept" not in text
    assert '</script>"' not in text and "note <\\/script>" in text
    data = _page_json(text)
    assert data["schema"] == "tcs-view/2" and data["title"] == "baseline"
    assert list(data) == ["schema", "title", "lives", "meta", "scenes", "validation"]
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    assert [(s["environment"], s["pose"]) for s in scenes if isinstance(s, dict)] == [
        ("on_facility", "operating"), ("transfer", "stowed")]  # fmt: skip
    assert data["meta"] == {"graph": None, "environments": {}}
    assert "flows" not in data
    rules = [f["rule"] for f in data["validation"]["findings"]]  # type: ignore[call-overload,index]
    assert rules == ["S7", "O1", "G8"]


def test_full_page_with_inputs(tmp_path: Path) -> None:
    """With the inputs the page carries grid cells, mass items, parts and link pairs."""
    inputs = example_inputs()
    report = validate_all(inputs, None)
    results = [("on_facility", synthetic_result())]
    path = write_view_html_full(tmp_path, results, report, inputs, report.findings)
    data = _page_json(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    assert isinstance(meta, dict)
    graph = meta["graph"]
    assert isinstance(graph, dict)
    nodes = graph["nodes"]
    assert isinstance(nodes, dict)
    jetson = nodes["jetson"]
    assert isinstance(jetson, dict) and jetson["view_xy"] == [0, 3] and jetson["mass"]
    parts = graph["conductors"]["backstop_port"]["parts"]  # type: ignore[call-overload,index]
    assert len(parts) == 3 and parts[0]["tag"] == "ASSUMED" and parts[0]["count"] == 2
    envs = meta["environments"]
    assert isinstance(envs, dict) and set(envs) == {"on_facility", "transfer", "worksite"}
    sky = envs["on_facility"]["sky"]  # type: ignore[call-overload,index]
    assert [r["shape"] for r in sky] == ["patch", "cap", "patch"]
    scene = data["scenes"][0]  # type: ignore[index]
    pairs = scene["pairs"]  # type: ignore[call-overload,index]
    radiation = scene["resolved"]["radiation"]  # type: ignore[call-overload,index]
    assert set(pairs) == {r["id"] for r in radiation}
    assert all(isinstance(r["ea_m2"], float) for r in radiation)
    assert "coatings" not in data


def test_pages_know_no_coating(tmp_path: Path) -> None:
    """Neither the page data nor the template carries a coating word or selector."""
    inputs = example_inputs()
    report = validate_all(inputs, None)
    results = [("on_facility", synthetic_result())]
    path = write_view_html_full(tmp_path, results, report, inputs, report.findings)
    assert_no_coating(path.read_text(encoding="utf-8"))


def test_page_without_results(tmp_path: Path) -> None:
    """A check that stopped before the trace still gives a page with the findings."""
    path = write_view_html(tmp_path / "g", [], synthetic_report())
    data = _page_json(path.read_text(encoding="utf-8"))
    assert data["scenes"] == [] and data["title"] == "g"


def test_flows_page_embeds_block(tmp_path: Path) -> None:
    """A page with a flows block keeps it verbatim."""
    data = view_data([("on_facility", synthetic_result())], synthetic_report(), None, None, "b")
    rows = [FlowRow(FlowKind.CONDUCTOR, "mount", "plate", "facility", 0.4, 0.3, 0.5)]
    data["flows"] = flows_block(("on_facility", "operating", "bol"), ("c", "low_olr"), rows, {})
    path = write_view_page(tmp_path / "hf" / "heatflow.html", data)
    text = path.read_text(encoding="utf-8")
    _assert_self_contained(text)
    assert _page_json(text)["flows"] == data["flows"]


def test_render_rejects_nan() -> None:
    """NaN in the data is an error, not invalid JSON in the page."""
    with pytest.raises(ValueError):
        render_view_html({"x": float("nan")})


def build_example(out_dir: Path, configs: Configs) -> tuple[Path, Path]:
    """Resolve the installed example (reduced trace); write its page and a heat-flow page
    with heatflow_page.write_flow_files."""
    inputs = example_inputs()
    graph, study = inputs.graph, inputs.study
    assert graph is not None and study is not None
    report = validate_all(inputs, read_inputs_sections())
    findings = list(report.findings)
    settings = geometry_settings(configs.geometry)
    tol = configs.checks.geometry_check_tol
    results: list[tuple[str, BuildResult]] = []
    for env in inputs.environments:
        poses = poses_used(graph, env)
        findings += static_checks(graph, env, poses)
        traced = []
        for pose in poses:
            placed = place(graph, env, pose)
            surfaces = placed.kernel()
            key = geometry_key(surfaces, settings)
            geo = load_geometry(key, tuple(s.id for s in surfaces), ROOT / ".cache")
            if geo is None:
                geo = geometry_of(surfaces, settings)
                save_geometry(geo, ROOT / ".cache")
            traced.append((placed, geo))
        findings += traced_checks(env, traced, configs.checks.max_back_hit, tol, tol)
        for placed, geo in traced:
            result = build_resolved(
                graph,
                env,
                study,
                placed,
                geo,
                ("0" * 64, "1" * 64),
                configs.geometry,
                configs.loads,
                ViewStore(),
            )
            findings += result.findings
            results.append((env.name, result))
    page = write_view_html_full(out_dir, results, report, inputs, findings)
    first = results[0][1].resolved
    temps = {n.id: 20.0 - 4.0 * k for k, n in enumerate(first.nodes)}
    temps["space"] = -270.0
    rows: list[FlowRow] = []
    tc = {k: (v, v - 5.0, v + 5.0) for k, v in temps.items() if k != "space"}
    for cond in first.conductors:
        w = (cond.g_w_per_k or 0.1) * (temps[cond.a] - temps[cond.b])
        rows.append(FlowRow(FlowKind.CONDUCTOR, cond.id, cond.a, cond.b, w, w - 1, w + 1))
    for rad in first.radiation:
        w = rad.g300_w_per_k * (temps[rad.a] - temps[rad.b])
        rows.append(FlowRow(FlowKind.RADIATION, rad.id, rad.a, rad.b, w, w, w))
    for node in first.nodes:
        if node.power_w:
            p = max(node.power_w.values())
            rows.append(FlowRow(FlowKind.POWER, node.id, node.id, None, p, 0.0, p))
    for s in first.surfaces:
        if s.origin == "payload":
            q = 100.0 * s.area_m2
            rows.append(FlowRow(FlowKind.ENV_SOLAR, s.id, s.node, None, q, 0.0, 2 * q))
            rows.append(FlowRow(FlowKind.SURFACE_NET_TO_SPACE, s.id, s.node, None, q, q, q))
    base = page_base(results, report, inputs, findings, results[0][0])
    scene = (results[0][0], first.pose, "eol")
    flow_page = FlowPage("of_imaging_hot", "high_combined", None, scene, tuple(rows), tc)
    _, flows = write_flow_files(out_dir / "cases" / "of_imaging_hot", base, flow_page)
    return page, flows


def _node_ready() -> bool:
    """True if Node and its Playwright package can be used."""
    node = shutil.which("node")
    if node is None:
        return False
    probe = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, timeout=60)
    return probe.returncode == 0


@pytest.mark.skipif(not _node_ready(), reason="Node.js with Playwright is not available")
def test_browser_real_example(tmp_path: Path, reduced_configs: Configs) -> None:
    """The real example page runs in Chromium without errors and every control works."""
    page, flows = build_example(tmp_path / "baseline", reduced_configs)
    for path in (page, flows):
        assert_no_coating(path.read_text(encoding="utf-8"))
    assert page.stat().st_size < 2_000_000
    shots = Path(os.environ.get("TCS_VIEW_SHOTS", str(tmp_path / "shots")))
    node = shutil.which("node")
    assert node is not None
    run = subprocess.run(
        [node, str(SCRIPT), str(page), str(flows), str(shots)],
        capture_output=True, text=True, timeout=300, cwd=str(tmp_path),
    )  # fmt: skip
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-4000:]
    summary = json.loads(run.stdout.strip().splitlines()[-1])
    assert summary["errors"] == [] and summary["failed_requests"] == []
    assert summary["scenes"] == 4 and summary["panels"] >= 4
