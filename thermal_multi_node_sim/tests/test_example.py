"""End-to-end checks of the installed example: the commands as the user runs them.

``thermal.py`` runs in a subprocess from the repository root, as the README shows, on the
installed graph, environments, study and case file. To stay cheap every command uses a
copy of ``configs/`` with 5,000 rays per surface, 300 visibility directions and 144
visibility points per surface, ``--no-cache`` (nothing is written to ``.cache/``) and a
temporary ``--out`` folder. One ``run`` of the whole case file is shared by the tests of
the run folder. Only results that do not depend on Monte Carlo noise are compared with
fixed values.
"""

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from tcs.inputs.fmt import format_text
from tcs.inputs.load import load_cases, load_environment, load_graph, load_study
from tcs.inputs.load_config import load_configs
from tcs.report.tables import SUMMARY_COLUMNS
from tcs.types import Finding, Severity

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
THERMAL = ROOT / "thermal.py"
GRAPH = ROOT / "graphs" / "baseline.json"
CASES = ROOT / "cases" / "baseline.json"
STUDY = ROOT / "study.json"
CONFIGS = ROOT / "configs"
ENV_NAMES = ("on_facility", "transfer", "worksite")
ENVIRONMENTS = tuple(ROOT / "environments" / f"{n}.json" for n in ENV_NAMES)
CONFIG_FILES = tuple(sorted(CONFIGS.glob("*.json")))
CHECK_PAIRS = {
    ("on_facility", "operating"),
    ("on_facility", "stowed"),
    ("transfer", "stowed"),
    ("worksite", "stowed"),
}
OLD_LAYOUT = ("bol", "eol", "tables", "states")
REMOVED_OPTIONS = (["--quick"], ["--steady"], ["--only", "x"], ["--life", "bol"])

Row = dict[str, str]


def _thermal(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run thermal.py from the repository root and return the finished process."""
    return subprocess.run(
        [sys.executable, str(THERMAL.relative_to(REPO)), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
        timeout=900,
    )


def _rel(path: Path) -> str:
    """A path of the tool folder relative to the repository root, as the README writes it."""
    return str(path.relative_to(REPO))


def _json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _rows(path: Path) -> list[Row]:
    """Read the rows of a CSV file."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _errors(findings: tuple[Finding, ...]) -> list[Finding]:
    """The ERROR findings."""
    return [f for f in findings if f.severity is Severity.ERROR]


def _files(folder: Path) -> set[str]:
    """Every file below a folder, as POSIX paths relative to it."""
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def _cases() -> list[dict[str, Any]]:
    """The cases of the installed case file, as written."""
    cases = _json(CASES)["cases"]
    assert isinstance(cases, list)
    return cases


def _sides() -> dict[str, list[str]]:
    """The flux set ids of each side of the installed study."""
    sets = _json(STUDY)["flux_sets"]
    assert isinstance(sets, dict)
    out: dict[str, list[str]] = {"high": [], "low": []}
    for name, value in sets.items():
        out[value["side"]].append(name)
    return out


def _side(kind: object) -> str:
    """The flux side of a bound kind."""
    return "high" if kind == "bound_hot" else "low"


def _common(config_dir: Path, out: Path) -> list[str]:
    """The cheap options shared by the solving commands."""
    return ["--config-dir", str(config_dir), "--no-cache", "--out", str(out)]


@pytest.fixture(scope="module")
def cheap_configs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of configs/ with a reduced trace, in canonical layout."""
    folder = tmp_path_factory.mktemp("configs")
    for path in CONFIG_FILES:
        (folder / path.name).write_bytes(path.read_bytes())
    geometry = folder / "geometry.json"
    data = _json(geometry)
    data["rays_per_surface"] = 5000
    data["visibility_directions"] = 300
    data["visibility_points_per_surface"] = 144
    geometry.write_text(format_text(json.dumps(data)), encoding="utf-8", newline="\n")
    return folder


@pytest.fixture(scope="module")
def run_out(cheap_configs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The --out folder of one run of the whole installed case file."""
    out = tmp_path_factory.mktemp("runs")
    args = ["run", _rel(GRAPH), _rel(CASES), *_common(cheap_configs, out), "--workers", "2"]
    done = _thermal(args)
    assert done.returncode == 0, done.stdout + done.stderr
    return out


@pytest.fixture(scope="module")
def run_dir(run_out: Path) -> Path:
    """The run folder runs/<graph>/<cases>/ of the shared run."""
    return run_out / "baseline" / "baseline"


@pytest.fixture(scope="module")
def summary(run_dir: Path) -> list[Row]:
    """The rows of summary.csv of the shared run."""
    return _rows(run_dir / "summary.csv")


def test_installed_files_load_without_error() -> None:
    """The graph, environments, study, case file and configs load with no ERROR."""
    loaded = [
        load_graph(GRAPH),
        load_study(STUDY),
        load_cases(CASES),
        *(load_environment(p) for p in ENVIRONMENTS),
    ]
    for item in loaded:
        assert item.value is not None
        assert _errors(item.findings) == []
    configs = load_configs(CONFIGS)
    assert configs.value is not None
    assert _errors(configs.findings) == []
    assert len(CONFIG_FILES) == 7


@pytest.mark.parametrize(
    "path", [GRAPH, STUDY, CASES, *ENVIRONMENTS, *CONFIG_FILES], ids=lambda p: p.name
)
def test_fmt_check_passes(path: Path) -> None:
    """fmt --check finds every installed file canonical."""
    done = _thermal(["fmt", _rel(path), "--check"])
    assert done.returncode == 0, done.stdout + done.stderr


def test_check_pairs_counts_and_totals(cheap_configs: Path, tmp_path: Path) -> None:
    """check gives no ERROR, the four (environment, pose) pairs and the example totals."""
    done = _thermal(["check", _rel(GRAPH), *_common(cheap_configs, tmp_path)])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "0 ERROR" in done.stdout.splitlines()[0]
    graph_dir = tmp_path / "baseline"
    assert (graph_dir / "validation.md").is_file() and (graph_dir / "view.html").is_file()
    pairs = {(p.parts[-3], p.stem) for p in graph_dir.glob("*/resolved/*.json")}
    assert pairs == CHECK_PAIRS
    graph_conductors = {c["id"] for c in json.loads(GRAPH.read_text("utf-8"))["conductors"]}
    assert len(graph_conductors) == 20
    for env, pose in sorted(CHECK_PAIRS):
        resolved = _json(graph_dir / env / "resolved" / f"{pose}.json")
        assert resolved["schema"] == "tcs-resolved/2"
        assert (graph_dir / env / "resolved" / f"{pose}.view_factors.csv").is_file()
        nodes = [n for n in resolved["nodes"] if n["origin"] == "payload"]
        surfaces = [s for s in resolved["surfaces"] if s["origin"] == "payload"]
        assert len(nodes) == 16
        assert len(surfaces) == 38
        assert graph_conductors <= {c["id"] for c in resolved["conductors"]}
        totals = resolved["totals"]
        assert totals["mass_kg"] == pytest.approx(6.1, abs=1e-9)
        assert totals["c_j_per_k"] == pytest.approx(4856.34, abs=0.01)
        assert totals["power_w"]["imaging"] == pytest.approx(50.0, abs=1e-6)
        assert totals["area_m2"] == pytest.approx(sum(s["area_m2"] for s in surfaces), rel=1e-4)
        numerics = resolved["numerics"]
        assert (numerics["rays_per_surface"], numerics["visibility_directions"]) == (5000, 300)
        checks = resolved["checks"]
        assert checks["row_sum_error"] < 1e-9
        assert checks["bookkeeping_error"] < 1e-9


def test_run_folder_tree(run_dir: Path) -> None:
    """The run folder holds exactly the files of the README layout."""
    expected = {
        "run.json",
        "summary.csv",
        "margins.csv",
        "findings.md",
        "input/graph.json",
        "input/study.json",
        "input/cases.json",
        *(f"input/environments/{n}.json" for n in ENV_NAMES),
        *(f"input/configs/{p.name}" for p in CONFIG_FILES),
        *(f"charts/margins_{n}.png" for n in ENV_NAMES),
    }
    sides = _sides()
    for case in _cases():
        folder = f"cases/{case['id']}"
        if case["kind"] == "orbit":
            expected |= {f"{folder}/{n}" for n in ("history.csv", "state.json")}
            expected.add(f"{folder}/charts/history.png")
            if case.get("heatflow"):
                expected |= {f"{folder}/flows.csv", f"{folder}/heatflow.html"}
        elif case["kind"] == "transient":
            expected |= {f"{folder}/{n}" for n in ("peaks.csv", "state.json")}
            expected.add(f"{folder}/charts/peaks.png")
            if case.get("history"):
                expected |= {f"{folder}/history.csv", f"{folder}/charts/history.png"}
        elif case.get("heatflow"):
            for flux in sides[_side(case["kind"])]:
                expected |= {f"{folder}/flows_{flux}.csv", f"{folder}/heatflow_{flux}.html"}
    assert _files(run_dir) == expected
    old = [p for p in run_dir.parent.rglob("*") if p.is_dir() and p.name in OLD_LAYOUT]
    assert old == []


def test_run_record(run_dir: Path) -> None:
    """run.json: schema, phase seconds, config hashes, solved kinds, bound loads, findings."""
    record = _json(run_dir / "run.json")
    assert record["schema"] == "tcs-run/3"
    seconds = record["seconds"]
    assert set(seconds) == {"total", "trace", "solve", "report"}
    assert all(value >= 0.0 for value in seconds.values())
    assert set(record["configs"]["files"]) == {p.name for p in CONFIG_FILES}
    assert record["solved"] == dict(Counter(c["kind"] for c in _cases()))
    hot = [c["id"] for c in _cases() if c["kind"] == "bound_hot"]
    loads = record["bound_loads"]
    assert sorted((b["case"], b["flux"]) for b in loads) == sorted(
        (case, flux) for case in hot for flux in _sides()["high"]
    )
    for entry in loads:
        assert entry["envelope_total_w"] >= entry["instant_total_w"] > 0.0
    assert record["findings"]["ERROR"] == 0


def test_summary_rows(summary: list[Row], run_dir: Path) -> None:
    """summary.csv: the header, three rows per node of a bound, every case, converged orbits."""
    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        assert tuple(next(csv.reader(handle))) == SUMMARY_COLUMNS
    sides = _sides()
    cases = _cases()
    assert {r["case"] for r in summary} == {c["id"] for c in cases}
    for case in cases:
        rows = [r for r in summary if r["case"] == case["id"]]
        if case["kind"] in ("bound_hot", "bound_cold"):
            per_node: dict[str, list[str]] = {}
            for r in rows:
                per_node.setdefault(r["node"], []).append(r["flux"])
            for fluxes in per_node.values():
                assert sorted(fluxes) == sorted(sides[_side(case["kind"])])
    assert all(r["converged"] == "true" for r in summary if r["kind"] == "orbit")


def _by_node(summary: list[Row], case: str, flux: str) -> dict[str, Row]:
    """The rows of one case and flux set, by node."""
    return {r["node"]: r for r in summary if r["case"] == case and r["flux"] == flux}


def test_bounds_bracket_the_peaks(summary: list[Row], run_dir: Path) -> None:
    """No B1 ERROR; on_facility operating: cold bound <= peaks <= hot bound on every node."""
    findings = (run_dir / "findings.md").read_text(encoding="utf-8")
    assert "| B1 | ERROR |" not in findings
    tol = float(_json(CONFIGS / "checks.json")["bound_tol_k"])
    hot_case = next(c for c in _cases() if c["id"] == "of_imaging_hot")
    cold_case = next(c for c in _cases() if c["id"] == "of_idle_cold")
    hot_bound = _by_node(summary, "of_hot_bound", str(hot_case["flux"]))
    cold_bound = _by_node(summary, "of_cold_bound_idle", str(cold_case["flux"]))
    peak_hot = _by_node(summary, "of_imaging_hot", str(hot_case["flux"]))
    peak_cold = _by_node(summary, "of_idle_cold", str(cold_case["flux"]))
    assert set(peak_hot) == set(hot_bound) == set(cold_bound) == set(peak_cold)
    for node, row in peak_hot.items():
        cold_c, hot_c = float(cold_bound[node]["t_min_c"]), float(hot_bound[node]["t_max_c"])
        low_c, high_c = float(peak_cold[node]["t_min_c"]), float(row["t_max_c"])
        assert cold_c <= low_c + tol and low_c <= high_c and high_c <= hot_c + tol, node
    for r in _rows(run_dir / "margins.csv"):
        if r["peak_min_c"] and r["peak_max_c"]:
            assert float(r["peak_min_c"]) <= float(r["peak_max_c"])


def test_settled_transients_and_energy(summary: list[Row], run_dir: Path) -> None:
    """Every until_settled transient settled; every row balances within the E1 limit."""
    results = {r["id"]: r for r in _json(run_dir / "run.json")["case_results"]}
    settled = [c["id"] for c in _cases() if "until_settled" in c]
    assert settled
    for case in settled:
        assert results[case]["stopped"] == "settled"
        rows = [r for r in summary if r["case"] == case]
        assert rows and all(r["settle_orbit"] for r in rows)
    limit = float(_json(CONFIGS / "checks.json")["energy_imbalance_max"])
    assert max(abs(float(r["energy_imbalance"])) for r in summary) <= limit


def test_plot_redraws_the_charts(run_dir: Path) -> None:
    """plot draws the same set of charts again from the tables."""
    charts = sorted(run_dir.rglob("*.png"))
    for path in charts:
        path.unlink()
    done = _thermal(["plot", str(run_dir)])
    assert done.returncode == 0, done.stdout + done.stderr
    assert sorted(run_dir.rglob("*.png")) == charts


def test_heatflow_bound_balance(cheap_configs: Path, tmp_path: Path) -> None:
    """heatflow of a cold bound writes its page; every payload node balances."""
    args = ["heatflow", _rel(GRAPH), _rel(CASES), "--case", "of_cold_bound_off"]
    args += ["--flux", "low_olr", *_common(cheap_configs, tmp_path)]
    done = _thermal(args)
    assert done.returncode == 0, done.stdout + done.stderr
    folder = tmp_path / "baseline" / "baseline" / "cases" / "of_cold_bound_off"
    assert _files(folder) == {"flows_low_olr.csv", "heatflow_low_olr.html"}
    resolved = _json(tmp_path / "baseline" / "on_facility" / "resolved" / "stowed.json")
    payload = [n["id"] for n in resolved["nodes"] if n["origin"] == "payload"]
    rows = _rows(folder / "flows_low_olr.csv")
    for node in payload:
        terms: list[float] = []
        for r in rows:
            value = float(r["mean_w"])
            if (r["kind"] == "power" or r["kind"].startswith("env_")) and r["a"] == node:
                terms.append(value)
            elif r["kind"] in ("conductor", "radiation"):
                terms += [-value] * (r["a"] == node) + [value] * (r["b"] == node)
        gross = sum(abs(t) for t in terms) / 2.0
        assert abs(sum(terms)) <= 1e-3 * gross, (node, sum(terms), gross)


def test_diff_names_the_edited_record(cheap_configs: Path, run_out: Path, tmp_path: Path) -> None:
    """diff against a copy with one edited mass names that record."""
    text = GRAPH.read_text(encoding="utf-8")
    old = '{"what": "camera", "material": "electronics", "mass_kg": 0.065,'
    assert text.count(old) == 1 and text.count('"name": "baseline",') == 1
    text = text.replace(old, old.replace("0.065", "0.08"))
    edited = tmp_path / "edited.json"
    edited.write_text(text.replace('"name": "baseline",', '"name": "edited",'), "utf-8")
    args = ["diff", _rel(GRAPH), str(edited), _rel(CASES), *_common(cheap_configs, run_out)]
    done = _thermal(args)
    assert done.returncode == 0, done.stdout + done.stderr
    report = (run_out / "edited" / "diff_against_baseline.md").read_text(encoding="utf-8")
    assert "- CHANGED `vis_camera/camera`" in report
    assert "`mass_kg`: 0.065 -> 0.08" in report


@pytest.mark.parametrize("option", REMOVED_OPTIONS, ids=lambda o: o[0])
def test_removed_run_options_are_rejected(option: list[str]) -> None:
    """run refuses the options of the old tool with an argparse error."""
    done = _thermal(["run", _rel(GRAPH), _rel(CASES), *option])
    assert done.returncode == 2
    assert "error: unrecognized arguments" in done.stderr


def test_heatflow_coating_is_rejected() -> None:
    """heatflow refuses --coating with an argparse error."""
    done = _thermal(["heatflow", _rel(GRAPH), _rel(CASES), "--case", "x", "--coating", "x"])
    assert done.returncode == 2
    assert "error: unrecognized arguments" in done.stderr
