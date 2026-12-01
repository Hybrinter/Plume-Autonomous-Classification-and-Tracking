"""End-to-end checks of the installed example (spec 5.15, row "End to end").

The commands run as the user runs them (``thermal.py`` in a subprocess). To stay cheap,
``check`` and ``run`` use a temporary copy of ``study.json`` with 5,000 rays per surface
and 300 visibility directions, ``--no-cache`` (nothing is written to ``.cache/``) and a
temporary ``--out`` folder. Only results that do not depend on Monte Carlo noise are
compared with fixed values.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tcs.cases.assemble import output_nodes
from tcs.inputs.fmt import format_text
from tcs.inputs.load import load_environment, load_graph, load_study
from tcs.types import Severity

ROOT = Path(__file__).resolve().parents[1]
THERMAL = ROOT / "thermal.py"
GRAPH = ROOT / "graphs" / "baseline.json"
STUDY = ROOT / "study.json"
ENVIRONMENTS = tuple(
    ROOT / "environments" / f"{n}.json" for n in ("on_facility", "transfer", "worksite")
)
POSES = {"on_facility": ("operating", "stowed"), "transfer": ("stowed",), "worksite": ("stowed",)}
E_RULES = ("E1", "E2", "E3", "E4")
RUN_FILES = (
    "run.json",
    "validation.md",
    "view.html",
    "summary.csv",
    "input/baseline.json",
    "input/study.json",
    "input/environments/on_facility.json",
    "on_facility/resolved/operating.json",
    "on_facility/resolved/operating.view_factors.csv",
    "on_facility/bol/tables/steady_cold.csv",
    "on_facility/bol/tables/cold.csv",
)
LIFE_PATTERNS = (
    "tables/*_history.csv",
    "tables/flows_*.csv",
    "states/*.json",
    "charts/*.png",
    "heatflow/*.html",
)


def _thermal(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run thermal.py with arguments and return the finished process."""
    return subprocess.run(
        [sys.executable, str(THERMAL), *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
        timeout=600,
    )


def _error_rules(validation_md: Path) -> list[str]:
    """Return the rule ids of the rows of the ERROR table of a validation.md."""
    text = validation_md.read_text(encoding="utf-8")
    section = text.split("### ERROR", 1)[1].split("### WARN", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    return [row.split("|")[1].strip() for row in rows if row.split("|")[1].strip() != "Rule"]


def _node_net(flows_csv: Path) -> dict[str, dict[str, tuple[float, int]]]:
    """Mean power, environment rows and link flows into each node, and the row count."""
    net: dict[str, dict[str, tuple[float, int]]] = {}
    with flows_csv.open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            if r["kind"] == "surface_net_to_space":
                continue
            d = net.setdefault(r["coating"], {})
            mean = float(r["mean_w"])
            ends = ((r["a"], mean),) if not r["b"] else ((r["a"], -mean), (r["b"], mean))
            for node, value in ends:
                total, count = d.get(node, (0.0, 0))
                d[node] = (total + value, count + 1)
    return net


@pytest.fixture(scope="module")
def cheap_study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of study.json with few rays and few visibility directions."""
    data = json.loads(STUDY.read_text(encoding="utf-8"))
    data["numerics"]["rays_per_surface"] = 5000
    data["numerics"]["visibility_directions"] = 300
    path = tmp_path_factory.mktemp("study") / "study.json"
    path.write_text(format_text(json.dumps(data)), encoding="utf-8", newline="\n")
    return path


def test_installed_example_loads_without_error() -> None:
    """The graph, the study and every environment load with no ERROR finding."""
    loaded = [load_graph(GRAPH), load_study(STUDY), *(load_environment(p) for p in ENVIRONMENTS)]
    for item in loaded:
        assert item.value is not None
        assert [f for f in item.findings if f.severity is Severity.ERROR] == []


@pytest.mark.parametrize("path", [GRAPH, STUDY, *ENVIRONMENTS], ids=lambda p: p.name)
def test_fmt_check_passes(path: Path) -> None:
    """fmt --check finds every installed file canonical."""
    done = _thermal(["fmt", str(path), "--check"])
    assert done.returncode == 0, done.stdout + done.stderr


def test_check_counts_and_totals(cheap_study: Path, tmp_path: Path) -> None:
    """check gives no ERROR and the example's counts, totals and closed bookkeeping."""
    args = ["--study", str(cheap_study), "--out", str(tmp_path), "--no-cache"]
    done = _thermal(["check", str(GRAPH), *args])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "0 ERROR" in done.stdout.splitlines()[0]
    run_dir = tmp_path / "baseline"
    assert _error_rules(run_dir / "validation.md") == []
    graph_conductors = {
        c["id"] for c in json.loads(GRAPH.read_text(encoding="utf-8"))["conductors"]
    }
    for env, poses in POSES.items():
        for pose in poses:
            resolved = json.loads((run_dir / env / "resolved" / f"{pose}.json").read_text())
            assert (run_dir / env / "resolved" / f"{pose}.view_factors.csv").is_file()
            payload_nodes = [n for n in resolved["nodes"] if n["origin"] == "payload"]
            payload_surfaces = [s for s in resolved["surfaces"] if s["origin"] == "payload"]
            assert len(payload_nodes) == 16
            assert len(payload_surfaces) == 38
            assert graph_conductors <= {c["id"] for c in resolved["conductors"]}
            assert len(graph_conductors) == 20
            totals = resolved["totals"]
            assert totals["mass_kg"] == pytest.approx(6.1, abs=1e-9)
            assert totals["c_j_per_k"] == pytest.approx(4856.34, abs=0.01)
            assert totals["power_w"]["imaging"] == pytest.approx(50.0, abs=1e-6)
            checks = resolved["checks"]
            assert checks["row_sum_error"] < 1e-9
            assert checks["bookkeeping_error"] < 1e-9


def test_quick_partial_run_writes_every_file(cheap_study: Path, tmp_path: Path) -> None:
    """A quick run writes every file, has no E1-E4 ERROR, and steady node balances close."""
    args = ["--quick", "--only", "steady_cold,cold,steady_hot", "--env", "on_facility"]
    args += ["--life", "bol"]
    args += ["--study", str(cheap_study), "--out", str(tmp_path), "--no-cache"]
    done = _thermal(["run", str(GRAPH), *args])
    assert done.returncode == 0, done.stdout + done.stderr
    folders = sorted(tmp_path.glob("baseline__*"))
    assert len(folders) == 1
    run_dir = folders[0]
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["quick"] is True
    assert record["findings"]["ERROR"] == 0
    assert not set(_error_rules(run_dir / "validation.md")) & set(E_RULES)
    for name in RUN_FILES:
        assert (run_dir / name).is_file(), name
    life = run_dir / "on_facility" / "bol"
    for pattern in LIFE_PATTERNS:
        assert list(life.glob(pattern)), pattern
    resolved = json.loads((run_dir / "on_facility" / "resolved" / "operating.json").read_text())
    assert resolved["checks"]["bookkeeping_error"] < 1e-9
    for table in ("steady_cold.csv", "cold.csv"):
        with (life / "tables" / table).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert max(abs(float(r["energy_imbalance"])) for r in rows) <= 1e-3
        temps_k = [float(r[k]) + 273.15 for r in rows for k in ("t_min_c", "t_max_c")]
        assert 3.0 <= min(temps_k) and max(temps_k) <= 1000.0
    graph, env = load_graph(GRAPH).value, load_environment(ENVIRONMENTS[0]).value
    assert graph is not None and env is not None
    diffusion = output_nodes(graph, env)
    (steady,) = sorted((life / "tables").glob("flows_steady_hot__*.csv"))
    for coating, net in _node_net(steady).items():
        for node in diffusion:
            total, count = net.get(node, (0.0, 0))  # 6-decimal cells: 5e-7 W rounding each
            assert abs(total) < 1e-6 + 5e-7 * count, (coating, node, total)
