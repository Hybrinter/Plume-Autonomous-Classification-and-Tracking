"""Shared fixtures for the report tests: a small synthetic run folder.

The folder holds exact copies of the installed example inputs under ``input/`` and
synthetic but plausible tables, written with the table writers, for a few cases of
``on_facility`` (life ``eol``) and ``transfer`` (life ``bol``). ``EXPECTED_CHARTS`` lists
the charts ``draw_run`` must write for it.
"""

import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
from tcs.inputs.env_schema import CaseKind
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import load_graph, load_study
from tcs.report.limits import ApplicableLimits, applicable_limits, is_off_schedule, margins
from tcs.report.plot import RunInputs, load_run_inputs
from tcs.report.tables import (
    CaseRow,
    History,
    HistoryRow,
    case_table_path,
    history_path,
    life_dir,
    point_name,
    write_case_table,
    write_history,
)
from tcs.types import k_to_c

ROOT = Path(__file__).resolve().parents[2]
PERIOD_S = 5554.0
GRAPH: Graph = load_graph(ROOT / "graphs" / "baseline.json").value  # type: ignore[assignment]
COATINGS = tuple(c.id for c in load_study(ROOT / "study.json").value.coatings)  # type: ignore[union-attr]
PAYLOAD_NODES = tuple(node.id for node in GRAPH.nodes)
LIMIT_NODES = tuple(n.id for n in GRAPH.nodes if n.limits is not None)

Point = tuple[int | None, float | None, float | None]

EXPECTED_CHARTS: dict[str, set[str]] = {
    "on_facility/eol": {
        "time_hot__beta+0.png",
        "time_hot__beta+45.png",
        "time_off_operating__beta-75.png",
        "time_power_loss__run.png",
        "time_power_on__run.png",
        "sweep_steady_cold.png",
        "sweep_steady_hot__beta-75.png",
        "sweep_steady_hot__beta+0.png",
        "sweep_hot.png",
        "sweep_off_operating.png",
        "bars_powered.png",
        "bars_power_removed.png",
        "bars_steady.png",
    },
    "transfer/bol": {
        "sweep_steady_cold.png",
        "orientations_steady_cold.png",
        "time_orbit_cold__att07_beta-45.png",
        "bars_steady.png",
        "bars_orbit.png",
    },
}


def _base(case: str, coating_index: int, node_index: int, point: Point) -> float:
    """Synthetic mean temperature of one coating, node and point, deg C."""
    hot = 25.0 if "hot" in case or case == "power_on" else -15.0
    orient, beta, duty = point
    value = hot - 3.0 * coating_index + 0.7 * node_index + 0.05 * (beta or 0.0)
    return value + 20.0 * (duty or 0.0) + 0.4 * (orient or 0)


def case_rows(
    env: str, life: str, case: str, kind: CaseKind, schedule: str, points: Sequence[Point],
    nodes: Sequence[str],
) -> list[CaseRow]:  # fmt: skip
    """Synthetic rows of one case table."""
    limits = {node.id: node.limits for node in GRAPH.nodes}
    rows: list[CaseRow] = []
    for c_index, coating in enumerate(COATINGS):
        for point in points:
            name = "run" if kind is CaseKind.TRANSIENT else point_name(*point)
            for n_index, node in enumerate(nodes):
                base = round(_base(case, c_index, n_index, point), 3)
                if kind is CaseKind.STEADY_SWEEP:
                    t_min = t_max = t_mean = base
                    steady: float | None = base
                    rate = None
                elif kind is CaseKind.CYCLIC_SWEEP:
                    t_min, t_max, t_mean, steady, rate = (
                        base - 8.0,
                        base + 8.0,
                        base - 0.3,
                        base,
                        0.4,
                    )
                else:
                    t_min, t_max, t_mean, steady, rate = base - 30.0, base, base - 12.0, None, 0.25
                applied = applicable_limits(limits.get(node), is_off_schedule(schedule))
                cold = None if applied.cold is None else round(k_to_c(applied.cold), 3)
                hot = None if applied.hot is None else round(k_to_c(applied.hot), 3)
                m_cold, m_hot = margins(t_min, t_max, ApplicableLimits(cold, hot))
                rows.append(
                    CaseRow(
                        env, life, case, kind, schedule, coating, name, point[0], point[1],
                        point[2], point[2], 0, node, round(t_min, 3), round(t_max, 3),
                        round(t_mean, 3), steady, rate, cold, hot,
                        None if m_cold is None else round(m_cold, 3),
                        None if m_hot is None else round(m_hot, 3),
                        kind is not CaseKind.TRANSIENT, 0.001, 1e-9, 1.25, 2.5,
                    )
                )  # fmt: skip
    return rows


def orbit_history(
    case: str, point: Point, nodes: Sequence[str], on_mode: str, off_mode: str
) -> History:
    """Synthetic one-orbit history: noon at t = 0, eclipse around t = P/2."""
    rows: list[HistoryRow] = []
    for c_index, coating in enumerate(COATINGS):
        for step in range(93):
            t = step * 60.0
            phase = 2.0 * math.pi * t / PERIOD_S
            sunlit = math.cos(phase) > -0.6
            mode = on_mode if (t < 0.25 * PERIOD_S or t > 0.75 * PERIOD_S) and sunlit else off_mode
            temps = tuple(
                round(_base(case, c_index, n, point) + 8.0 * math.cos(phase), 3)
                for n in range(len(nodes))
            )
            rows.append(HistoryRow(coating, t, sunlit, mode, temps))
    return History(tuple(nodes), tuple(rows))


def transient_history(case: str, nodes: Sequence[str], mode: str) -> History:
    """Synthetic 72 h history: exponential approach, 30 min steps."""
    rows: list[HistoryRow] = []
    for c_index, coating in enumerate(COATINGS):
        for step in range(145):
            t = step * 1800.0
            drop = 30.0 * (1.0 - math.exp(-t / 72000.0))
            temps = tuple(
                round(_base(case, c_index, n, (None, None, None)) - drop, 3)
                for n in range(len(nodes))
            )
            rows.append(HistoryRow(coating, t, True, mode, temps))
    return History(tuple(nodes), tuple(rows))


def _grid(
    orients: Sequence[int | None], betas: Sequence[float], duties: Sequence[float | None]
) -> list[Point]:
    """Grid points in the order orientation, beta, duty."""
    return [(o, b, d) for o in orients for b in betas for d in duties]


def build_run(run_dir: Path, quick: bool) -> None:
    """Write the synthetic run folder."""
    (run_dir / "input" / "environments").mkdir(parents=True)
    shutil.copyfile(ROOT / "graphs" / "baseline.json", run_dir / "input" / "graph.json")
    shutil.copyfile(ROOT / "study.json", run_dir / "input" / "study.json")
    for name in ("on_facility", "transfer", "worksite"):
        src = ROOT / "environments" / f"{name}.json"
        shutil.copyfile(src, run_dir / "input" / "environments" / f"{name}.json")
    (run_dir / "run.json").write_text(json.dumps({"quick": quick}), encoding="utf-8")
    on = life_dir(run_dir, "on_facility", "eol")
    nodes = PAYLOAD_NODES
    cyc, std, tra = CaseKind.CYCLIC_SWEEP, CaseKind.STEADY_SWEEP, CaseKind.TRANSIENT
    tables = {
        "steady_cold": (std, "idle", _grid([None], [-75.0, 0.0, 75.0], [None])),
        "steady_hot": (std, "imaging", _grid([None], [-75.0, 0.0], [0.0, 0.5, 1.0])),
        "hot": (cyc, "imaging", _grid([None], [-75.0, 0.0, 45.0], [None])),
        "off_operating": (cyc, "off", _grid([None], [-75.0, 0.0, 75.0], [None])),
        "power_loss": (tra, "off", [(None, -75.0, None)]),
        "power_on": (tra, "heater", [(None, -75.0, None)]),
    }
    for case, (kind, schedule, points) in tables.items():
        rows = case_rows("on_facility", "eol", case, kind, schedule, points, nodes)
        write_case_table(case_table_path(on, case), rows)
    for case, point, on_mode, off_mode in (
        ("hot", (None, 0.0, None), "imaging", "idle"),
        ("hot", (None, 45.0, None), "imaging", "idle"),
        ("off_operating", (None, -75.0, None), "off", "off"),
    ):
        history = orbit_history(case, point, nodes, on_mode, off_mode)
        write_history(history_path(on, case, point_name(*point)), history)
    write_history(
        history_path(on, "power_loss", "run"), transient_history("power_loss", nodes, "off")
    )
    write_history(
        history_path(on, "power_on", "run"), transient_history("power_on", nodes, "heater")
    )
    tr = life_dir(run_dir, "transfer", "bol")
    tr_nodes = (*PAYLOAD_NODES, "tray")
    points = _grid(list(range(24)), [-45.0, 0.0, 45.0], [None])
    rows = case_rows("transfer", "bol", "steady_cold", std, "off", points, tr_nodes)
    write_case_table(case_table_path(tr, "steady_cold"), rows)
    orbit_point: Point = (7, -45.0, None)
    rows = case_rows("transfer", "bol", "orbit_cold", cyc, "off", [orbit_point], tr_nodes)
    write_case_table(case_table_path(tr, "orbit_cold"), rows)
    history = orbit_history("orbit_cold", orbit_point, tr_nodes, "off", "off")
    write_history(history_path(tr, "orbit_cold", point_name(*orbit_point)), history)


@pytest.fixture(scope="session")
def run_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic run folder, written once; tests must not write into it."""
    run_dir = tmp_path_factory.mktemp("runs") / "baseline"
    build_run(run_dir, quick=False)
    return run_dir


@pytest.fixture(scope="session")
def run_inputs(run_template: Path) -> RunInputs:
    """Input copies of the synthetic run folder."""
    return load_run_inputs(run_template)


@pytest.fixture
def run_dir(run_template: Path, tmp_path: Path) -> Path:
    """A private copy of the synthetic run folder that a test may write into."""
    target = tmp_path / "baseline"
    shutil.copytree(run_template, target)
    return target


@pytest.fixture
def expected_charts() -> dict[str, set[str]]:
    """Chart file names draw_run must write, per environment/life folder."""
    return EXPECTED_CHARTS
