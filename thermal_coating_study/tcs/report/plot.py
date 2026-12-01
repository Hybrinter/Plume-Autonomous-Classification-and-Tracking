"""Draw every chart of a run folder from its tables and its input copies (spec 5.11, 5.13).

``draw_run`` is the ``plot`` command; ``draw_environment_life`` is what the case runner
calls right after solving one environment and coating life. Nothing here solves.

Run folder layout read (spec 5.12, notes R32)::

    runs/<graph>/run.json                       ``quick`` (absent file: not quick)
    runs/<graph>/input/graph.json               graph copy (else the one other *.json)
    runs/<graph>/input/study.json
    runs/<graph>/input/environments/<env>.json
    runs/<graph>/<env>/<life>/tables/*.csv      read with ``tables``
    runs/<graph>/<env>/<life>/charts/*.png      written here

Non-obvious behaviour:
    - Limits, colours, labels, case titles, ``time_charts``, ``bars`` and the guideline
      come from the input copies; every number from the tables.
    - Every existing ``*.png`` in a ``charts/`` folder is deleted before it is redrawn,
      so the folder holds exactly the charts of the current tables.
    - Charts per case, in environment-file order: (a) one per history file of the case
      (``tables.history_points``: a ``pick`` time chart is found from the file the
      solver wrote), (b) and (b2) per ``chart_sweep``; then (c) per ``bars`` entry. A
      case without a table gets no (b), (b2) or bars contribution.
    - An environment folder whose environment file is not among the input copies, and a
      life folder without ``tables/``, are skipped.
    - Each figure is built, saved and dropped before the next one, so memory stays flat.
    - Raises ValueError when an input copy is missing or does not load.

Satisfies: spec 5.11, 5.12, 5.13 ``plot``, notes R1, R32 (thermal tool redesign).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from ..inputs.env_schema import Case, Environment
from ..inputs.graph_schema import Graph
from ..inputs.load import load_environment, load_graph, load_study
from ..inputs.study_schema import Study
from .chart_bars import bars_chart_name, bars_figure
from .chart_common import ChartContext
from .chart_sweep import (
    has_orientation_chart,
    orientation_chart_name,
    orientation_figure,
    sweep_figure,
    sweep_targets,
)
from .chart_time import time_chart_name, time_figure
from .style import save_figure
from .table_rows import CaseRow
from .tables import (
    TABLES_DIR,
    case_table_path,
    history_path,
    history_points,
    read_case_table,
    read_history,
)

CHARTS_DIR = "charts"
INPUT_DIR = "input"


@dataclass(slots=True, frozen=True)
class RunInputs:
    """The input copies of a run folder.

    Inputs: graph (Graph); study (Study); environments (dict[str, Environment]): by
        name, in file-name order; quick (bool): from ``run.json``.
    """

    graph: Graph
    study: Study
    environments: dict[str, Environment]
    quick: bool


def _graph_copy(folder: Path) -> Path:
    """Path of the graph copy in ``input/`` (see module docstring)."""
    named = folder / "graph.json"
    if named.is_file():
        return named
    others = sorted(p for p in folder.glob("*.json") if p.name != "study.json")
    if len(others) != 1:
        raise ValueError(f"'{folder}' holds no single graph copy; run the graph again.")
    return others[0]


def read_quick(run_dir: Path) -> bool:
    """``quick`` of ``run.json``. Inputs: run_dir (Path). Outputs: bool; False when absent."""
    path = run_dir / "run.json"
    if not path.is_file():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    return isinstance(data, dict) and data.get("quick") is True


def load_run_inputs(run_dir: Path) -> RunInputs:
    """Load the input copies of a run folder.

    Inputs: run_dir (Path): ``runs/<graph>``. Outputs: RunInputs.
    Notes: findings of the loader other than a failed load are ignored here; they were
    reported when the run was made.
    """
    folder = run_dir / INPUT_DIR
    graph = load_graph(_graph_copy(folder)).value
    study = load_study(folder / "study.json").value
    if graph is None or study is None:
        raise ValueError(f"the input copies in '{folder}' do not load; run the graph again.")
    environments: dict[str, Environment] = {}
    for path in sorted((folder / "environments").glob("*.json")):
        env = load_environment(path).value
        if env is None:
            raise ValueError(f"the input copy '{path}' does not load; run the graph again.")
        environments[env.name] = env
    return RunInputs(graph, study, environments, read_quick(run_dir))


def chart_context(inputs: RunInputs, environment: str, life: str, all_nodes: bool) -> ChartContext:
    """Context of one environment and life. Inputs: inputs; environment, life (str);
    all_nodes (bool). Outputs: ChartContext."""
    env = inputs.environments[environment]
    return ChartContext(inputs.graph, inputs.study, env, life, inputs.quick, all_nodes)


def read_case_tables(life_path: Path, env: Environment) -> dict[str, list[CaseRow]]:
    """Case tables that exist, by case id, in environment-file order.

    Inputs: life_path (Path); env (Environment). Outputs: dict[str, list[CaseRow]].
    """
    out: dict[str, list[CaseRow]] = {}
    for case in env.cases:
        path = case_table_path(life_path, case.id)
        if path.is_file():
            out[case.id] = read_case_table(path)
    return out


def draw_case(ctx: ChartContext, case: Case, rows: list[CaseRow], life_path: Path) -> list[Path]:
    """Charts (a), (b) and (b2) of one case.

    Inputs: ctx (ChartContext); case (Case); rows (list[CaseRow]): its table, may be
        empty; life_path (Path). Outputs: list[Path] of the files written.
    """
    charts = life_path / CHARTS_DIR
    written: list[Path] = []
    for point in history_points(life_path, case.id):
        history = read_history(history_path(life_path, case.id, point))
        fig = time_figure(ctx, case, point, history, rows)
        written.append(save_figure(fig, charts / time_chart_name(case.id, point)))
    for name, beta in sweep_targets(case, rows):
        written.append(save_figure(sweep_figure(ctx, case, rows, beta), charts / name))
    if rows and has_orientation_chart(ctx, case):
        fig = orientation_figure(ctx, case, rows)
        written.append(save_figure(fig, charts / orientation_chart_name(case.id)))
    return written


def draw_environment_life(
    inputs: RunInputs, environment: str, life: str, life_path: Path, all_nodes: bool
) -> list[Path]:
    """Every chart of one environment and coating life.

    Inputs: inputs (RunInputs); environment, life (str); life_path (Path):
        ``runs/<graph>/<environment>/<life>``; all_nodes (bool).
    Outputs: list[Path] of the files written, in drawing order.
    """
    ctx = chart_context(inputs, environment, life, all_nodes)
    charts = life_path / CHARTS_DIR
    if charts.is_dir():
        for old in sorted(charts.glob("*.png")):
            old.unlink()
    tables = read_case_tables(life_path, ctx.environment)
    written: list[Path] = []
    for case in ctx.environment.cases:
        written += draw_case(ctx, case, tables.get(case.id, []), life_path)
    for spec in ctx.environment.bars:
        fig = bars_figure(ctx, spec, tables)
        if fig is not None:
            written.append(save_figure(fig, charts / bars_chart_name(spec.id)))
    return written


def draw_run(run_dir: Path, all_nodes: bool = False) -> list[Path]:
    """Redraw every chart of a run folder (the ``plot`` command).

    Inputs: run_dir (Path): ``runs/<graph>`` (also ``__quick`` / ``__steady`` /
        ``__partial``); all_nodes (bool): every node a panel.
    Outputs: list[Path] of the files written.
    """
    inputs = load_run_inputs(run_dir)
    written: list[Path] = []
    for environment in inputs.environments:
        env_dir = run_dir / environment
        if not env_dir.is_dir():
            continue
        for life_path in sorted(p for p in env_dir.iterdir() if (p / TABLES_DIR).is_dir()):
            written += draw_environment_life(
                inputs, environment, life_path.name, life_path, all_nodes
            )
    return written
