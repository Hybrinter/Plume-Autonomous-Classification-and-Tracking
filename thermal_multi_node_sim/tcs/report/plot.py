"""Draw every chart of a run folder from its tables and its input copies (spec 5.5, 6).

``draw_run`` is the ``plot`` command, and the run calls it after it has written the
tables. Nothing here solves or traces.

Run folder read (``runs/<graph>/<cases>/``)::

    run.json                       ``graph.name`` and ``cases.name`` only (may be absent)
    input/graph.json               labels and limits of the nodes (may be absent)
    input/study.json               schedules (mode bar) and guideline (may be absent)
    input/cases.json               case titles and order (may be absent)
    input/environments/*.json      labels of the environment nodes (may be absent)
    input/configs/transient.json   ``settle_tol_k`` (may be absent)
    summary.csv  margins.csv       required
    cases/<case id>/history.csv    chart (b)
    cases/<case id>/peaks.csv      chart (c)

Written: ``charts/margins_<environment>.png`` per environment of ``margins.csv`` and, per
case folder, ``charts/history.png`` and ``charts/peaks.png`` when the table exists.

Non-obvious behaviour:
    - Before drawing, the chart files of these names are deleted (every
      ``margins_*.png`` of the run, ``history.png`` and ``peaks.png`` of every case), so
      a chart whose table is gone does not stay behind.
    - Names in titles: ``graph.name`` and ``cases.name`` of ``run.json``, else the names
      of the two folders. An input copy that is absent leaves its part to the ids; an
      input copy that is present but does not load raises ValueError, as does a run
      folder without ``summary.csv`` or ``margins.csv``.
    - The graph and case-file copies are named ``graph.json`` and ``cases.json``, not
      after their ``name``; they are loaded under the name they hold so that the
      file-name rule S9 does not reject them.
    - The settle tolerance is read with the whole configuration copy
      (``load_configs``); it is None when ``transient.json`` is absent.
    - Case folders are drawn in case-file order, then any other folder by name.
    - A chart with no node to draw (no node with a limit, without ``all_nodes``) is not
      written.
    - Each figure is built, saved and dropped before the next one, so memory stays flat.

Functions: run_names, load_run_view, case_folders, draw_run.

Satisfies: spec 5.5 ``plot``, 6 charts (thermal tool redesign).
"""

from pathlib import Path

from ..inputs.case_schema import CaseFile
from ..inputs.graph_schema import Graph
from ..inputs.load import cases_from_text, graph_from_text, load_environment, load_study
from ..inputs.load_config import load_configs
from ..inputs.load_json import parse_json
from ..inputs.study_schema import Study
from .chart_common import RunView
from .chart_margins import margins_chart_name, margins_figure
from .chart_orbit import HISTORY_CHART, orbit_figure
from .chart_settle import PEAKS_CHART, settle_figure
from .style import save_figure
from .tables import (
    CASES_DIR,
    case_charts_dir,
    history_path,
    input_dir,
    margins_path,
    peaks_path,
    read_history,
    read_margins,
    read_peaks,
    read_summary,
    run_charts_dir,
    summary_path,
)


def _name_in(text: str, key: str | None) -> str | None:
    """``name`` of a JSON object, or of its member ``key``; None when absent.

    Inputs: text (str): JSON text; key (str | None). Outputs: str | None.
    """
    raw, error = parse_json(text)
    if error is not None or not isinstance(raw, dict):
        return None
    if key is not None:
        raw = raw.get(key)
        if not isinstance(raw, dict):
            return None
    name = raw.get("name")
    return name if isinstance(name, str) and name else None


def run_names(run_dir: Path) -> tuple[str, str]:
    """Names of the graph and of the case file of a run folder.

    Inputs: run_dir (Path): ``runs/<graph>/<cases>``.
    Outputs: (graph name, case-file name): from ``run.json``, else the folder names.
    """
    graph, cases = None, None
    record = run_dir / "run.json"
    if record.is_file():
        text = record.read_text(encoding="utf-8")
        graph, cases = _name_in(text, "graph"), _name_in(text, "cases")
    return (graph or run_dir.parent.name, cases or run_dir.name)


def _copy_text(path: Path) -> tuple[str, str] | None:
    """Text of a renamed input copy and the file name it is loaded under.

    Inputs: path (Path). Outputs: (text, ``<name>.json``) with the ``name`` the file
        holds (else its own name), or None when the file is absent.
    """
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    return text, f"{_name_in(text, None) or path.stem}.json"


def _not_loaded(path: Path) -> ValueError:
    """Error for an input copy that is present but does not load. Outputs: ValueError."""
    return ValueError(f"the input copy '{path}' does not load; run the cases again.")


def _graph(folder: Path) -> Graph | None:
    """Graph copy, None when absent; ValueError when it does not load."""
    path = folder / "graph.json"
    found = _copy_text(path)
    if found is None:
        return None
    graph = graph_from_text(*found).value
    if graph is None:
        raise _not_loaded(path)
    return graph


def _cases(folder: Path) -> CaseFile | None:
    """Case-file copy, None when absent; ValueError when it does not load."""
    path = folder / "cases.json"
    found = _copy_text(path)
    if found is None:
        return None
    cases = cases_from_text(*found).value
    if cases is None:
        raise _not_loaded(path)
    return cases


def _study(folder: Path) -> Study | None:
    """Study copy, None when absent; ValueError when it does not load."""
    path = folder / "study.json"
    if not path.is_file():
        return None
    study = load_study(path).value
    if study is None:
        raise _not_loaded(path)
    return study


def _env_labels(folder: Path) -> dict[str, str]:
    """Labels of the environment nodes of every environment copy, by node id."""
    labels: dict[str, str] = {}
    for path in sorted((folder / "environments").glob("*.json")):
        env = load_environment(path).value
        if env is None:
            raise _not_loaded(path)
        for node in env.nodes:
            if node.label is not None:
                labels.setdefault(node.id, node.label)
    return labels


def _settle_tol_k(folder: Path) -> float | None:
    """``settle_tol_k`` of the configuration copy, None without ``transient.json``."""
    configs_dir = folder / "configs"
    if not (configs_dir / "transient.json").is_file():
        return None
    configs = load_configs(configs_dir).value
    if configs is None:
        raise ValueError(f"the configuration copy '{configs_dir}' does not load.")
    return configs.transient.settle_tol_k


def load_run_view(run_dir: Path, all_nodes: bool) -> RunView:
    """Read what the charts need besides the case tables.

    Inputs: run_dir (Path): ``runs/<graph>/<cases>``; all_nodes (bool): every node a
        panel. Outputs: RunView.
    Notes: raises ValueError when ``summary.csv`` or ``margins.csv`` is absent, or when
    an input copy is present but does not load.
    """
    for table in (summary_path(run_dir), margins_path(run_dir)):
        if not table.is_file():
            raise ValueError(
                f"'{run_dir}' holds no '{table.name}'; it is not a run folder, or its run "
                "did not finish. Run the cases first."
            )
    folder = input_dir(run_dir)
    graph_name, cases_name = run_names(run_dir)
    cases = _cases(folder)
    titles = {} if cases is None else {case.id: case.title for case in cases.cases}
    return RunView(
        graph_name=graph_name,
        cases_name=cases_name,
        graph=_graph(folder),
        study=_study(folder),
        env_labels=_env_labels(folder),
        case_titles=titles,
        case_order=tuple(titles),
        settle_tol_k=_settle_tol_k(folder),
        summary=tuple(read_summary(summary_path(run_dir))),
        all_nodes=all_nodes,
    )


def case_folders(run_dir: Path, order: tuple[str, ...]) -> list[Path]:
    """Case folders of a run: case-file order first, then any other by name.

    Inputs: run_dir (Path); order (tuple[str, ...]): case ids. Outputs: list[Path].
    """
    root = run_dir / CASES_DIR
    if not root.is_dir():
        return []
    present = {path.name: path for path in root.iterdir() if path.is_dir()}
    out = [present[case] for case in order if case in present]
    out += [present[name] for name in sorted(present) if name not in order]
    return out


def _remove_old(run_dir: Path, folders: list[Path]) -> None:
    """Delete the chart files ``draw_run`` writes (see the module docstring)."""
    charts = run_charts_dir(run_dir)
    if charts.is_dir():
        for old in sorted(charts.glob("margins_*.png")):
            old.unlink()
    for folder in folders:
        for name in (HISTORY_CHART, PEAKS_CHART):
            (case_charts_dir(folder) / name).unlink(missing_ok=True)


def draw_run(run_dir: Path, all_nodes: bool) -> list[Path]:
    """Redraw every chart of a run folder (the ``plot`` command).

    Inputs: run_dir (Path): ``runs/<graph>/<cases>``; all_nodes (bool): every node a
        panel. Outputs: list[Path] of the files written, in drawing order.
    Notes: raises ValueError as ``load_run_view`` does.
    """
    view = load_run_view(run_dir, all_nodes)
    margins = read_margins(margins_path(run_dir))
    folders = case_folders(run_dir, view.case_order)
    _remove_old(run_dir, folders)
    written: list[Path] = []
    for environment in dict.fromkeys(row.environment for row in margins):
        fig = margins_figure(view, environment, margins)
        if fig is not None:
            path = run_charts_dir(run_dir) / margins_chart_name(environment)
            written.append(save_figure(fig, path))
    for folder in folders:
        history = history_path(folder)
        fig = None
        if history.is_file():
            fig = orbit_figure(view, folder.name, read_history(history))
        if fig is not None:
            written.append(save_figure(fig, case_charts_dir(folder) / HISTORY_CHART))
        peaks = peaks_path(folder)
        fig = None
        if peaks.is_file():
            fig = settle_figure(view, folder.name, read_peaks(peaks))
        if fig is not None:
            written.append(save_figure(fig, case_charts_dir(folder) / PEAKS_CHART))
    return written
