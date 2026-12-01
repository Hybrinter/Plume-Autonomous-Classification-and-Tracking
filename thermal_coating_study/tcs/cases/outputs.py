"""Files of one environment and coating life after solving: case tables, histories, state
files and the flow tables of the environment's ``heatflow`` entries (spec 5.7, 5.11 (d),
5.12; notes R25, R32).

Under ``<run>/<environment>/<life>/``:
    - ``tables/<case>.csv`` for every case that ran (header only when no point solved),
      in environment-file order;
    - ``tables/<case>__<point>_history.csv`` and ``states/<case>__<point>.json`` for every
      time-chart point of a repeating-orbit case and for every transient (point ``run``);
    - ``tables/flows_<case>__<point>.csv`` and ``states/<case>__<point>.json`` for every
      ``heatflow`` entry whose case ran (CSV only; the heat-flow page is a later step).

Functions: write_life, heatflow_points.

Satisfies: spec 5.7 state files, 5.11 (d) table, 5.12, notes R25, R32.
"""

from pathlib import Path

from ..report.tables import (
    FlowRow,
    case_table_path,
    flows_path,
    history_path,
    write_case_table,
    write_flows,
    write_history,
)
from ..resolve.exchange import Life
from ..types import ZERO_C_K
from .flows import point_flows
from .points import CasePoint
from .results import PointSolution, end_label, final_temps, history_of
from .runner import CaseState, EnvRun, life_word, resolve_ref
from .state import StateFile, state_path, write_state


def _state(er: EnvRun, state: CaseState, point: str, life: str, graph_sha: str) -> StateFile | None:
    """State file of one point (every coating). Outputs: StateFile | None (nothing solved)."""
    temps: dict[str, dict[str, float]] = {}
    label = ""
    for coating in er.setup.study.coatings:
        sol = state.sols.get((point, coating.id))
        if sol is None or sol.error is not None or not sol.branches:
            continue
        end = final_temps(sol)
        temps[coating.id] = {er.asm.names[i]: float(end[i]) - ZERO_C_K for i in er.asm.outputs}
        label = end_label(sol, state.case.kind)
    if not temps:
        return None
    setup = er.setup
    return StateFile(
        setup.graph.name, graph_sha, setup.env.name, life, state.case.id, point, label, temps
    )


def _sols(er: EnvRun, state: CaseState, point: str) -> list[PointSolution]:
    """Solutions of one point in study order. Outputs: list[PointSolution]."""
    out: list[PointSolution] = []
    for coating in er.setup.study.coatings:
        sol = state.sols.get((point, coating.id))
        if sol is not None:
            out.append(sol)
    return out


def heatflow_points(er: EnvRun, word: str) -> list[tuple[CaseState, CasePoint]]:
    """The points of the environment's ``heatflow`` entries in one life (solved cases).

    Inputs: er; word (life). Outputs: list of (case state, point), duplicates kept once.
    """
    out: list[tuple[CaseState, CasePoint]] = []
    seen: set[tuple[str, str]] = set()
    for i, ref in enumerate(er.setup.env.heatflow):
        state = er.cases.get((word, ref.case))
        if state is None or not state.ran:
            continue
        point = resolve_ref(er, word, ref, f"{er.setup.env.source}:heatflow[{i}]")
        if point is not None and (ref.case, point.name) not in seen:
            seen.add((ref.case, point.name))
            out.append((state, point))
    return out


def write_life(er: EnvRun, life: Life, life_path: Path, graph_sha: str) -> list[Path]:
    """Write every table, history, state and flow file of one environment and life.

    Inputs: er (solved); life; life_path (``<run>/<env>/<life>``); graph_sha (str).
    Outputs: list[Path] of the files written.
    """
    word = life_word(life)
    written: list[Path] = []
    names = er.asm.names
    states: dict[tuple[str, str], CaseState] = {}
    for case in er.setup.env.cases:
        state = er.cases.get((word, case.id))
        if state is None or not state.ran:
            continue
        path = case_table_path(life_path, case.id)
        write_case_table(path, state.rows)
        written.append(path)
        for chart in state.chart_points:
            states[(case.id, chart)] = state
            history = history_of(names, er.asm.outputs, _sols(er, state, chart))
            if history is not None:
                path = history_path(life_path, case.id, chart)
                write_history(path, history)
                written.append(path)
    for hf_state, hf_point in heatflow_points(er, word):
        states[(hf_state.case.id, hf_point.name)] = hf_state
        rows: list[FlowRow] = []
        for coating in er.setup.study.coatings:
            sol = hf_state.sols.get((hf_point.name, coating.id))
            if sol is not None:
                rows += point_flows(er.asm, sol, coating, life)
        path = flows_path(life_path, hf_state.case.id, hf_point.name)
        write_flows(path, rows)
        written.append(path)
    for (case_id, name), owner in states.items():
        content = _state(er, owner, name, word, graph_sha)
        if content is not None:
            path = state_path(life_path, case_id, name)
            write_state(path, content)
            written.append(path)
    return written
