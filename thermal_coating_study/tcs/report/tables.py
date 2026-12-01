"""The result tables: file names, writers and readers (spec 5.12; notes R17, R18, R25, R32).

This module is the one place that writes or parses a result table. The case solvers
write with it and the charts read with it. It re-exports the row classes
(``table_rows``), the cell formatter (``table_cells.fmt_float``), the point names
(``table_points``) and ``summary_rows`` (``table_summary``), so callers import
everything from here.

Files, under ``runs/<graph>/`` (``life_dir`` = ``<environment>/<life>/``):
    ``summary.csv``                                  ``SummaryRow``
    ``<life_dir>/tables/<case>.csv``                 ``CaseRow``
    ``<life_dir>/tables/<case>__<point>_history.csv`` ``History`` / ``HistoryRow``
    ``<life_dir>/tables/flows_<case>__<point>.csv``  ``FlowRow``

Non-obvious behaviour:
    - Text is UTF-8 (ASCII in practice), ``\\n`` line ends on every platform, one header
      row, ``,`` separated, no quoting (a cell with ``,`` or a quote raises), and a final
      line end. Same rows, same bytes.
    - Rows are written in the order given; writers do not sort. The producers give them
      in this order, which the readers keep: case tables and history tables by coating
      (study order), then point (grid order: orientation, beta, duty, in file order),
      then branch, then node (graph order, then environment nodes); histories by coating,
      then time; flow tables by coating, then the order of the resolved graph;
      ``summary.csv`` by environment, life, case (file order), coating, node.
    - A reader checks the header against the expected columns and raises ValueError
      naming the file when they differ; a history header must start with the four
      fixed columns.
    - ``history_points`` finds the points that have a history file for a case; the
      charts use it to find which point a ``pick`` resolved to.

Satisfies: spec 5.11, 5.12, notes R17, R18, R25, R32 (thermal tool redesign).
"""

from collections.abc import Sequence
from pathlib import Path

from .table_cells import FloatKind, fmt_float
from .table_points import RUN_POINT, PointKey, is_point_name, parse_point_name, point_name
from .table_rows import (
    CASE_COLUMNS,
    FLOW_COLUMNS,
    HISTORY_FIXED_COLUMNS,
    SUMMARY_COLUMNS,
    CaseRow,
    FlowKind,
    FlowRow,
    History,
    HistoryRow,
    SummaryRow,
    case_kind_word,
    flow_kind_word,
    parse_case_kind,
    parse_flow_kind,
)
from .table_summary import summary_rows

__all__ = [
    "CASE_COLUMNS",
    "FLOW_COLUMNS",
    "HISTORY_FIXED_COLUMNS",
    "RUN_POINT",
    "SUMMARY_COLUMNS",
    "TABLES_DIR",
    "CaseRow",
    "FloatKind",
    "FlowKind",
    "FlowRow",
    "History",
    "HistoryRow",
    "PointKey",
    "SummaryRow",
    "case_kind_word",
    "case_table_path",
    "flow_kind_word",
    "flows_path",
    "fmt_float",
    "history_path",
    "history_points",
    "is_point_name",
    "life_dir",
    "parse_case_kind",
    "parse_flow_kind",
    "parse_point_name",
    "point_name",
    "read_case_table",
    "read_flows",
    "read_history",
    "read_summary",
    "summary_path",
    "summary_rows",
    "write_case_table",
    "write_flows",
    "write_history",
    "write_summary",
]

TABLES_DIR = "tables"
_HISTORY_SUFFIX = "_history.csv"


def life_dir(run_dir: Path, environment: str, life: str) -> Path:
    """Folder of one environment and coating life.

    Inputs: run_dir (Path): ``runs/<graph>``; environment, life (str). Outputs: Path.
    """
    return run_dir / environment / life


def summary_path(run_dir: Path) -> Path:
    """``runs/<graph>/summary.csv``. Inputs: run_dir (Path). Outputs: Path."""
    return run_dir / "summary.csv"


def case_table_path(life: Path, case: str) -> Path:
    """``<life_dir>/tables/<case>.csv``. Inputs: life (Path): life folder; case (str)."""
    return life / TABLES_DIR / f"{case}.csv"


def history_path(life: Path, case: str, point: str) -> Path:
    """``<life_dir>/tables/<case>__<point>_history.csv``.

    Inputs: life (Path); case, point (str). Outputs: Path.
    """
    return life / TABLES_DIR / f"{case}__{point}{_HISTORY_SUFFIX}"


def flows_path(life: Path, case: str, point: str) -> Path:
    """``<life_dir>/tables/flows_<case>__<point>.csv``.

    Inputs: life (Path); case, point (str). Outputs: Path.
    """
    return life / TABLES_DIR / f"flows_{case}__{point}.csv"


def history_points(life: Path, case: str) -> list[str]:
    """Points of a case that have a history file, sorted by name.

    Inputs: life (Path); case (str). Outputs: list[str]; empty when there is none.
    Notes: a file only counts when the part after ``<case>__`` is a valid point name,
    so case ``power_loss`` does not pick up ``power_loss_hot__run_history.csv``.
    """
    folder = life / TABLES_DIR
    if not folder.is_dir():
        return []
    prefix = f"{case}__"
    points: list[str] = []
    for path in folder.iterdir():
        name = path.name
        if name.startswith(prefix) and name.endswith(_HISTORY_SUFFIX):
            point = name[len(prefix) : -len(_HISTORY_SUFFIX)]
            if is_point_name(point):
                points.append(point)
    return sorted(points)


def _write(path: Path, header: Sequence[str], lines: Sequence[list[str]]) -> None:
    """Write one CSV table.

    Inputs: path (Path): parent folders are created; header (Sequence[str]);
        lines (Sequence[list[str]]): cells per data line. Outputs: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(",".join(cells) + "\n" for cells in [list(header), *lines])
    path.write_text(text, encoding="utf-8", newline="\n")


def _read(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read one CSV table.

    Inputs: path (Path). Outputs: (header, data lines as cell lists).
    Notes: raises ValueError when the file is empty or a line has the wrong cell count.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"table '{path}' is empty; run the case again.")
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:] if line != ""]
    for number, cells in enumerate(rows, start=2):
        if len(cells) != len(header):
            raise ValueError(
                f"table '{path}' line {number} has {len(cells)} cells, the header "
                f"{len(header)}; the file is damaged, run the case again."
            )
    return header, rows


def _check_header(path: Path, header: list[str], expected: Sequence[str]) -> None:
    """Raise ValueError when a header differs. Inputs: path; header; expected."""
    if tuple(header) != tuple(expected):
        raise ValueError(
            f"table '{path}' has the columns {header}, expected {list(expected)}; it was "
            "written by another tool version, run the case again."
        )


def write_case_table(path: Path, rows: Sequence[CaseRow]) -> None:
    """Write ``tables/<case>.csv``. Inputs: path (Path); rows (Sequence[CaseRow])."""
    _write(path, CASE_COLUMNS, [row.cells() for row in rows])


def read_case_table(path: Path) -> list[CaseRow]:
    """Read ``tables/<case>.csv``. Inputs: path (Path). Outputs: list[CaseRow]."""
    header, lines = _read(path)
    _check_header(path, header, CASE_COLUMNS)
    return [CaseRow.from_cells(cells) for cells in lines]


def write_summary(path: Path, rows: Sequence[SummaryRow]) -> None:
    """Write ``summary.csv``. Inputs: path (Path); rows (Sequence[SummaryRow])."""
    _write(path, SUMMARY_COLUMNS, [row.cells() for row in rows])


def read_summary(path: Path) -> list[SummaryRow]:
    """Read ``summary.csv``. Inputs: path (Path). Outputs: list[SummaryRow]."""
    header, lines = _read(path)
    _check_header(path, header, SUMMARY_COLUMNS)
    return [SummaryRow.from_cells(cells) for cells in lines]


def write_history(path: Path, history: History) -> None:
    """Write ``<case>__<point>_history.csv``.

    Inputs: path (Path); history (History). Outputs: None.
    Notes: raises ValueError when a row has a different number of temperatures than
    ``history.nodes``.
    """
    width = len(history.nodes)
    for row in history.rows:
        if len(row.temps_c) != width:
            raise ValueError(
                f"history '{path}': a row has {len(row.temps_c)} temperatures for {width} nodes."
            )
    header = [*HISTORY_FIXED_COLUMNS, *history.nodes]
    _write(path, header, [row.cells() for row in history.rows])


def read_history(path: Path) -> History:
    """Read ``<case>__<point>_history.csv``. Inputs: path (Path). Outputs: History."""
    header, lines = _read(path)
    fixed = len(HISTORY_FIXED_COLUMNS)
    _check_header(path, header[:fixed], HISTORY_FIXED_COLUMNS)
    rows = tuple(HistoryRow.from_cells(cells) for cells in lines)
    return History(tuple(header[fixed:]), rows)


def write_flows(path: Path, rows: Sequence[FlowRow]) -> None:
    """Write ``flows_<case>__<point>.csv``. Inputs: path (Path); rows (Sequence[FlowRow])."""
    _write(path, FLOW_COLUMNS, [row.cells() for row in rows])


def read_flows(path: Path) -> list[FlowRow]:
    """Read ``flows_<case>__<point>.csv``. Inputs: path (Path). Outputs: list[FlowRow]."""
    header, lines = _read(path)
    _check_header(path, header, FLOW_COLUMNS)
    return [FlowRow.from_cells(cells) for cells in lines]
