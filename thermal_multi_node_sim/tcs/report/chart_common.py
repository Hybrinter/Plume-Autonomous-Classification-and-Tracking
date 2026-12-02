"""What every chart kind shares: the run view, panel choice, labels, limit lines, legend.

Non-obvious behaviour:
    - ``RunView`` holds what the charts read besides the per-case tables: the names of
      the graph and the case file, the input copies that loaded (each may be None: the
      charts then fall back to ids), the settle tolerance and the rows of ``summary.csv``.
    - Panels (``panel_nodes``): the nodes of the data that have a limit, graph nodes in
      graph-file order first, then the others in data order. A node has a limit when its
      graph node has one (``limits.has_limit``) or when a summary row of the node holds a
      limit cell, so the rule also works without the graph copy. With ``all_nodes`` every
      node of the data. A node with no data is left out either way.
    - Labels: the graph label, else the label of an environment node of that id (the
      tray), else the id.
    - ``add_limit_lines`` draws the two limits that apply in the regime of a case
      (``limit_cold_c``, ``limit_hot_c`` of its summary row), not every limit the node has.
      The provider guideline (both its ends) is drawn only in the survival regime.
    - gids: ``limit:cold``, ``limit:hot``, ``guideline:min``, ``guideline:max``.

Classes: RunView, PanelNode. Functions: node_label, case_line, has_limit_cells,
panel_nodes, case_rows, add_limit_lines, add_guideline, line_proxy, patch_proxy,
add_legend.

Satisfies: spec 3.4, 6 charts (thermal tool redesign).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..inputs.graph_schema import Graph
from ..inputs.study_schema import Study
from ..types import k_to_c
from .limits import Regime, has_limit
from .style import LABEL_SIZE, LIMIT_WIDTH, LineStyle, guideline_style, limit_color
from .table_rows import SummaryRow


@dataclass(slots=True, frozen=True)
class RunView:
    """What the charts of one run folder read besides the case tables.

    Inputs:
        graph_name, cases_name (str): names of the graph and the case file;
        graph (Graph | None), study (Study | None): input copies, None when absent;
        env_labels (dict[str, str]): labels of the environment nodes, by node id;
        case_titles (dict[str, str]): case titles by case id (empty without the copy);
        case_order (tuple[str, ...]): case ids in case-file order (empty without it);
        settle_tol_k (float | None): ``transient.settle_tol_k``, None without the copy;
        summary (tuple[SummaryRow, ...]): rows of ``summary.csv``;
        all_nodes (bool): every node a panel.
    """

    graph_name: str
    cases_name: str
    graph: Graph | None
    study: Study | None
    env_labels: dict[str, str]
    case_titles: dict[str, str]
    case_order: tuple[str, ...]
    settle_tol_k: float | None
    summary: tuple[SummaryRow, ...]
    all_nodes: bool


@dataclass(slots=True, frozen=True)
class PanelNode:
    """One node as drawn. Inputs: id (str); label (str)."""

    id: str
    label: str


def node_label(view: RunView, node_id: str) -> str:
    """Label of a node. Inputs: view (RunView); node_id (str). Outputs: str."""
    if view.graph is not None:
        for node in view.graph.nodes:
            if node.id == node_id and node.label is not None:
                return node.label
    return view.env_labels.get(node_id, node_id)


def case_line(view: RunView, case_id: str) -> str:
    """Case line of a title. Inputs: view (RunView); case_id (str).

    Outputs: str: ``<id>: <title>``, or the id without the case-file copy.
    """
    title = view.case_titles.get(case_id)
    return case_id if title is None else f"{case_id}: {title}"


def has_limit_cells(view: RunView, node_id: str) -> bool:
    """True when a summary row of the node holds a limit cell.

    Inputs: view (RunView); node_id (str). Outputs: bool.
    """
    return any(
        row.node == node_id and (row.limit_cold_c is not None or row.limit_hot_c is not None)
        for row in view.summary
    )


def panel_nodes(view: RunView, data_nodes: Sequence[str]) -> list[PanelNode]:
    """Nodes that get a panel or a position, in drawing order.

    Inputs: view (RunView); data_nodes (Sequence[str]): node ids the data holds.
    Outputs: list[PanelNode]; see the module docstring.
    """
    present = list(dict.fromkeys(data_nodes))
    graph_limited: dict[str, bool] = {}
    if view.graph is not None:
        graph_limited = {node.id: has_limit(node.limits) for node in view.graph.nodes}
    ordered = [node for node in graph_limited if node in present]
    ordered += [node for node in present if node not in graph_limited]
    out: list[PanelNode] = []
    for node_id in ordered:
        if view.all_nodes or graph_limited.get(node_id, False) or has_limit_cells(view, node_id):
            out.append(PanelNode(node_id, node_label(view, node_id)))
    return out


def case_rows(view: RunView, case_id: str) -> dict[str, SummaryRow]:
    """Summary rows of a case by node (the first row of a node).

    Inputs: view (RunView); case_id (str). Outputs: dict[str, SummaryRow].
    Notes: an orbit or a transient has one flux set, so one row per node.
    """
    out: dict[str, SummaryRow] = {}
    for row in view.summary:
        if row.case == case_id and row.node not in out:
            out[row.node] = row
    return out


def add_limit_lines(ax: Axes, cold_c: float | None, hot_c: float | None) -> list[Line2D]:
    """Draw the cold and the hot limit that apply as horizontal lines.

    Inputs: ax (Axes); cold_c, hot_c (float | None): deg C; None draws nothing.
    Outputs: list[Line2D]: the lines drawn.
    """
    lines: list[Line2D] = []
    for name, value, hot in (("cold", cold_c, False), ("hot", hot_c, True)):
        if value is None:
            continue
        line = ax.axhline(value, color=limit_color(hot), linestyle="-", linewidth=LIMIT_WIDTH)
        line.set_gid(f"limit:{name}")
        lines.append(line)
    return lines


def add_guideline(ax: Axes, study: Study | None, regime: Regime, vertical: bool) -> bool:
    """Draw the provider guideline in the survival regime.

    Inputs: ax (Axes); study (Study | None); regime (Regime); vertical (bool): draw
        vertical lines (temperature on the x axis) instead of horizontal ones.
    Outputs: bool: True when the guideline was drawn.
    """
    guide = None if study is None else study.guideline
    if guide is None or regime is not Regime.SURVIVAL:
        return False
    color, style = guideline_style()
    for name, value_k in (("min", guide.min_k), ("max", guide.max_k)):
        value = k_to_c(value_k)
        if vertical:
            line = ax.axvline(value, color=color, linestyle=style, linewidth=LIMIT_WIDTH)
        else:
            line = ax.axhline(value, color=color, linestyle=style, linewidth=LIMIT_WIDTH)
        line.set_gid(f"guideline:{name}")
    return True


def line_proxy(
    color: str,
    style: LineStyle | Literal["None"],
    width: float,
    marker: str = "",
    size: float = 6.0,
) -> Line2D:
    """Legend handle of a line or a marker, not attached to any axes.

    Inputs: color (str); style (LineStyle | ``"None"``): ``"None"`` for a marker alone;
        width (float); marker (str); size (float): marker size. Outputs: Line2D.
    """
    return Line2D([], [], color=color, linestyle=style, linewidth=width, marker=marker,
                  markersize=size)  # fmt: skip


def patch_proxy(color: str, alpha: float = 1.0) -> Patch:
    """Legend handle of a filled area. Inputs: color (str); alpha (float). Outputs: Patch."""
    return Patch(facecolor=color, edgecolor="none", alpha=alpha)


def add_legend(fig: Figure, handles: Sequence[Artist], labels: Sequence[str]) -> None:
    """Figure legend under the panels.

    Inputs: fig (Figure); handles (Sequence[Artist]); labels (Sequence[str]).
    Outputs: None. Notes: at most four entries per legend row.
    """
    fig.legend(
        list(handles),
        list(labels),
        loc="lower center",
        ncol=max(1, min(len(labels), 4)),
        fontsize=LABEL_SIZE,
        frameon=False,
    )
