"""Chart (a): bounds and repeating-orbit range against the limits, one file per environment.

``margins_figure`` builds the chart of one environment from its rows of ``margins.csv``;
``margins_chart_name`` gives its file name ``margins_<environment>.png`` (written into
``tables.run_charts_dir``).

Non-obvious behaviour:
    - One panel per regime that has rows, ``operating`` above ``survival``. Temperature is
      on the x axis and the nodes on the y axis, top to bottom in panel order
      (``chart_common.panel_nodes``), so long node labels stay horizontal.
    - At each node: the repeating-orbit range (``peak_min_c`` to ``peak_max_c``) as a
      bar; the hot bound as a right-pointing mark and the cold bound as a left-pointing
      mark; the two limits that apply in the regime as short vertical strokes (red hot,
      blue cold). An element whose cell is empty is not drawn.
    - The provider guideline is drawn across the survival panel only.
    - gids: ``range:<node>``, ``bound:hot:<node>``, ``bound:cold:<node>``,
      ``limit:hot:<node>``, ``limit:cold:<node>``, ``guideline:<min|max>``.
    - Returns None when no node of the environment is to be drawn.

Functions: margins_chart_name, margins_figure.

Satisfies: spec 3.4, 6 chart (a) (thermal tool redesign).
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .chart_common import (
    PanelNode,
    RunView,
    add_guideline,
    add_legend,
    line_proxy,
    panel_nodes,
    patch_proxy,
)
from .limits import Regime, regime_word
from .style import (
    BOUND_COLOR,
    LABEL_SIZE,
    RANGE_COLOR,
    chart_title,
    guideline_style,
    limit_color,
    new_figure,
    set_title,
)
from .table_rows import MarginRow

WIDTH_IN = 8.0
ROW_H_IN = 0.34
BAR_H = 0.45
STROKE_H = 0.38
LABEL_IN_PER_CHAR = 0.062


def margins_chart_name(environment: str) -> str:
    """File name of a margins chart. Inputs: environment (str). Outputs: str."""
    return f"margins_{environment}.png"


def _draw_node(ax: Axes, y: float, node: str, row: MarginRow) -> None:
    """Draw the range, the bounds and the limits of one node at height ``y``.

    Inputs: ax (Axes); y (float); node (str); row (MarginRow). Outputs: None.
    """
    if row.peak_min_c is not None and row.peak_max_c is not None:
        bar = ax.barh(
            y, row.peak_max_c - row.peak_min_c, left=row.peak_min_c, height=BAR_H,
            color=RANGE_COLOR, zorder=2,
        )  # fmt: skip
        bar.patches[0].set_gid(f"range:{node}")
    for name, value, hot in (("cold", row.limit_cold_c, False), ("hot", row.limit_hot_c, True)):
        if value is not None:
            ax.plot(
                [value, value], [y - STROKE_H, y + STROKE_H], color=limit_color(hot),
                linewidth=2.0, zorder=3, gid=f"limit:{name}:{node}",
            )  # fmt: skip
    marks = (("cold", row.bound_cold_c, "<"), ("hot", row.bound_hot_c, ">"))
    for name, value, marker in marks:
        if value is not None:
            ax.plot(
                [value], [y], linestyle="None", marker=marker, markersize=7.0,
                color=BOUND_COLOR, zorder=4, gid=f"bound:{name}:{node}",
            )  # fmt: skip


def _draw_panel(
    ax: Axes, view: RunView, regime: Regime, nodes: Sequence[PanelNode], rows: dict[str, MarginRow]
) -> bool:
    """Draw one regime panel.

    Inputs: ax (Axes); view (RunView); regime (Regime); nodes (Sequence[PanelNode]):
        in drawing order; rows (dict[str, MarginRow]): by node.
    Outputs: bool: True when the guideline was drawn.
    """
    for index, node in enumerate(nodes):
        _draw_node(ax, float(index), node.id, rows[node.id])
    ax.set_yticks(range(len(nodes)), [node.label for node in nodes], fontsize=LABEL_SIZE)
    ax.set_ylim(len(nodes) - 0.5, -0.5)
    ax.grid(False, axis="y")
    ax.set_title(f"{regime_word(regime)} regime", fontsize=LABEL_SIZE + 1)
    ax.set_xlabel("deg C", fontsize=LABEL_SIZE)
    return add_guideline(ax, view.study, regime, True)


def margins_figure(view: RunView, environment: str, rows: Sequence[MarginRow]) -> Figure | None:
    """Figure of the margins of one environment.

    Inputs: view (RunView); environment (str); rows (Sequence[MarginRow]): the rows of
        ``margins.csv`` of that environment (other rows are ignored).
    Outputs: Figure | None: not saved; None when no node is to be drawn.
    """
    panels: list[tuple[Regime, list[PanelNode], dict[str, MarginRow]]] = []
    for regime in (Regime.OPERATING, Regime.SURVIVAL):
        mine = {r.node: r for r in rows if r.environment == environment and r.regime is regime}
        nodes = panel_nodes(view, list(mine))
        if nodes:
            panels.append((regime, nodes, mine))
    if not panels:
        return None
    longest = max(len(node.label) for _, nodes, _ in panels for node in nodes)
    left = min(0.45, (longest * LABEL_IN_PER_CHAR + 0.25) / WIDTH_IN)
    most = max(len(nodes) for _, nodes, _ in panels)
    fig = new_figure(
        len(panels), 1, width_in=WIDTH_IN, panel_h_in=most * ROW_H_IN + 0.6, hspace=0.7,
        left=left,
    )  # fmt: skip
    guideline = False
    for index, (regime, nodes, mine) in enumerate(panels):
        ax = fig.add_subplot(len(panels), 1, index + 1)
        ax.tick_params(labelsize=LABEL_SIZE)
        ax.grid(True, axis="x", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        guideline = _draw_panel(ax, view, regime, nodes, mine) or guideline
    title = chart_title(view.graph_name, view.cases_name, environment, "", WIDTH_IN)
    set_title(fig, title + "\nbounds and repeating-orbit range against the limits")
    handles = [
        patch_proxy(RANGE_COLOR),
        line_proxy(BOUND_COLOR, "None", 0.0, ">", 7.0),
        line_proxy(BOUND_COLOR, "None", 0.0, "<", 7.0),
        line_proxy(limit_color(True), "-", 2.0),
        line_proxy(limit_color(False), "-", 2.0),
    ]
    labels = ["repeating-orbit range", "hot bound", "cold bound", "hot limit", "cold limit"]
    if guideline:
        color, style = guideline_style()
        handles.append(line_proxy(color, style, 1.2))
        labels.append("provider guideline")
    add_legend(fig, handles, labels)
    return fig
