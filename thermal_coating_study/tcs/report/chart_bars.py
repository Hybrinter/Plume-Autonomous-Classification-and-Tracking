"""Chart (c): coating comparison bars, one file per entry of ``bars`` (spec 5.11).

Non-obvious behaviour:
    - Hot panel: per coating and node the highest ``t_max_c`` over every row of the
      entry's ``hot_cases``; cold panel: the lowest ``t_min_c`` over its
      ``cold_cases``. A steady row has ``t_min_c = t_max_c = t_steady_c``, so the
      steady value counts as both.
    - The black tick on a bar is the limit that applies (``limits.applicable_limits``)
      for the schedule of the row that gave the bar's value; a node without such a
      limit has no tick. No guideline is drawn on bar charts.
    - A panel whose case list is empty is left out; so is a panel whose cases have no
      table (``--only``) or no rows. ``bars_figure`` returns None when no panel is left.
    - x: the panel nodes (``chart_common.panel_nodes``) of the rows; each bar is
      labelled with its value to 0.1 deg C. The label sits on a white, partly opaque box
      drawn above the limit tick, so a value next to its tick stays readable (the tick
      shows through faintly).

Satisfies: spec 5.7 "Which limit applies", 5.11 chart (c) (thermal tool redesign).
"""

from collections.abc import Mapping, Sequence

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..inputs.env_schema import BarSpec
from ..types import k_to_c
from .chart_common import ChartContext, CoatingStyle, PanelNode, coating_styles, panel_nodes
from .limits import applicable_limits, is_off_schedule
from .style import LABEL_SIZE, TICK_COLOR, chart_title, new_figure, set_title
from .table_rows import CaseRow

LABEL_BOX: dict[str, str | float] = {
    "boxstyle": "square,pad=0.08",
    "facecolor": "#ffffff",
    "edgecolor": "none",
    "alpha": 0.75,
}


def bars_chart_name(bar_id: str) -> str:
    """File name of a bar chart. Inputs: bar_id (str). Outputs: str."""
    return f"bars_{bar_id}.png"


def _extreme(rows: Sequence[CaseRow], hot: bool) -> CaseRow:
    """Row with the highest maximum (hot) or the lowest minimum; ties keep the first."""
    best = rows[0]
    for row in rows[1:]:
        if (hot and row.t_max_c > best.t_max_c) or (not hot and row.t_min_c < best.t_min_c):
            best = row
    return best


def _panel_rows(cases: Sequence[str], tables: Mapping[str, Sequence[CaseRow]]) -> list[CaseRow]:
    """Rows of the named cases that have a table, in case order."""
    out: list[CaseRow] = []
    for case in cases:
        out.extend(tables.get(case, ()))
    return out


def _draw_panel(
    fig: Figure,
    ax_index: int,
    n_panels: int,
    rows: Sequence[CaseRow],
    hot: bool,
    nodes: Sequence[PanelNode],
    coatings: Sequence[CoatingStyle],
    cases: Sequence[str],
) -> None:
    """Draw one panel of bars (see module docstring)."""
    ax = fig.add_subplot(n_panels, 1, ax_index + 1)
    ax.tick_params(labelsize=LABEL_SIZE)
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)
    width = 0.8 / max(len(coatings), 1)
    for n_index, node in enumerate(nodes):
        for c_index, coating in enumerate(coatings):
            mine = [r for r in rows if r.node == node.id and r.coating == coating.id]
            if not mine:
                continue
            row = _extreme(mine, hot)
            value = row.t_max_c if hot else row.t_min_c
            x = n_index + (c_index - (len(coatings) - 1) / 2.0) * width
            patch = ax.bar([x], [value], width=width * 0.95, color=coating.color)[0]
            patch.set_gid(f"bar:{coating.id}:{node.id}")
            va = "bottom" if value >= 0.0 else "top"
            ax.text(x, value, f"{value:.1f}", ha="center", va=va, fontsize=LABEL_SIZE - 2.5,
                    zorder=4, bbox=LABEL_BOX)  # fmt: skip
            applied = applicable_limits(node.limits, is_off_schedule(row.schedule))
            limit_k = applied.hot if hot else applied.cold
            if limit_k is not None:
                tick = ax.hlines(
                    k_to_c(limit_k),
                    x - width / 2.0,
                    x + width / 2.0,
                    colors=TICK_COLOR,
                    linewidth=2.0,
                )
                tick.set_gid(f"tick:{coating.id}:{node.id}")
    ax.axhline(0.0, color="#000000", linewidth=0.5)
    ax.set_xticks(
        range(len(nodes)),
        [node.label for node in nodes],
        rotation=20,
        ha="right",
        fontsize=LABEL_SIZE,
    )
    ax.set_ylabel("deg C", fontsize=LABEL_SIZE)
    what = "highest maximum" if hot else "lowest minimum"
    ax.set_title(f"{what}, cases: {', '.join(cases)}", fontsize=LABEL_SIZE + 1)


def bars_figure(
    ctx: ChartContext, spec: BarSpec, tables: Mapping[str, Sequence[CaseRow]]
) -> Figure | None:
    """Figure (c) of one ``bars`` entry.

    Inputs: ctx (ChartContext); spec (BarSpec); tables (Mapping[str, Sequence[CaseRow]]):
        case id to its table rows; a case without a table is absent.
    Outputs: Figure (not saved), or None when no panel has data.
    """
    panels: list[tuple[bool, tuple[str, ...], list[CaseRow]]] = []
    for hot, cases in ((True, spec.hot_cases), (False, spec.cold_cases)):
        rows = _panel_rows(cases, tables)
        if cases and rows:
            panels.append((hot, cases, rows))
    if not panels:
        return None
    every = [row for _, _, rows in panels for row in rows]
    coatings = coating_styles(ctx.study, [r.coating for r in every])
    nodes = panel_nodes(ctx, [r.node for r in every])
    fig = new_figure(
        len(panels),
        1,
        width_in=max(8.0, 1.3 * len(nodes)),
        panel_h_in=3.6,
        hspace=0.75,
        bottom_in=0.9,
    )
    for index, (hot, cases, rows) in enumerate(panels):
        _draw_panel(fig, index, len(panels), rows, hot, nodes, coatings, cases)
    label = spec.title if spec.title is not None else spec.id
    set_title(fig, chart_title(ctx.environment.name, label, ctx.life, ctx.quick, ""))
    handles = [Line2D([], [], color=c.color, linewidth=6.0) for c in coatings]
    labels = [c.label for c in coatings]
    handles.append(Line2D([], [], color=TICK_COLOR, linewidth=2.0))
    labels.append("limit that applies")
    fig.legend(
        handles, labels, loc="lower center", ncol=len(labels), fontsize=LABEL_SIZE, frameon=False
    )
    return fig
