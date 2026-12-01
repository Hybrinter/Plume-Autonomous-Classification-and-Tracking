"""What every chart kind shares: the chart context, panel choice, limit lines, legend.

Non-obvious behaviour:
    - Panels (``panel_nodes``): the graph nodes that have a limit (``limits.has_limit``),
      in graph-file order. With ``all_nodes`` every graph node, then every other node
      the data holds (environment diffusion nodes such as the tray), in data order.
      A node with no data is left out either way.
    - ``add_limits`` draws every limit the node has (spec 5.7: time and sweep charts),
      and the provider guideline (both its minimum and maximum) only when
      ``schedule_off`` is True (notes R15).
    - Every line a test needs to find carries a ``gid`` (see ``style``).
    - Coatings are drawn in ``study.json`` order; a coating that has no data in a chart
      is not drawn and not in its legend.

Satisfies: spec 5.7, 5.11, notes R15 (thermal tool redesign).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..inputs.env_schema import Case, Environment
from ..inputs.graph_schema import Graph, Limits
from ..inputs.study_schema import Study
from ..types import k_to_c
from .limits import all_limits, has_limit
from .style import (
    LABEL_SIZE,
    LIMIT_WIDTH,
    LineStyle,
    Stat,
    coating_color,
    coating_label,
    guideline_style,
    limit_style,
    stat_linestyle,
)


@dataclass(slots=True, frozen=True)
class ChartContext:
    """Inputs every chart of one environment and coating life needs.

    Inputs: graph (Graph); study (Study); environment (Environment); life (str);
        quick (bool): run made with ``--quick``; all_nodes (bool): every node a panel.
    """

    graph: Graph
    study: Study
    environment: Environment
    life: str
    quick: bool
    all_nodes: bool


@dataclass(slots=True, frozen=True)
class PanelNode:
    """One panel. Inputs: id (str); label (str); limits (Limits | None)."""

    id: str
    label: str
    limits: Limits | None


@dataclass(slots=True, frozen=True)
class CoatingStyle:
    """A coating as drawn. Inputs: id, label, color (str)."""

    id: str
    label: str
    color: str


def case_label(case: Case) -> str:
    """Name of a case in a title. Inputs: case (Case). Outputs: str: title, else id."""
    return case.title if case.title is not None else case.id


def coating_styles(study: Study, present: Sequence[str]) -> list[CoatingStyle]:
    """Coatings to draw, in study order.

    Inputs: study (Study); present (Sequence[str]): coating ids found in the data.
    Outputs: list[CoatingStyle]; a coating id not in the study is drawn after the
        study's coatings with a colour-cycle colour and its id as label.
    """
    wanted = set(present)
    out: list[CoatingStyle] = []
    known: set[str] = set()
    for index, coating in enumerate(study.coatings):
        known.add(coating.id)
        if coating.id in wanted:
            out.append(
                CoatingStyle(coating.id, coating_label(coating), coating_color(coating, index))
            )
    extra = [cid for cid in dict.fromkeys(present) if cid not in known]
    for offset, cid in enumerate(extra):
        out.append(CoatingStyle(cid, cid, f"C{(len(study.coatings) + offset) % 10}"))
    return out


def panel_nodes(ctx: ChartContext, data_nodes: Sequence[str]) -> list[PanelNode]:
    """Nodes that get a panel.

    Inputs: ctx (ChartContext); data_nodes (Sequence[str]): node ids the data holds.
    Outputs: list[PanelNode]; see the module docstring.
    """
    have = set(data_nodes)
    out: list[PanelNode] = []
    for node in ctx.graph.nodes:
        if node.id in have and (ctx.all_nodes or has_limit(node.limits)):
            label = node.label if node.label is not None else node.id
            out.append(PanelNode(node.id, label, node.limits))
    if not ctx.all_nodes:
        return out
    graph_ids = {node.id for node in ctx.graph.nodes}
    env_labels = {node.id: node.label for node in ctx.environment.nodes}
    for node_id in dict.fromkeys(data_nodes):
        if node_id not in graph_ids:
            env_label = env_labels.get(node_id)
            out.append(PanelNode(node_id, env_label if env_label is not None else node_id, None))
    return out


def add_limits(ax: Axes, limits: Limits | None, schedule_off: bool, study: Study) -> list[Line2D]:
    """Draw every limit of a node, and the guideline in an ``off`` case.

    Inputs: ax (Axes); limits (Limits | None); schedule_off (bool); study (Study).
    Outputs: list[Line2D]: the lines drawn.
    """
    lines: list[Line2D] = []
    for limit in all_limits(limits):
        color, style = limit_style(limit.kind)
        line = ax.axhline(
            k_to_c(limit.value_k), color=color, linestyle=style, linewidth=LIMIT_WIDTH
        )
        line.set_gid(f"limit:{limit.kind.value}")
        lines.append(line)
    guide = study.guideline
    if schedule_off and guide is not None:
        color, style = guideline_style()
        for name, value_k in (("min", guide.min_k), ("max", guide.max_k)):
            line = ax.axhline(k_to_c(value_k), color=color, linestyle=style, linewidth=LIMIT_WIDTH)
            line.set_gid(f"guideline:{name}")
            lines.append(line)
    return lines


def _proxy(color: str, style: LineStyle, width: float) -> Line2D:
    """Legend handle not attached to any axes. Inputs: color, style (str); width (float)."""
    return Line2D([], [], color=color, linestyle=style, linewidth=width)


def add_legend(
    fig: Figure, coatings: Sequence[CoatingStyle], stats: Sequence[Stat], show_guideline: bool
) -> None:
    """Figure legend under the panels: coatings, value styles, limit styles.

    Inputs: fig (Figure); coatings (Sequence[CoatingStyle]); stats (Sequence[Stat]):
        value line styles used (``VALUE`` is not listed); show_guideline (bool).
    Outputs: None.
    """
    handles = [_proxy(c.color, "-", 2.0) for c in coatings]
    labels = [c.label for c in coatings]
    names = {Stat.MAX: "orbit maximum", Stat.MIN: "orbit minimum", Stat.STEADY: "steady value"}
    for stat in stats:
        if stat is not Stat.VALUE:
            handles.append(_proxy("#000000", stat_linestyle(stat), 1.0))
            labels.append(names[stat])
    handles += [_proxy("#000000", "-", LIMIT_WIDTH), _proxy("#000000", "--", LIMIT_WIDTH)]
    labels += ["operating limit (red hot, blue cold)", "survival limit"]
    if show_guideline:
        color, style = guideline_style()
        handles.append(_proxy(color, style, LIMIT_WIDTH))
        labels.append("provider guideline")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(len(labels), 5),
        fontsize=LABEL_SIZE,
        frameon=False,
    )
