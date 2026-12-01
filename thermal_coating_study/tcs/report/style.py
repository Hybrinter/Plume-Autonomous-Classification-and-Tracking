"""Shared look of every chart (spec 5.11): line styles, colours, sizes, saving.

Non-obvious behaviour:
    - Charts are drawn on ``matplotlib.figure.Figure`` objects with an Agg canvas, never
      through ``pyplot``: no global figure registry, nothing to leak, and a figure is
      freed when the last reference goes. ``matplotlib.use("Agg")`` is still called so a
      caller that does import ``pyplot`` gets the non-interactive backend.
    - ``save_figure`` removes the ``Software`` entry from the PNG metadata (it carries the
      matplotlib version); Agg writes no creation time. Same figure, same bytes.
    - Values: orbit maximum solid, orbit minimum dashed, steady value dotted. Limits:
      operating solid, survival dashed, hot red, cold blue. The provider guideline grey,
      dash-dot. Coatings take ``color`` of ``study.json``; a coating without one takes
      the matplotlib colour cycle entry of its position.
    - Every artist a test needs to find carries a ``gid``: ``value:<coating>:<stat>``,
      ``limit:<LimitKind>``, ``guideline:<min|max>``, ``eclipse``, ``imaging``,
      ``range:<coating>``, ``bar:<coating>:<node>``, ``tick:<coating>:<node>``.

Satisfies: spec 5.11 (thermal tool redesign).
"""

import enum
import math
from pathlib import Path
from typing import Literal

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..inputs.study_schema import Coating
from .limits import LimitKind

matplotlib.use("Agg")

LineStyle = Literal["-", "--", "-.", ":"]

DPI = 150
PANEL_W_IN = 4.2
PANEL_H_IN = 2.9
TITLE_H_IN = 0.8
LEGEND_H_IN = 0.5
MAX_COLUMNS = 3

HOT_COLOR = "#d00000"
COLD_COLOR = "#0000d0"
GUIDELINE_COLOR = "#808080"
ECLIPSE_COLOR = "#d9d9d9"
IMAGING_COLOR = "#404040"
TICK_COLOR = "#000000"
LIMIT_WIDTH = 1.0
VALUE_WIDTH = 1.4
TITLE_SIZE = 10.0
LABEL_SIZE = 8.0


class Stat(enum.Enum):
    """Which value a line shows; selects its line style."""

    MAX = "MAX"
    MIN = "MIN"
    STEADY = "STEADY"
    VALUE = "VALUE"


def stat_linestyle(stat: Stat) -> LineStyle:
    """Line style of a value line.

    Inputs: stat (Stat). Outputs: str: ``-`` for maximum and a plain history value,
        ``--`` for minimum, ``:`` for steady.
    """
    if stat is Stat.MIN:
        return "--"
    if stat is Stat.STEADY:
        return ":"
    return "-"


def limit_style(kind: LimitKind) -> tuple[str, LineStyle]:
    """Colour and line style of a limit line.

    Inputs: kind (LimitKind). Outputs: (colour, line style).
    """
    hot = kind is LimitKind.HOT_OPERATING or kind is LimitKind.HOT_SURVIVAL
    operating = kind is LimitKind.HOT_OPERATING or kind is LimitKind.COLD_OPERATING
    return (HOT_COLOR if hot else COLD_COLOR), ("-" if operating else "--")


def guideline_style() -> tuple[str, LineStyle]:
    """Colour and line style of the provider guideline. Outputs: (colour, line style)."""
    return GUIDELINE_COLOR, "-."


def coating_color(coating: Coating, index: int) -> str:
    """Chart colour of a coating.

    Inputs: coating (Coating); index (int): position in ``study.json``.
    Outputs: str: ``color`` of the file, else the colour-cycle entry ``C<index>``.
    """
    return coating.color if coating.color is not None else f"C{index % 10}"


def coating_label(coating: Coating) -> str:
    """Legend label of a coating. Inputs: coating (Coating). Outputs: str (label or id)."""
    return coating.label if coating.label is not None else coating.id


def panel_grid(count: int, max_columns: int = MAX_COLUMNS) -> tuple[int, int]:
    """Rows and columns of a panel grid.

    Inputs: count (int): panels, >= 1; max_columns (int). Outputs: (rows, columns).
    """
    columns = max(1, min(count, max_columns))
    return int(math.ceil(max(count, 1) / columns)), columns


def new_figure(
    rows: int,
    columns: int,
    width_in: float = PANEL_W_IN,
    panel_h_in: float = PANEL_H_IN,
    hspace: float = 0.55,
    bottom_in: float = 0.45,
) -> Figure:
    """Empty figure sized for a panel grid, with an Agg canvas.

    Inputs: rows, columns (int); width_in, panel_h_in (float): size of one panel, inch;
        hspace (float): vertical gap between panels as a fraction of a panel height;
        bottom_in (float): room for the x labels of the last row, inch.
    Outputs: Figure; title and legend space is added above and below the panels.
    Notes: fixed margins (no ``tight_layout``): faster, and the layout does not depend
    on the text extents.
    """
    width = width_in * columns
    height = panel_h_in * rows + TITLE_H_IN + LEGEND_H_IN + bottom_in
    fig = Figure(figsize=(width, height), dpi=DPI)
    FigureCanvasAgg(fig)
    bottom = (LEGEND_H_IN + bottom_in) / height
    top = 1.0 - TITLE_H_IN / height
    fig.subplots_adjust(left=0.08, right=0.98, bottom=bottom, top=top, wspace=0.25, hspace=hspace)
    return fig


def panel_axes(fig: Figure, rows: int, columns: int, count: int) -> list[Axes]:
    """The first ``count`` axes of a grid on ``fig``.

    Inputs: fig (Figure); rows, columns, count (int). Outputs: list[Axes].
    """
    axes: list[Axes] = []
    for index in range(count):
        ax = fig.add_subplot(rows, columns, index + 1)
        ax.tick_params(labelsize=LABEL_SIZE)
        ax.grid(True, color="#e6e6e6", linewidth=0.5)
        axes.append(ax)
    return axes


def set_title(fig: Figure, title: str) -> None:
    """Chart title at the top. Inputs: fig (Figure); title (str). Outputs: None."""
    fig.suptitle(title, fontsize=TITLE_SIZE)


def chart_title(environment: str, case_label: str, life: str, quick: bool, extra: str) -> str:
    """Title text of a chart.

    Inputs: environment (str); case_label (str): case title or id; life (str);
        quick (bool): adds ``quick``; extra (str): point or axis text, may be empty.
    Outputs: str, e.g. ``on_facility | Idle, cold flux set | beta+0 | life eol``.
    """
    parts = [environment, case_label]
    if extra:
        parts.append(extra)
    parts.append(f"life {life}")
    if quick:
        parts.append("quick")
    return " | ".join(parts)


def save_figure(fig: Figure, path: Path) -> Path:
    """Save a figure as PNG at ``DPI`` with fixed metadata.

    Inputs: fig (Figure); path (Path): parent folders are created. Outputs: Path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, format="png", metadata={"Software": None})
    return path
