"""Shared look of every chart (spec 6): colours by role, line styles, sizes, titles, saving.

Non-obvious behaviour:
    - Charts are drawn on ``matplotlib.figure.Figure`` objects with an Agg canvas, never
      through ``pyplot``: no global figure registry, nothing to leak, and a figure is
      freed when the last reference goes. ``matplotlib.use("Agg")`` is still called so a
      caller that does import ``pyplot`` gets the non-interactive backend.
    - ``save_figure`` removes the ``Software`` entry from the PNG metadata (it carries the
      matplotlib version); Agg writes no creation time. Same figure, same bytes.
    - One colour per role: temperature (near black), bound (purple), repeating-orbit range
      (orange), limit (hot red, cold blue), reference (green) and its tolerance band (pale
      green), the provider guideline (grey, dash-dot), eclipse (light grey band), the mode
      bar (dark grey).
    - Value lines: largest temperature solid, smallest dashed, orbit-mean state dotted.
    - ``chart_title`` gives two lines: graph, case file and environment; then the case.
      The case line is wrapped to the figure width so a long case title is not clipped.
    - Every artist a test needs to find carries a ``gid``; the gids are listed in each
      chart module.

Classes: Stat. Functions: stat_linestyle, limit_color, guideline_style, panel_grid,
new_figure, panel_axes, set_title, chart_title, save_figure.

Satisfies: spec 6 charts (thermal tool redesign).
"""

import enum
import math
import textwrap
from pathlib import Path
from typing import Literal

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

matplotlib.use("Agg")

LineStyle = Literal["-", "--", "-.", ":"]

DPI = 150
PANEL_W_IN = 4.2
PANEL_H_IN = 2.9
TITLE_H_IN = 0.8
LEGEND_H_IN = 0.5
MAX_COLUMNS = 3
TITLE_CHARS_PER_IN = 15.0

TEMP_COLOR = "#202020"
BOUND_COLOR = "#7b3294"
RANGE_COLOR = "#e69f00"
HOT_COLOR = "#d00000"
COLD_COLOR = "#0000d0"
REFERENCE_COLOR = "#009e73"
TOLERANCE_COLOR = "#a6dcc8"
GUIDELINE_COLOR = "#808080"
ECLIPSE_COLOR = "#d9d9d9"
MODE_COLOR = "#404040"
GRID_COLOR = "#e6e6e6"
LIMIT_WIDTH = 1.2
VALUE_WIDTH = 1.4
TITLE_SIZE = 10.0
LABEL_SIZE = 8.0


class Stat(enum.Enum):
    """Which value a line shows; selects its line style."""

    MAX = "MAX"
    MIN = "MIN"
    MEAN_STATE = "MEAN_STATE"
    VALUE = "VALUE"


def stat_linestyle(stat: Stat) -> LineStyle:
    """Line style of a value line.

    Inputs: stat (Stat). Outputs: LineStyle: ``-`` for the largest temperature and a
        plain history value, ``--`` for the smallest, ``:`` for the orbit-mean state.
    """
    if stat is Stat.MIN:
        return "--"
    if stat is Stat.MEAN_STATE:
        return ":"
    return "-"


def limit_color(hot: bool) -> str:
    """Colour of a limit. Inputs: hot (bool): hot limit. Outputs: str: red hot, blue cold."""
    return HOT_COLOR if hot else COLD_COLOR


def guideline_style() -> tuple[str, LineStyle]:
    """Colour and line style of the provider guideline. Outputs: (colour, line style)."""
    return GUIDELINE_COLOR, "-."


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
    left: float = 0.08,
) -> Figure:
    """Empty figure sized for a panel grid, with an Agg canvas.

    Inputs: rows, columns (int); width_in, panel_h_in (float): size of one panel, inch;
        hspace (float): vertical gap between panels as a fraction of a panel height;
        bottom_in (float): room for the x labels of the last row, inch;
        left (float): left margin as a fraction of the width (room for y labels).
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
    fig.subplots_adjust(left=left, right=0.98, bottom=bottom, top=top, wspace=0.25, hspace=hspace)
    return fig


def panel_axes(fig: Figure, rows: int, columns: int, count: int) -> list[Axes]:
    """The first ``count`` axes of a grid on ``fig``.

    Inputs: fig (Figure); rows, columns, count (int). Outputs: list[Axes].
    """
    axes: list[Axes] = []
    for index in range(count):
        ax = fig.add_subplot(rows, columns, index + 1)
        ax.tick_params(labelsize=LABEL_SIZE)
        ax.grid(True, color=GRID_COLOR, linewidth=0.5)
        ax.set_axisbelow(True)
        axes.append(ax)
    return axes


def set_title(fig: Figure, title: str) -> None:
    """Chart title at the top. Inputs: fig (Figure); title (str). Outputs: None."""
    fig.suptitle(title, fontsize=TITLE_SIZE, y=1.0 - 0.1 / fig.get_figheight(), va="top")


def chart_title(graph: str, cases: str, environment: str, case: str, width_in: float) -> str:
    """Title text of a chart.

    Inputs: graph (str): graph name; cases (str): case file name; environment (str);
        case (str): case line, may be empty; width_in (float): figure width, inch.
    Outputs: str, e.g. ``baseline | baseline | on_facility`` and, on the next lines, the
        case line wrapped to the figure width.
    """
    head = " | ".join([graph, cases, environment])
    if not case:
        return head
    width = max(40, int(width_in * TITLE_CHARS_PER_IN))
    return "\n".join([head, *textwrap.wrap(case, width)])


def save_figure(fig: Figure, path: Path) -> Path:
    """Save a figure as PNG at ``DPI`` with fixed metadata.

    Inputs: fig (Figure); path (Path): parent folders are created. Outputs: Path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, format="png", metadata={"Software": None})
    return path
