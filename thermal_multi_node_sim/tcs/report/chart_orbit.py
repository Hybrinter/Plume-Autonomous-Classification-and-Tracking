"""Chart (b): temperature against time from the ``history.csv`` of one case.

``orbit_figure`` builds the chart; it is written to ``<case dir>/charts/`` as
``HISTORY_CHART`` (``history.png``).

Non-obvious behaviour:
    - x: minutes from orbit noon for an ``orbit`` case (the ``t_s`` column, 0 to the
      period); hours from the start for any other kind (a transient with ``history``).
      The kind comes from the summary rows of the case; a case without summary rows is
      drawn in hours.
    - One panel per node (``chart_common.panel_nodes``), one temperature line each.
    - Eclipse (``sunlit`` false) as grey bands, for every kind.
    - The mode bar: a dark bar along the top edge of each panel where the ``mode`` column
      equals the ``on_mode`` of the case's schedule (the ``schedule`` of its summary row).
      Only a ``noon_window`` schedule of the study copy has one; without the study copy
      there is no bar.
    - Limits: the two that apply in the regime of the case (``limit_cold_c`` and
      ``limit_hot_c`` of the summary row of the case and node). The guideline only in
      the survival regime.
    - An ``orbit`` case also gets a dotted line at its orbit-mean state
      (``t_orbit_mean_c``).
    - The y range covers every line of a panel (temperature, limits, orbit-mean state,
      guideline) with a larger pad on top for the mode bar.
    - A band edge is the time of the first sample of a run of equal values and the
      time of the first sample after it (step semantics).
    - gids: ``value``, ``mean_state``, ``eclipse``, ``mode``, and those of
      ``chart_common.add_limit_lines`` and ``add_guideline``.

Classes: Series. Functions: series_of, true_spans, orbit_figure.

Satisfies: spec 6 chart (b) (thermal tool redesign).
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..inputs.case_schema import CaseKind
from ..inputs.study_schema import ScheduleKind, Study
from ..types import BoolArray, FloatArray
from .chart_common import (
    RunView,
    add_guideline,
    add_legend,
    add_limit_lines,
    case_line,
    case_rows,
    line_proxy,
    panel_nodes,
    patch_proxy,
)
from .limits import Regime
from .style import (
    ECLIPSE_COLOR,
    LABEL_SIZE,
    LIMIT_WIDTH,
    MODE_COLOR,
    PANEL_W_IN,
    TEMP_COLOR,
    VALUE_WIDTH,
    Stat,
    chart_title,
    guideline_style,
    limit_color,
    new_figure,
    panel_axes,
    panel_grid,
    set_title,
    stat_linestyle,
)
from .table_rows import History

HISTORY_CHART = "history.png"


@dataclass(slots=True, frozen=True)
class Series:
    """A history table as arrays.

    Inputs: t_s (FloatArray, (T,)); sunlit (BoolArray, (T,)); modes (tuple[str, ...]);
        temps_c (FloatArray, (T, N)): columns in ``History.nodes`` order.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    sunlit: BoolArray  # np.ndarray[bool, (T,)]
    modes: tuple[str, ...]
    temps_c: FloatArray  # np.ndarray[float64, (T, N)]


def series_of(history: History) -> Series:
    """Arrays of a history table. Inputs: history (History). Outputs: Series."""
    rows = history.rows
    t_s = np.array([row.t_s for row in rows], dtype=np.float64)  # np.ndarray[float64, (T,)]
    sunlit = np.array([row.sunlit for row in rows], dtype=np.bool_)  # np.ndarray[bool, (T,)]
    temps = np.array([row.temps_c for row in rows], dtype=np.float64).reshape(
        len(rows), len(history.nodes)
    )  # np.ndarray[float64, (T, N)]
    return Series(t_s, sunlit, tuple(row.mode for row in rows), temps)


def true_spans(x: FloatArray, mask: BoolArray) -> list[tuple[float, float]]:
    """Intervals where ``mask`` is True, with step semantics.

    Inputs: x (FloatArray, (T,)): increasing; mask (BoolArray, (T,)).
    Outputs: list of (start, end); a run that reaches the last sample ends there.
    """
    spans: list[tuple[float, float]] = []
    count = len(mask)
    i = 0
    while i < count:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < count and mask[j + 1]:
            j += 1
        end = x[j + 1] if j + 1 < count else x[j]
        spans.append((float(x[i]), float(end)))
        i = j + 1
    return spans


def _on_mode(study: Study | None, schedule_id: str | None) -> str | None:
    """``on_mode`` of a noon-window schedule of the study copy, else None."""
    if study is None or schedule_id is None:
        return None
    schedule = study.schedules.get(schedule_id)
    if schedule is None or schedule.kind is not ScheduleKind.NOON_WINDOW:
        return None
    return schedule.on_mode


def _set_ylim(ax: Axes) -> None:
    """Fit the y range to every line of a panel, with room for the mode bar on top.

    Inputs: ax (Axes). Outputs: None.
    Notes: the top pad (14 percent) is larger than the mode bar (5 percent), so a limit
    line at the top of the data is not hidden under the bar.
    """
    values = [float(v) for line in ax.lines for v in np.asarray(line.get_ydata(), dtype=float)]
    if not values:
        return
    low, high = min(values), max(values)
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.06 * span, high + 0.14 * span)


def orbit_figure(view: RunView, case_id: str, history: History) -> Figure | None:
    """Figure of the history of one case.

    Inputs: view (RunView); case_id (str); history (History).
    Outputs: Figure | None: not saved; None when no node gets a panel.
    """
    rows = case_rows(view, case_id)
    first = next(iter(rows.values()), None)
    orbit = first is not None and first.kind is CaseKind.ORBIT
    regime = Regime.OPERATING if first is None else first.regime
    on_mode = _on_mode(view.study, None if first is None else first.schedule)
    data = series_of(history)
    x = data.t_s / (60.0 if orbit else 3600.0)  # np.ndarray[float64, (T,)]
    eclipse = true_spans(x, ~data.sunlit)
    imaging: list[tuple[float, float]] = []
    if on_mode is not None:
        mask = np.array([mode == on_mode for mode in data.modes], dtype=np.bool_)  # (T,)
        imaging = true_spans(x, mask)
    column = {node: index for index, node in enumerate(history.nodes)}
    panels = panel_nodes(view, history.nodes)
    if not panels:
        return None
    n_rows, n_cols = panel_grid(len(panels))
    fig = new_figure(n_rows, n_cols)
    guideline = False
    mean_state = False
    for index, (ax, panel) in enumerate(
        zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)
    ):
        for start, end in eclipse:
            ax.axvspan(start, end, color=ECLIPSE_COLOR, linewidth=0.0, zorder=0, gid="eclipse")
        for start, end in imaging:
            ax.axvspan(start, end, ymin=0.95, ymax=1.0, color=MODE_COLOR, linewidth=0.0, gid="mode")
        ax.plot(
            x, data.temps_c[:, column[panel.id]], color=TEMP_COLOR,
            linestyle=stat_linestyle(Stat.VALUE), linewidth=VALUE_WIDTH, gid="value",
        )  # fmt: skip
        row = rows.get(panel.id)
        if row is not None:
            add_limit_lines(ax, row.limit_cold_c, row.limit_hot_c)
            if orbit and row.t_orbit_mean_c is not None:
                ax.axhline(
                    row.t_orbit_mean_c, color=TEMP_COLOR, linewidth=VALUE_WIDTH,
                    linestyle=stat_linestyle(Stat.MEAN_STATE), gid="mean_state",
                )  # fmt: skip
                mean_state = True
        guideline = add_guideline(ax, view.study, regime, False) or guideline
        _set_ylim(ax)
        ax.set_xlim(float(x[0]), float(x[-1]))
        ax.set_title(panel.label, fontsize=LABEL_SIZE + 1)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE)
        ax.set_xlabel("minutes from orbit noon" if orbit else "hours from start",
                      fontsize=LABEL_SIZE)  # fmt: skip
    environment = "" if first is None else first.environment
    width = PANEL_W_IN * n_cols
    title = chart_title(view.graph_name, view.cases_name, environment, case_line(view, case_id),
                        width)  # fmt: skip
    set_title(fig, title)
    handles: list[Artist] = [line_proxy(TEMP_COLOR, "-", VALUE_WIDTH)]
    labels = ["temperature"]
    if mean_state:
        handles.append(line_proxy(TEMP_COLOR, stat_linestyle(Stat.MEAN_STATE), VALUE_WIDTH))
        labels.append("orbit-mean state")
    handles += [line_proxy(limit_color(True), "-", LIMIT_WIDTH),
                line_proxy(limit_color(False), "-", LIMIT_WIDTH)]  # fmt: skip
    labels += ["hot limit", "cold limit"]
    if eclipse:
        handles.append(patch_proxy(ECLIPSE_COLOR))
        labels.append("eclipse")
    if imaging:
        handles.append(patch_proxy(MODE_COLOR))
        labels.append(f"mode {on_mode}")
    if guideline:
        color, style = guideline_style()
        handles.append(line_proxy(color, style, LIMIT_WIDTH))
        labels.append("provider guideline")
    add_legend(fig, handles, labels)
    return fig
