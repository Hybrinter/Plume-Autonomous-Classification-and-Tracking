"""Chart (a): temperature against time, one file per history table (spec 5.11).

``time_figure`` builds the figure of one ``tables/<case>__<point>_history.csv``;
``time_chart_name`` gives its file name ``time_<case>__<point>.png``.

Non-obvious behaviour:
    - One-orbit charts (a ``cyclic_sweep`` point): x in minutes from orbit noon (the
      ``t_s`` column as written, 0 to the period). Per coating the history (solid) and
      the steady value of the point from the case table as a dotted horizontal line (one
      per steady branch). Eclipse (``sunlit`` false) as grey bands.
    - Transients: x in hours from the start, no eclipse bands, no steady lines.
    - The imaging window is a dark bar along the top edge of each panel where the
      ``mode`` column equals the ``on_mode`` of the case's schedule; only a
      ``noon_window`` schedule has one. It is drawn for transients too (``startup``).
    - The schedule is the ``schedule`` column of the case table at that point (notes
      R32), else the case's own ``schedule`` from the environment file.
    - Every limit the node has is drawn; the guideline only in an ``off`` case.
    - A band edge is the time of the first sample of a run of equal values and the
      time of the first sample after it (step semantics).

Satisfies: spec 5.11 chart (a), notes R13, R15, R32 (thermal tool redesign).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure

from ..inputs.env_schema import Case, CaseKind
from ..inputs.study_schema import ScheduleKind, Study
from ..types import BoolArray, FloatArray
from .chart_common import (
    ChartContext,
    add_legend,
    add_limits,
    case_label,
    coating_styles,
    panel_nodes,
)
from .limits import is_off_schedule
from .style import (
    ECLIPSE_COLOR,
    IMAGING_COLOR,
    LABEL_SIZE,
    VALUE_WIDTH,
    Stat,
    chart_title,
    new_figure,
    panel_axes,
    panel_grid,
    set_title,
    stat_linestyle,
)
from .table_rows import CaseRow, History


@dataclass(slots=True, frozen=True)
class Series:
    """The history of one coating as arrays.

    Inputs: t_s (FloatArray, (T,)); sunlit (BoolArray, (T,)); modes (tuple[str, ...]);
        temps_c (FloatArray, (T, N)): columns in ``History.nodes`` order.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    sunlit: BoolArray  # np.ndarray[bool, (T,)]
    modes: tuple[str, ...]
    temps_c: FloatArray  # np.ndarray[float64, (T, N)]


def time_chart_name(case: str, point: str) -> str:
    """File name of a time chart. Inputs: case, point (str). Outputs: str."""
    return f"time_{case}__{point}.png"


def split_history(history: History) -> dict[str, Series]:
    """Arrays per coating, in the order coatings first appear.

    Inputs: history (History). Outputs: dict[str, Series].
    """
    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(history.rows):
        grouped.setdefault(row.coating, []).append(index)
    out: dict[str, Series] = {}
    width = len(history.nodes)
    for coating, indices in grouped.items():
        rows = [history.rows[i] for i in indices]
        t_s = np.array([row.t_s for row in rows], dtype=np.float64)  # np.ndarray[float64, (T,)]
        sunlit = np.array([row.sunlit for row in rows], dtype=np.bool_)  # np.ndarray[bool, (T,)]
        temps = np.array([row.temps_c for row in rows], dtype=np.float64).reshape(len(rows), width)
        out[coating] = Series(t_s, sunlit, tuple(row.mode for row in rows), temps)
    return out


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


def _schedule(case: Case, rows: Sequence[CaseRow], point: str) -> str | None:
    """Schedule id of the charted point (see module docstring)."""
    for row in rows:
        if row.point == point:
            return row.schedule
    return rows[0].schedule if rows else case.schedule


def _on_mode(study: Study, schedule_id: str | None) -> str | None:
    """``on_mode`` of a noon-window schedule, else None."""
    schedule = study.schedules.get(schedule_id) if schedule_id is not None else None
    if schedule is None or schedule.kind is not ScheduleKind.NOON_WINDOW:
        return None
    return schedule.on_mode


def time_figure(
    ctx: ChartContext, case: Case, point: str, history: History, rows: Sequence[CaseRow]
) -> Figure:
    """Figure of one history table.

    Inputs: ctx (ChartContext); case (Case); point (str); history (History);
        rows (Sequence[CaseRow]): the case table (for steady values and the schedule).
    Outputs: Figure (not saved).
    """
    transient = case.kind is CaseKind.TRANSIENT
    scale = 3600.0 if transient else 60.0
    schedule = _schedule(case, rows, point)
    off = is_off_schedule(schedule)
    on_mode = _on_mode(ctx.study, schedule)
    series = split_history(history)
    coatings = coating_styles(ctx.study, list(series))
    panels = panel_nodes(ctx, history.nodes)
    column = {node: index for index, node in enumerate(history.nodes)}
    steady: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.point == point and row.t_steady_c is not None and not transient:
            steady.setdefault((row.coating, row.node), []).append(row.t_steady_c)
    n_rows, n_cols = panel_grid(len(panels))
    fig = new_figure(n_rows, n_cols)
    first = series[coatings[0].id] if coatings else None
    for index, (ax, panel) in enumerate(
        zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)
    ):
        if first is not None:
            x0 = first.t_s / scale  # np.ndarray[float64, (T,)]
            if not transient:
                for start, end in true_spans(x0, ~first.sunlit):
                    ax.axvspan(
                        start,
                        end,
                        color=ECLIPSE_COLOR,
                        alpha=0.7,
                        linewidth=0.0,
                        zorder=0,
                        gid="eclipse",
                    )
            if on_mode is not None:
                imaging = np.array([mode == on_mode for mode in first.modes], dtype=np.bool_)
                for start, end in true_spans(x0, imaging):
                    ax.axvspan(
                        start,
                        end,
                        ymin=0.95,
                        ymax=1.0,
                        color=IMAGING_COLOR,
                        linewidth=0.0,
                        gid="imaging",
                    )
        for coating in coatings:
            data = series[coating.id]
            line = ax.plot(
                data.t_s / scale,
                data.temps_c[:, column[panel.id]],
                color=coating.color,
                linestyle=stat_linestyle(Stat.VALUE),
                linewidth=VALUE_WIDTH,
            )[0]
            line.set_gid(f"value:{coating.id}:{Stat.VALUE.value}")
            for value in steady.get((coating.id, panel.id), []):
                flat = ax.axhline(
                    value,
                    color=coating.color,
                    linestyle=stat_linestyle(Stat.STEADY),
                    linewidth=VALUE_WIDTH,
                )
                flat.set_gid(f"value:{coating.id}:{Stat.STEADY.value}")
        add_limits(ax, panel.limits, off, ctx.study)
        ax.set_title(panel.label, fontsize=LABEL_SIZE + 1)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE)
        ax.set_xlabel(
            "hours from start" if transient else "minutes from orbit noon", fontsize=LABEL_SIZE
        )
    extra = "" if transient else point
    set_title(fig, chart_title(ctx.environment.name, case_label(case), ctx.life, ctx.quick, extra))
    stats = [Stat.VALUE] if transient else [Stat.VALUE, Stat.STEADY]
    add_legend(fig, coatings, stats, off and ctx.study.guideline is not None)
    return fig
