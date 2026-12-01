"""Charts (b) against beta or duty, and (b2) against orientation (spec 5.11).

``sweep_targets`` lists the (b) files of a case, ``sweep_figure`` draws one;
``has_orientation_chart`` / ``orientation_figure`` do the same for (b2).

Non-obvious behaviour:
    - (b) is drawn for a ``steady_sweep`` or ``cyclic_sweep`` case with a grid, that is
      one without ``at`` points (a ``cyclic_sweep`` built from ``at`` points has none).
      A case whose ``duty`` list has two or more values is a duty sweep: x is duty in
      percent and there is one file per beta, ``sweep_<case>__<beta point name>.png``
      (``sweep_duty__beta+0.png``); otherwise x is beta and the file is
      ``sweep_<case>.png``.
    - Lines per coating and panel. ``cyclic_sweep``: orbit maximum (solid), orbit
      minimum (dashed), steady value (dotted). ``steady_sweep``: steady value (dotted).
      In a station environment the maximum line is the largest ``t_max_c`` at each x,
      the minimum the smallest ``t_min_c`` and the steady line the value of the lowest
      branch. In a free environment the rows of the 24 orientations are reduced to the
      warmest and coldest at each x: maximum = largest ``t_max_c``, minimum = smallest
      ``t_min_c``, and two steady lines (largest and smallest ``t_steady_c``).
    - (b2) is drawn for the same cases when the environment is free. x: the
      orientations in the table, labelled by where the payload +z and +x point in LVLH
      (``orientation_label``). Per coating one vertical bar per orientation from the
      lowest to the highest value over every beta and duty: ``t_steady_c`` for a
      steady sweep, ``t_min_c`` to ``t_max_c`` for a cyclic sweep.
    - Both draw every limit of the node and the guideline in an ``off`` case.

Satisfies: spec 5.11 charts (b) and (b2), notes R10, R15 (thermal tool redesign).
"""

import math
from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from ..env import axis_aligned_rotations
from ..geometry.transform import rotation_about_axis
from ..inputs.env_schema import AttitudeKind, Case, CaseKind, Placement
from ..types import FloatArray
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
from .table_points import point_name
from .table_rows import CaseRow

_SAME = 1e-9
_LVLH_NAMES = (("ram", "wake"), ("starboard", "port"), ("nadir", "zenith"))


def has_grid(case: Case) -> bool:
    """True for a sweep case with a grid. Inputs: case (Case). Outputs: bool."""
    sweep = case.kind is CaseKind.STEADY_SWEEP or case.kind is CaseKind.CYCLIC_SWEEP
    return sweep and not case.at


def is_duty_sweep(case: Case) -> bool:
    """True when x is duty. Inputs: case (Case). Outputs: bool."""
    return len(case.duty) > 1


def sweep_targets(case: Case, rows: Sequence[CaseRow]) -> list[tuple[str, float | None]]:
    """(b) files of a case.

    Inputs: case (Case); rows (Sequence[CaseRow]): its table.
    Outputs: list of (file name, beta filter or None), in the order beta first
        appears in the rows; empty when the case gets no (b) chart.
    """
    if not has_grid(case) or not rows:
        return []
    if not is_duty_sweep(case):
        return [(f"sweep_{case.id}.png", None)]
    betas = list(dict.fromkeys(row.beta_deg for row in rows if row.beta_deg is not None))
    return [(f"sweep_{case.id}__{point_name(None, beta, None)}.png", beta) for beta in betas]


def _x_value(row: CaseRow, duty_axis: bool) -> float | None:
    """x of a row: duty in percent or beta in deg; None when the row has none."""
    if duty_axis:
        return None if row.duty is None else row.duty * 100.0
    return row.beta_deg


def _steady(row: CaseRow) -> float:
    """Steady value of a row; a row without one falls back to its time mean."""
    return row.t_steady_c if row.t_steady_c is not None else row.t_mean_c


def _lines(rows: Sequence[CaseRow], cyclic: bool, free: bool) -> list[tuple[Stat, FloatArray, FloatArray]]:
    """Lines of one coating and node.

    Inputs: rows: of one coating and node, x set; cyclic, free (bool).
    Outputs: list of (stat, x, y), x sorted. See the module docstring.
    """
    by_x: dict[float, list[CaseRow]] = {}
    for row in rows:
        by_x.setdefault(row.x, []).append(row) if False else None  # placeholder never used
    return []


def _group(rows: Sequence[CaseRow], duty_axis: bool) -> dict[float, list[CaseRow]]:
    """Rows grouped by x value, x sorted. Inputs: rows; duty_axis (bool)."""
    grouped: dict[float, list[CaseRow]] = {}
    for row in rows:
        x = _x_value(row, duty_axis)
        if x is not None:
            grouped.setdefault(round(x, 9), []).append(row)
    return dict(sorted(grouped.items()))


def sweep_lines(
    rows: Sequence[CaseRow], duty_axis: bool, cyclic: bool, free: bool
) -> list[tuple[Stat, FloatArray, FloatArray]]:
    """Lines of one coating and node.

    Inputs: rows (Sequence[CaseRow]): of one coating and node; duty_axis, cyclic,
        free (bool). Outputs: list of (stat, x, y) with x sorted; see module docstring.
    """
    grouped = _group(rows, duty_axis)
    xs = np.array(list(grouped), dtype=np.float64)  # np.ndarray[float64, (X,)]
    out: list[tuple[Stat, FloatArray, FloatArray]] = []
    if cyclic:
        hi = np.array([max(r.t_max_c for r in g) for g in grouped.values()], dtype=np.float64)
        lo = np.array([min(r.t_min_c for r in g) for g in grouped.values()], dtype=np.float64)
        out += [(Stat.MAX, xs, hi), (Stat.MIN, xs, lo)]
    if free:
        top = [max(_steady(r) for r in g) for g in grouped.values()]
        bottom = [min(_steady(r) for r in g) for g in grouped.values()]
        out.append((Stat.STEADY, xs, np.array(top, dtype=np.float64)))
        out.append((Stat.STEADY, xs, np.array(bottom, dtype=np.float64)))
    else:
        first = [_steady(min(g, key=lambda r: r.branch)) for g in grouped.values()]
        out.append((Stat.STEADY, xs, np.array(first, dtype=np.float64)))
    return out


def sweep_figure(ctx: ChartContext, case: Case, rows: Sequence[CaseRow], beta: float | None) -> Figure:
    """Figure (b) of a case, for one beta of a duty sweep or for the whole case.

    Inputs: ctx (ChartContext); case (Case); rows (Sequence[CaseRow]): the case table;
        beta (float | None): the beta of a duty-sweep file, None otherwise.
    Outputs: Figure (not saved).
    """
    duty_axis = is_duty_sweep(case)
    if beta is not None:
        rows = [r for r in rows if r.beta_deg is not None and abs(r.beta_deg - beta) <= _SAME]
    cyclic = case.kind is CaseKind.CYCLIC_SWEEP
    free = ctx.environment.attitude.kind is AttitudeKind.FREE
    off = is_off_schedule(rows[0].schedule) if rows else False
    coatings = coating_styles(ctx.study, [r.coating for r in rows])
    panels = panel_nodes(ctx, [r.node for r in rows])
    n_rows, n_cols = panel_grid(len(panels))
    fig = new_figure(n_rows, n_cols)
    for index, (ax, panel) in enumerate(zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)):
        for coating in coatings:
            mine = [r for r in rows if r.coating == coating.id and r.node == panel.id]
            for stat, x, y in sweep_lines(mine, duty_axis, cyclic, free):
                line = ax.plot(x, y, color=coating.color, linestyle=stat_linestyle(stat), linewidth=VALUE_WIDTH, marker="o", markersize=2.5)[0]
                line.set_gid(f"value:{coating.id}:{stat.value}")
        add_limits(ax, panel.limits, off, ctx.study)
        ax.set_title(panel.label, fontsize=LABEL_SIZE + 1)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE)
        ax.set_xlabel("duty (percent)" if duty_axis else "beta (deg)", fontsize=LABEL_SIZE)
    extra_parts = [] if beta is None else [point_name(None, beta, None)]
    if free:
        extra_parts.append("warmest and coldest orientation")
    title = chart_title(ctx.environment.name, case_label(case), ctx.life, ctx.quick, ", ".join(extra_parts))
    set_title(fig, title)
    stats = [Stat.MAX, Stat.MIN, Stat.STEADY] if cyclic else [Stat.STEADY]
    add_legend(fig, coatings, stats, off and ctx.study.guideline is not None)
    return fig


def has_orientation_chart(ctx: ChartContext, case: Case) -> bool:
    """True when (b2) is drawn. Inputs: ctx (ChartContext); case (Case). Outputs: bool."""
    return has_grid(case) and ctx.environment.attitude.kind is AttitudeKind.FREE


def orientation_chart_name(case: str) -> str:
    """File name of (b2). Inputs: case (str). Outputs: str."""
    return f"orientations_{case}.png"


def placement_matrix(placement: Placement) -> FloatArray:
    """Rotation from payload body axes to site axes.

    Inputs: placement (Placement): rotations applied in order. Outputs: FloatArray (3, 3).
    """
    matrix = np.eye(3)  # np.ndarray[float64, (3, 3)]
    for move in placement.rotate:
        axis = np.array(move.axis.vector, dtype=np.float64)  # np.ndarray[float64, (3,)]
        matrix = rotation_about_axis(axis, math.radians(move.angle_deg)) @ matrix
    return matrix


def _axis_word(vector: FloatArray) -> str:
    """LVLH direction name of a unit vector, ``near`` when not on an axis."""
    index = int(np.argmax(np.abs(vector)))
    positive = vector[index] > 0.0
    word = _LVLH_NAMES[index][0 if positive else 1]
    return word if abs(vector[index]) > 1.0 - 1e-6 else f"near {word}"


def orientation_label(orientation: int, placement: Placement) -> str:
    """Where the payload +z and +x point in LVLH for an orientation.

    Inputs: orientation (int): index into ``axis_aligned_rotations()`` (site to LVLH);
        placement (Placement): payload body to site.
    Outputs: str, e.g. ``z nadir, x ram``.
    """
    to_lvlh = axis_aligned_rotations()[orientation] @ placement_matrix(placement)
    return f"z {_axis_word(to_lvlh[:, 2])}, x {_axis_word(to_lvlh[:, 0])}"


def _range(rows: Sequence[CaseRow], cyclic: bool) -> tuple[float, float]:
    """Lowest and highest value of some rows (see module docstring)."""
    if cyclic:
        return min(r.t_min_c for r in rows), max(r.t_max_c for r in rows)
    values = [_steady(r) for r in rows]
    return min(values), max(values)


def orientation_figure(ctx: ChartContext, case: Case, rows: Sequence[CaseRow]) -> Figure:
    """Figure (b2) of a case.

    Inputs: ctx (ChartContext); case (Case); rows (Sequence[CaseRow]): the case table.
    Outputs: Figure (not saved).
    """
    cyclic = case.kind is CaseKind.CYCLIC_SWEEP
    off = is_off_schedule(rows[0].schedule) if rows else False
    orientations = sorted({r.orientation for r in rows if r.orientation is not None})
    labels = [orientation_label(k, ctx.environment.placement) for k in orientations]
    coatings = coating_styles(ctx.study, [r.coating for r in rows])
    panels = panel_nodes(ctx, [r.node for r in rows])
    n_rows, n_cols = panel_grid(len(panels), 2)
    fig = new_figure(n_rows, n_cols, width_in=6.0, panel_h_in=4.2, hspace=1.1)
    width = 0.7 / max(len(coatings), 1)
    for index, (ax, panel) in enumerate(zip(panel_axes(fig, n_rows, n_cols, len(panels)), panels, strict=True)):
        for c_index, coating in enumerate(coatings):
            offset = (c_index - (len(coatings) - 1) / 2.0) * width
            xs: list[float] = []
            lows: list[float] = []
            highs: list[float] = []
            for position, orientation in enumerate(orientations):
                mine = [r for r in rows if r.coating == coating.id and r.node == panel.id and r.orientation == orientation]
                if mine:
                    low, high = _range(mine, cyclic)
                    xs.append(position + offset)
                    lows.append(low)
                    highs.append(high)
            if xs:
                ax.vlines(xs, lows, highs, colors=coating.color, linewidth=3.0, gid=f"range:{coating.id}")
        add_limits(ax, panel.limits, off, ctx.study)
        ax.set_title(panel.label, fontsize=LABEL_SIZE + 1)
        ax.set_xticks(range(len(orientations)), labels, rotation=90, fontsize=LABEL_SIZE - 2)
        if index % n_cols == 0:
            ax.set_ylabel("deg C", fontsize=LABEL_SIZE)
    title = chart_title(ctx.environment.name, case_label(case), ctx.life, ctx.quick, "range over beta per orientation")
    set_title(fig, title)
    add_legend(fig, coatings, [], off and ctx.study.guideline is not None)
    return fig
