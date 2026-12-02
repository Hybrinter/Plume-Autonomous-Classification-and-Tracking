"""Tests of chart (a), the margins chart, on the synthetic run folder."""

from pathlib import Path

import pytest
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from tcs.report.chart_margins import margins_chart_name, margins_figure
from tcs.report.limits import Regime
from tcs.report.plot import load_run_view
from tcs.report.tables import MarginRow, margins_path, read_margins
from tests.report.run_folder import CASES, ENVIRONMENT, GRAPH

LABELS = ["SWIR lens", "Visible camera", "Jetson"]


def _line(ax: Axes, gid: str) -> Line2D | None:
    """The line of an axes with a gid, or None."""
    return next((ln for ln in ax.lines if ln.get_gid() == gid), None)


def _bar(ax: Axes, gid: str) -> Rectangle:
    """The bar of an axes with a gid."""
    found = [p for p in ax.patches if p.get_gid() == gid]
    assert len(found) == 1 and isinstance(found[0], Rectangle)
    return found[0]


def _rows(run_dir: Path) -> list[MarginRow]:
    """Rows of margins.csv."""
    return read_margins(margins_path(run_dir))


def test_panels_and_positions(synthetic_run_inputs: Path) -> None:
    """One panel per regime; one position per node with a limit, labelled in graph order."""
    view = load_run_view(synthetic_run_inputs, False)
    fig = margins_figure(view, ENVIRONMENT, _rows(synthetic_run_inputs))
    assert fig is not None
    assert [ax.get_title() for ax in fig.axes] == ["operating regime", "survival regime"]
    for ax in fig.axes:
        assert [t.get_text() for t in ax.get_yticklabels()] == LABELS
    title = fig.get_suptitle()
    assert GRAPH in title and CASES in title and ENVIRONMENT in title
    assert margins_chart_name(ENVIRONMENT) == "margins_on_facility.png"
    every = margins_figure(load_run_view(synthetic_run_inputs, True), ENVIRONMENT,
                           _rows(synthetic_run_inputs))  # fmt: skip
    assert every is not None
    assert [t.get_text() for t in every.axes[0].get_yticklabels()] == [*LABELS, "Transfer tray"]


def test_ids_without_input_copies(synthetic_run: Path) -> None:
    """Without the graph copy the nodes with limit cells are drawn, labelled by id."""
    fig = margins_figure(load_run_view(synthetic_run, False), ENVIRONMENT, _rows(synthetic_run))
    assert fig is not None
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == ["jetson", "vis_camera", "swir_lens"]


def test_range_bounds_and_limits(synthetic_run_inputs: Path) -> None:
    """Bars span the repeating-orbit range; marks sit at the bounds and the limits."""
    rows = _rows(synthetic_run_inputs)
    fig = margins_figure(load_run_view(synthetic_run_inputs, False), ENVIRONMENT, rows)
    assert fig is not None
    axes = {Regime.OPERATING: fig.axes[0], Regime.SURVIVAL: fig.axes[1]}
    checked = 0
    for row in rows:
        if row.node == "tray":
            continue
        ax = axes[row.regime]
        assert row.peak_min_c is not None and row.peak_max_c is not None
        bar = _bar(ax, f"range:{row.node}")
        assert bar.get_x() == pytest.approx(row.peak_min_c)
        assert bar.get_x() + bar.get_width() == pytest.approx(row.peak_max_c)
        for name, value in (
            ("bound:hot", row.bound_hot_c), ("bound:cold", row.bound_cold_c),
            ("limit:hot", row.limit_hot_c), ("limit:cold", row.limit_cold_c),
        ):  # fmt: skip
            line = _line(ax, f"{name}:{row.node}")
            if value is None:
                assert line is None
            else:
                assert line is not None
                assert list(line.get_xdata()) == pytest.approx([value] * len(line.get_xdata()))
                checked += 1
    assert checked > 10
    survival = axes[Regime.SURVIVAL]
    assert _line(survival, "limit:hot:jetson") is None
    assert _line(survival, "bound:hot:jetson") is None
    assert _line(survival, "bound:cold:jetson") is not None


def test_no_drawable_node(synthetic_run: Path) -> None:
    """An environment without a row gives no figure."""
    assert margins_figure(load_run_view(synthetic_run, False), "worksite",
                          _rows(synthetic_run)) is None  # fmt: skip
