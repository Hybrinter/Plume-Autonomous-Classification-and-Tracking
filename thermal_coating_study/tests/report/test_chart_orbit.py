"""Tests of chart (b), temperature against time, on the synthetic run folder."""

import re
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from tcs.report.chart_orbit import orbit_figure, true_spans
from tcs.report.plot import load_run_view
from tcs.report.tables import case_dir, history_path, read_history
from tests.report.run_folder import ORBIT_COLD, ORBIT_HOT, SETTLE, history_of, summary_rows

JUDGING = re.compile(r"\b(pass\w*|fail\w*|ok|violat\w*|exceed\w*|good|bad|unsafe|safe)\b", re.I)
LABELS = ["SWIR lens", "Visible camera", "Jetson"]
NODE_OF = {"SWIR lens": "swir_lens", "Visible camera": "vis_camera", "Jetson": "jetson"}


def _figure(run_dir: Path, case: str, all_nodes: bool = False) -> Figure:
    """Build the history chart of one case."""
    history = read_history(history_path(case_dir(run_dir, case)))
    fig = orbit_figure(load_run_view(run_dir, all_nodes), case, history)
    assert fig is not None
    return fig


def _gid(ax: Axes, gid: str) -> list[float]:
    """y values of the horizontal lines of an axes with a gid (first point of each)."""
    return [float(np.asarray(ln.get_ydata())[0]) for ln in ax.lines if ln.get_gid() == gid]


def _spans(ax: Axes, gid: str) -> list[tuple[float, float]]:
    """x extents of the bands of an axes with a gid."""
    out = []
    for patch in ax.patches:
        if patch.get_gid() == gid:
            assert isinstance(patch, Rectangle)
            out.append((patch.get_x(), patch.get_x() + patch.get_width()))
    return out


def _texts(fig: Figure) -> str:
    """All text of a figure, joined."""
    return " ".join(t.get_text() for t in fig.findobj(Text))


def test_orbit_case(synthetic_run_inputs: Path) -> None:
    """Panels, eclipse spans from sunlit, limits of the regime, orbit-mean state, mode bar."""
    fig = _figure(synthetic_run_inputs, ORBIT_HOT)
    assert [ax.get_title() for ax in fig.axes] == LABELS
    history = history_of(ORBIT_HOT)
    x = np.array([row.t_s for row in history.rows]) / 60.0
    sunlit = np.array([row.sunlit for row in history.rows])
    expected = true_spans(x, ~sunlit)
    assert len(expected) == 1
    rows = {r.node: r for r in summary_rows() if r.case == ORBIT_HOT}
    for ax in fig.axes:
        node = NODE_OF[ax.get_title()]
        spans = _spans(ax, "eclipse")
        assert len(spans) == 1 and spans[0] == pytest.approx(expected[0])
        assert _spans(ax, "mode")
        assert _gid(ax, "limit:hot") == [rows[node].limit_hot_c]
        assert _gid(ax, "limit:cold") == [rows[node].limit_cold_c]
        assert _gid(ax, "mean_state") == [rows[node].t_orbit_mean_c]
        assert not _gid(ax, "guideline:min")
        assert ax.get_xlabel() == "minutes from orbit noon"
    title = fig.get_suptitle()
    assert "on_facility" in title and ORBIT_HOT in title and "images at half duty" in title
    assert not JUDGING.search(_texts(fig))


def test_survival_case_limits(synthetic_run_inputs: Path) -> None:
    """The off orbit draws the survival limits and the guideline; Jetson has no limit."""
    fig = _figure(synthetic_run_inputs, ORBIT_COLD)
    by_title = {ax.get_title(): ax for ax in fig.axes}
    camera = by_title["Visible camera"]
    assert _gid(camera, "limit:cold") == [-25.0] and _gid(camera, "limit:hot") == [60.0]
    jetson = by_title["Jetson"]
    assert not _gid(jetson, "limit:cold") and not _gid(jetson, "limit:hot")
    for ax in fig.axes:
        assert len(_gid(ax, "guideline:min")) == 1 and len(_gid(ax, "guideline:max")) == 1
        assert not _spans(ax, "mode")


def test_transient_with_history(synthetic_run_inputs: Path) -> None:
    """A transient: hours from the start, eclipse every orbit, no orbit-mean state."""
    fig = _figure(synthetic_run_inputs, SETTLE)
    for ax in fig.axes:
        assert ax.get_xlabel() == "hours from start"
        assert len(_spans(ax, "eclipse")) == 8
        assert not _gid(ax, "mean_state")
        assert _gid(ax, "limit:hot")


def test_without_input_copies(synthetic_run: Path) -> None:
    """Without the copies: ids as labels, no mode bar, limits from the summary still drawn."""
    fig = _figure(synthetic_run, ORBIT_HOT)
    assert [ax.get_title() for ax in fig.axes] == ["jetson", "vis_camera", "swir_lens"]
    for ax in fig.axes:
        assert not _spans(ax, "mode")
        assert _gid(ax, "limit:hot")
    every = _figure(synthetic_run, ORBIT_HOT, all_nodes=True)
    assert [ax.get_title() for ax in every.axes][-1] == "tray"


def test_true_spans() -> None:
    """Step-semantics spans."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mask = np.array([True, True, False, True, True])
    assert true_spans(x, mask) == [(0.0, 2.0), (3.0, 4.0)]
