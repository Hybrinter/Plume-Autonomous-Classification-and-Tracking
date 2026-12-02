"""Tests of chart (c), per-orbit peaks against orbit number, on the synthetic run folder."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from tcs.report.chart_settle import settle_figure, settle_orbit
from tcs.report.plot import load_run_view
from tcs.report.tables import PeakRow, case_dir, peaks_path, read_peaks
from tests.report.run_folder import CASES, GRAPH, POWER_LOSS, SETTLE, build_run, peak_rows

NODE_OF = {"SWIR lens": "swir_lens", "Visible camera": "vis_camera", "Jetson": "jetson"}


def _figure(run_dir: Path, case: str) -> Figure:
    """Build the peaks chart of one case."""
    peaks = read_peaks(peaks_path(case_dir(run_dir, case)))
    fig = settle_figure(load_run_view(run_dir, False), case, peaks)
    assert fig is not None
    return fig


def _ys(ax: Axes, gid: str) -> list[float]:
    """First y value of each line of an axes with a gid."""
    return [float(np.asarray(ln.get_ydata())[0]) for ln in ax.lines if ln.get_gid() == gid]


def _xs(ax: Axes, gid: str) -> list[float]:
    """First x value of each line of an axes with a gid."""
    return [float(np.asarray(ln.get_xdata())[0]) for ln in ax.lines if ln.get_gid() == gid]


def _band(ax: Axes, gid: str) -> list[tuple[float, float]]:
    """y extents of the bands of an axes with a gid."""
    out = []
    for patch in ax.patches:
        if patch.get_gid() == gid:
            assert isinstance(patch, Rectangle)
            out.append((patch.get_y(), patch.get_y() + patch.get_height()))
    return out


def _expected_entry(node: str) -> int | None:
    """Settling orbit of a node, by a direct scan from the first orbit."""
    mine = [row for row in peak_rows(SETTLE) if row.node == node]
    for row in mine:
        if all(later.settled for later in mine if later.orbit >= row.orbit):
            return row.orbit
    return None


def test_until_settled(synthetic_run_inputs: Path) -> None:
    """References at orbit value minus distance, tolerance bands, settle mark per node."""
    fig = _figure(synthetic_run_inputs, SETTLE)
    assert list(NODE_OF) == [ax.get_title() for ax in fig.axes]
    rows = peak_rows(SETTLE)
    for ax in fig.axes:
        node = NODE_OF[ax.get_title()]
        mine = [row for row in rows if row.node == node]
        assert len(_ys(ax, "peak:max")) == 1 and len(_ys(ax, "peak:min")) == 1
        for row in mine:
            assert row.d_max_k is not None and row.d_min_k is not None
            assert _ys(ax, "reference:max")[0] == pytest.approx(row.t_max_c - row.d_max_k, abs=2e-3)
            assert _ys(ax, "reference:min")[0] == pytest.approx(row.t_min_c - row.d_min_k, abs=2e-3)
        ref_max = _ys(ax, "reference:max")[0]
        assert _band(ax, "tolerance:max") == [pytest.approx((ref_max - 0.1, ref_max + 0.1))]
        ref_min = _ys(ax, "reference:min")[0]
        assert _band(ax, "tolerance:min") == [pytest.approx((ref_min - 0.1, ref_min + 0.1))]
        entry = _expected_entry(node)
        assert entry is not None and _xs(ax, "settle") == [float(entry)]
    assert "orbit" == fig.axes[0].get_xlabel()


def test_set_duration_has_no_reference(synthetic_run_inputs: Path) -> None:
    """A set-duration run shows the peaks only."""
    fig = _figure(synthetic_run_inputs, POWER_LOSS)
    for ax in fig.axes:
        assert _ys(ax, "peak:max") and _ys(ax, "peak:min")
        assert not _ys(ax, "reference:max") and not _xs(ax, "settle")
        assert not _band(ax, "tolerance:max") and not _band(ax, "tolerance:min")


def test_no_band_without_configs(tmp_path: Path) -> None:
    """Without the configuration copy the references are drawn without a band."""
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir, inputs=True)
    shutil.rmtree(run_dir / "input" / "configs")
    fig = _figure(run_dir, SETTLE)
    for ax in fig.axes:
        assert _ys(ax, "reference:max") and _xs(ax, "settle")
        assert not _band(ax, "tolerance:max")


def test_settle_orbit_rule() -> None:
    """First orbit from which settled stays true; a node that leaves takes the last entry."""

    def rows(flags: list[bool | None]) -> list[PeakRow]:
        """Peak rows of one node with the given settled flags."""
        return [PeakRow(i + 1, "n", 1.0, 0.0, 0.0, 0.0, f) for i, f in enumerate(flags)]

    assert settle_orbit(rows([False, True, True])) == 2
    assert settle_orbit(rows([True, False, True, True])) == 3
    assert settle_orbit(rows([True, True, False])) is None
    assert settle_orbit(rows([None, None])) is None
    assert settle_orbit(list(reversed(rows([False, True, True])))) == 2
