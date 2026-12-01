"""Tests of chart (a), temperature against time, on the synthetic run folder."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from tcs.inputs.env_schema import Case
from tcs.report.chart_time import time_chart_name, time_figure, true_spans
from tcs.report.plot import RunInputs, chart_context
from tcs.report.style import save_figure
from tcs.report.tables import case_table_path, history_path, life_dir, read_case_table, read_history

JUDGING = re.compile(r"\b(pass\w*|fail\w*|ok|violat\w*|exceed\w*|good|bad|unsafe|safe)\b", re.I)
LIMIT_LABELS = [
    "Visible lens, front element", "Visible lens, barrel", "SWIR lens", "Visible camera",
    "SWIR camera", "Motor stator", "Port kickplate under the Jetson", "Jetson",
]  # fmt: skip
COLORS = {"az93": "#0072b2", "azw_la2": "#cc79a7", "silver_teflon_10mil": "#e69f00",
          "silver_teflon_5mil": "#009e73"}  # fmt: skip


def _gids(ax: Axes, prefix: str) -> list[str]:
    """Gids of the axes' artists that start with ``prefix``."""
    artists = [*ax.lines, *ax.patches, *ax.collections]
    return [a.get_gid() or "" for a in artists if (a.get_gid() or "").startswith(prefix)]


def _texts(fig: Figure) -> str:
    """All text of a figure, joined."""
    return " ".join(t.get_text() for t in fig.findobj(Text))


def _case(inputs: RunInputs, env: str, case_id: str) -> Case:
    """A case of an input copy."""
    return next(c for c in inputs.environments[env].cases if c.id == case_id)


def _figure(
    run_template: Path, run_inputs: RunInputs, case_id: str, point: str, all_nodes: bool = False
) -> Figure:  # noqa: E501
    """Build one on_facility eol time chart."""
    ctx = chart_context(run_inputs, "on_facility", "eol", all_nodes)
    life = life_dir(run_template, "on_facility", "eol")
    rows = read_case_table(case_table_path(life, case_id))
    history = read_history(history_path(life, case_id, point))
    return time_figure(ctx, _case(run_inputs, "on_facility", case_id), point, history, rows)


def test_one_orbit_chart(run_template: Path, run_inputs: RunInputs) -> None:
    """Panels, lines, styles, colours, limits, eclipse, imaging, title."""
    fig = _figure(run_template, run_inputs, "hot", "beta+0")
    assert [ax.get_title() for ax in fig.axes] == LIMIT_LABELS
    for ax in fig.axes:
        values = [ln for ln in ax.lines if (ln.get_gid() or "").endswith(":VALUE")]
        steady = [ln for ln in ax.lines if (ln.get_gid() or "").endswith(":STEADY")]
        assert len(values) == 4 and len(steady) == 4
        assert {ln.get_linestyle() for ln in values} == {"-"}
        assert {ln.get_linestyle() for ln in steady} == {":"}
        assert [ln.get_color() for ln in values] == list(COLORS.values())
        assert _gids(ax, "eclipse") and _gids(ax, "imaging")
        assert not _gids(ax, "guideline")
    camera = fig.axes[LIMIT_LABELS.index("Visible camera")]
    assert sorted(_gids(camera, "limit:")) == sorted(
        ["limit:COLD_SURVIVAL", "limit:COLD_OPERATING", "limit:HOT_OPERATING", "limit:HOT_SURVIVAL"]
    )
    lens = fig.axes[LIMIT_LABELS.index("SWIR lens")]
    assert sorted(_gids(lens, "limit:")) == ["limit:COLD_SURVIVAL", "limit:HOT_SURVIVAL"]
    title = fig.get_suptitle()
    assert "on_facility" in title and "Imaging at 50 percent duty, hot flux set" in title
    assert "eol" in title and "beta+0" in title and "quick" not in title
    assert fig.axes[0].get_xlabel() == "minutes from orbit noon"
    assert not JUDGING.search(_texts(fig))


def test_guideline_only_in_off_case(run_template: Path, run_inputs: RunInputs) -> None:
    """The off case draws the guideline (min and max); no imaging bar."""
    fig = _figure(run_template, run_inputs, "off_operating", "beta-75")
    for ax in fig.axes:
        assert sorted(_gids(ax, "guideline")) == ["guideline:max", "guideline:min"]
        assert not _gids(ax, "imaging")
    assert not JUDGING.search(_texts(fig))


def test_transient_charts(run_template: Path, run_inputs: RunInputs) -> None:
    """Transients: hours, no eclipse, no steady lines; guideline only when off."""
    loss = _figure(run_template, run_inputs, "power_loss", "run")
    on = _figure(run_template, run_inputs, "power_on", "run")
    for fig in (loss, on):
        for ax in fig.axes:
            assert ax.get_xlabel() == "hours from start"
            assert not _gids(ax, "eclipse")
            assert not [ln for ln in ax.lines if (ln.get_gid() or "").endswith(":STEADY")]
            assert len([ln for ln in ax.lines if (ln.get_gid() or "").endswith(":VALUE")]) == 4
        assert not JUDGING.search(_texts(fig))
    assert all(_gids(ax, "guideline") for ax in loss.axes)
    assert not any(_gids(ax, "guideline") for ax in on.axes)
    assert "Power restored" in on.get_suptitle()


def test_all_nodes(run_template: Path, run_inputs: RunInputs) -> None:
    """all_nodes gives every payload node a panel, in graph order."""
    fig = _figure(run_template, run_inputs, "hot", "beta+0", all_nodes=True)
    labels = [ax.get_title() for ax in fig.axes]
    assert len(labels) == 16
    assert labels[0] == "Visible lens, front element" and labels[-1] == "Lens cover"


def test_quick_title(run_template: Path, run_inputs: RunInputs) -> None:
    """A quick run says so in the title."""
    fig = _figure(run_template, replace(run_inputs, quick=True), "hot", "beta+0")
    assert fig.get_suptitle().endswith("| quick")


def test_saved_png_is_deterministic(
    run_template: Path, run_inputs: RunInputs, tmp_path: Path
) -> None:  # noqa: E501
    """Two builds of the same chart give the same non-empty bytes."""
    name = time_chart_name("hot", "beta+0")
    assert name == "time_hot__beta+0.png"
    first = save_figure(_figure(run_template, run_inputs, "hot", "beta+0"), tmp_path / "1" / name)
    second = save_figure(_figure(run_template, run_inputs, "hot", "beta+0"), tmp_path / "2" / name)
    assert first.stat().st_size > 10_000
    assert first.read_bytes() == second.read_bytes()


def test_true_spans() -> None:
    """Step-semantics spans."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    mask = np.array([True, True, False, True, True])
    assert true_spans(x, mask) == [(0.0, 2.0), (3.0, 4.0)]
