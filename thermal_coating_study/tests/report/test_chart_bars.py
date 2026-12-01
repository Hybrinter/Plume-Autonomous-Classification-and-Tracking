"""Tests of chart (c), coating comparison bars, on the synthetic run folder."""

import re
from pathlib import Path

import pytest
from matplotlib.figure import Figure
from matplotlib.text import Text
from tcs.inputs.env_schema import BarSpec
from tcs.report.chart_bars import bars_chart_name, bars_figure
from tcs.report.plot import RunInputs, chart_context, read_case_tables
from tcs.report.tables import CaseRow, life_dir

JUDGING = re.compile(r"\b(pass\w*|fail\w*|ok|violat\w*|exceed\w*|good|bad|unsafe|safe)\b", re.I)


def _spec(inputs: RunInputs, env: str, bar_id: str) -> BarSpec:
    """A bars entry of an input copy."""
    return next(b for b in inputs.environments[env].bars if b.id == bar_id)


def _tables(run_template: Path, inputs: RunInputs, env: str, life: str) -> dict[str, list[CaseRow]]:
    """Case tables of an environment and life."""
    return read_case_tables(life_dir(run_template, env, life), inputs.environments[env])


def _texts(fig: Figure) -> str:
    """All text of a figure, joined."""
    return " ".join(t.get_text() for t in fig.findobj(Text))


def test_two_panels_values_and_ticks(run_template: Path, run_inputs: RunInputs) -> None:
    """Hot and cold panels; one bar per coating and node; value printed; limit tick."""
    ctx = chart_context(run_inputs, "on_facility", "eol", False)
    tables = _tables(run_template, run_inputs, "on_facility", "eol")
    fig = bars_figure(ctx, _spec(run_inputs, "on_facility", "steady"), tables)
    assert fig is not None
    hot_ax, cold_ax = fig.axes
    assert "highest maximum" in hot_ax.get_title() and "lowest minimum" in cold_ax.get_title()
    hot_bars = [p for p in hot_ax.patches if (p.get_gid() or "").startswith("bar:")]
    assert len(hot_bars) == 32
    jetson_az93 = next(p for p in hot_bars if p.get_gid() == "bar:az93:jetson")
    expected = max(
        r.t_max_c for r in tables["steady_hot"] if r.coating == "az93" and r.node == "jetson"
    )
    assert jetson_az93.get_height() == pytest.approx(expected)  # type: ignore[attr-defined]
    assert f"{expected:.1f}" in [t.get_text() for t in hot_ax.texts]
    assert all(t.get_bbox_patch() is not None and t.get_zorder() > 2 for t in hot_ax.texts)
    assert jetson_az93.get_facecolor()[:3] == pytest.approx((0.0, 0x72 / 255, 0xB2 / 255))
    ticks = {c.get_gid(): c for c in hot_ax.collections if (c.get_gid() or "").startswith("tick:")}
    assert len(ticks) == 32
    jetson_tick = ticks["tick:az93:jetson"].get_segments()[0]  # type: ignore[attr-defined]
    assert jetson_tick[0][1] == pytest.approx(90.0)
    cold_ticks = {
        c.get_gid(): c for c in cold_ax.collections if (c.get_gid() or "").startswith("tick:")
    }
    lens_tick = cold_ticks["tick:az93:swir_lens"].get_segments()[0]  # type: ignore[attr-defined]
    assert lens_tick[0][1] == pytest.approx(-20.0)
    assert "tick:az93:kick_port_jetson" not in cold_ticks
    assert not any(ln for ln in hot_ax.lines if (ln.get_gid() or "").startswith("guideline"))
    title = fig.get_suptitle()
    assert "on_facility" in title and "On-facility, steady states" in title and "eol" in title
    assert not JUDGING.search(_texts(fig))


def test_empty_list_leaves_panel_out(run_template: Path, run_inputs: RunInputs) -> None:
    """An empty case list or cases without tables leave the panel out."""
    ctx = chart_context(run_inputs, "on_facility", "eol", False)
    tables = _tables(run_template, run_inputs, "on_facility", "eol")
    removed = bars_figure(ctx, _spec(run_inputs, "on_facility", "power_removed"), tables)
    assert removed is not None and len(removed.axes) == 1
    assert "lowest minimum" in removed.axes[0].get_title()
    ticks = [c.get_gid() for c in removed.axes[0].collections]
    assert "tick:az93:jetson" not in ticks
    assert "tick:az93:motor_stator" in ticks
    powered = bars_figure(ctx, _spec(run_inputs, "on_facility", "powered"), tables)
    assert powered is not None and len(powered.axes) == 1
    assert bars_figure(ctx, _spec(run_inputs, "on_facility", "steady"), {}) is None
    assert bars_chart_name("steady") == "bars_steady.png"
