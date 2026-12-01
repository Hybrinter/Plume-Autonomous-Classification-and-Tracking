"""Tests of charts (b) and (b2) on the synthetic run folder."""

import re
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from tcs.inputs.env_schema import Case, Placement
from tcs.report.chart_sweep import (
    has_orientation_chart,
    orientation_figure,
    orientation_label,
    sweep_figure,
    sweep_targets,
)
from tcs.report.plot import RunInputs, chart_context
from tcs.report.tables import CaseRow, case_table_path, life_dir, read_case_table

JUDGING = re.compile(r"\b(pass\w*|fail\w*|ok|violat\w*|exceed\w*|good|bad|unsafe|safe)\b", re.I)
IDENTITY = Placement((0.0, 0.0, 0.0), (), None)  # type: ignore[arg-type]


def _value_lines(ax: Axes, stat: str) -> list[str]:
    """Line styles of the value lines of one statistic."""
    return [str(ln.get_linestyle()) for ln in ax.lines if (ln.get_gid() or "").endswith(f":{stat}")]


def _guides(ax: Axes) -> int:
    """Number of guideline lines."""
    return len([ln for ln in ax.lines if (ln.get_gid() or "").startswith("guideline")])


def _texts(fig: Figure) -> str:
    """All text of a figure, joined."""
    return " ".join(t.get_text() for t in fig.findobj(Text))


def _load(
    run_template: Path, inputs: RunInputs, env: str, life: str, case_id: str
) -> tuple[Case, list[CaseRow]]:  # noqa: E501
    """A case and its table."""
    case = next(c for c in inputs.environments[env].cases if c.id == case_id)
    path = case_table_path(life_dir(run_template, env, life), case_id)
    return case, (read_case_table(path) if path.is_file() else [])


def test_steady_beta_sweep(run_template: Path, run_inputs: RunInputs) -> None:
    """Station steady sweep: one dotted line per coating; no guideline for idle."""
    ctx = chart_context(run_inputs, "on_facility", "eol", False)
    case, rows = _load(run_template, run_inputs, "on_facility", "eol", "steady_cold")
    assert sweep_targets(case, rows) == [("sweep_steady_cold.png", None)]
    fig = sweep_figure(ctx, case, rows, None)
    assert len(fig.axes) == 8
    for ax in fig.axes:
        assert _value_lines(ax, "STEADY") == [":"] * 4
        assert not _value_lines(ax, "MAX") and _guides(ax) == 0
        assert ax.get_xlabel() == "beta (deg)"
        x = ax.lines[0].get_xdata()
        assert list(x) == [-75.0, 0.0, 75.0]  # type: ignore[arg-type]
    assert "Steady state, idle, cold flux set" in fig.get_suptitle()
    assert not JUDGING.search(_texts(fig))


def test_cyclic_sweep_off(run_template: Path, run_inputs: RunInputs) -> None:
    """Cyclic sweep: maximum solid, minimum dashed, steady dotted; guideline when off."""
    ctx = chart_context(run_inputs, "on_facility", "eol", False)
    case, rows = _load(run_template, run_inputs, "on_facility", "eol", "off_operating")
    fig = sweep_figure(ctx, case, rows, None)
    for ax in fig.axes:
        assert _value_lines(ax, "MAX") == ["-"] * 4
        assert _value_lines(ax, "MIN") == ["--"] * 4
        assert _value_lines(ax, "STEADY") == [":"] * 4
        assert _guides(ax) == 2
    case, rows = _load(run_template, run_inputs, "on_facility", "eol", "hot")
    fig = sweep_figure(ctx, case, rows, None)
    assert all(_guides(ax) == 0 for ax in fig.axes)


def test_duty_sweep_one_file_per_beta(run_template: Path, run_inputs: RunInputs) -> None:
    """A duty list gives one chart per beta, x in percent."""
    ctx = chart_context(run_inputs, "on_facility", "eol", False)
    case, rows = _load(run_template, run_inputs, "on_facility", "eol", "steady_hot")
    targets = sweep_targets(case, rows)
    assert targets == [
        ("sweep_steady_hot__beta-75.png", -75.0),
        ("sweep_steady_hot__beta+0.png", 0.0),
    ]
    fig = sweep_figure(ctx, case, rows, 0.0)
    ax = fig.axes[0]
    assert ax.get_xlabel() == "duty (percent)"
    assert list(ax.lines[0].get_xdata()) == [0.0, 50.0, 100.0]  # type: ignore[arg-type]
    assert "beta+0" in fig.get_suptitle()


def test_free_environment_envelope(run_template: Path, run_inputs: RunInputs) -> None:
    """Free environment: warmest and coldest orientation lines; tray only with all_nodes."""
    ctx = chart_context(run_inputs, "transfer", "bol", False)
    case, rows = _load(run_template, run_inputs, "transfer", "bol", "steady_cold")
    fig = sweep_figure(ctx, case, rows, None)
    assert len(fig.axes) == 8
    for ax in fig.axes:
        lines = [ln for ln in ax.lines if (ln.get_gid() or "").endswith(":STEADY")]
        assert len(lines) == 8
        top, bottom = lines[0].get_ydata(), lines[1].get_ydata()
        assert all(t > b for t, b in zip(top, bottom, strict=True))  # type: ignore[call-overload]
        assert _guides(ax) == 2
    assert "warmest and coldest orientation" in fig.get_suptitle()
    every = sweep_figure(chart_context(run_inputs, "transfer", "bol", True), case, rows, None)
    assert len(every.axes) == 17 and every.axes[-1].get_title() == "Transfer tray"


def test_at_case_has_no_sweep(run_template: Path, run_inputs: RunInputs) -> None:
    """A cyclic sweep built from at points gets no (b) or (b2) chart."""
    ctx = chart_context(run_inputs, "transfer", "bol", False)
    case, rows = _load(run_template, run_inputs, "transfer", "bol", "orbit_cold")
    assert sweep_targets(case, rows) == []
    assert not has_orientation_chart(ctx, case)


def test_orientation_labels() -> None:
    """Orientation 0 is the identity: payload +z nadir, +x ram."""
    assert orientation_label(0, IDENTITY) == "z nadir, x ram"
    labels = {orientation_label(k, IDENTITY) for k in range(24)}
    assert len(labels) == 24


def test_orientation_chart(run_template: Path, run_inputs: RunInputs) -> None:
    """One range bar set per coating, 24 labelled orientations, limits drawn."""
    ctx = chart_context(run_inputs, "transfer", "bol", False)
    case, rows = _load(run_template, run_inputs, "transfer", "bol", "steady_cold")
    assert has_orientation_chart(ctx, case)
    assert not has_orientation_chart(chart_context(run_inputs, "on_facility", "eol", False), case)
    fig = orientation_figure(ctx, case, rows)
    for ax in fig.axes:
        ranges = [c for c in ax.collections if (c.get_gid() or "").startswith("range:")]
        assert len(ranges) == 4
        assert all(len(c.get_segments()) == 24 for c in ranges)  # type: ignore[attr-defined]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert len(labels) == 24 and labels[0] == "z nadir, x ram"
    lens = fig.axes[0]
    assert len([ln for ln in lens.lines if (ln.get_gid() or "").startswith("limit:")]) == 2
    assert not JUDGING.search(_texts(fig))
