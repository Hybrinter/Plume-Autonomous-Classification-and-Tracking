"""Tests of the shared chart style and of the chart module sources."""

import re
from pathlib import Path

from tcs.report.style import (
    BOUND_COLOR,
    COLD_COLOR,
    ECLIPSE_COLOR,
    GUIDELINE_COLOR,
    HOT_COLOR,
    MODE_COLOR,
    RANGE_COLOR,
    REFERENCE_COLOR,
    TEMP_COLOR,
    TOLERANCE_COLOR,
    Stat,
    chart_title,
    guideline_style,
    limit_color,
    new_figure,
    panel_grid,
    save_figure,
    stat_linestyle,
)

REPORT = Path(__file__).resolve().parents[2] / "tcs" / "report"
CHART_MODULES = (
    "plot.py",
    "style.py",
    "chart_common.py",
    "chart_orbit.py",
    "chart_margins.py",
    "chart_settle.py",
)
OLD_WORDS = re.compile(r"coating|quick|sweep|\bbars\b", re.I)


def test_value_line_styles() -> None:
    """Largest solid, smallest dashed, orbit-mean state dotted."""
    assert stat_linestyle(Stat.MAX) == "-"
    assert stat_linestyle(Stat.VALUE) == "-"
    assert stat_linestyle(Stat.MIN) == "--"
    assert stat_linestyle(Stat.MEAN_STATE) == ":"


def test_role_colours() -> None:
    """One distinct colour per role; limits red hot and blue cold; guideline grey dash-dot."""
    assert limit_color(True) == HOT_COLOR and limit_color(False) == COLD_COLOR
    assert guideline_style() == (GUIDELINE_COLOR, "-.")
    roles = [TEMP_COLOR, BOUND_COLOR, RANGE_COLOR, HOT_COLOR, COLD_COLOR, REFERENCE_COLOR,
             TOLERANCE_COLOR, GUIDELINE_COLOR, ECLIPSE_COLOR, MODE_COLOR]  # fmt: skip
    assert len(set(roles)) == len(roles)


def test_panel_grid_and_title() -> None:
    """Grid shape; title names graph, case file, environment, then the wrapped case line."""
    assert panel_grid(8) == (3, 3)
    assert panel_grid(2) == (1, 2)
    assert panel_grid(8, 2) == (4, 2)
    assert chart_title("baseline", "smoke", "transfer", "", 8.0) == "baseline | smoke | transfer"
    long_case = "tr_cooldown: " + "The payload cools from 20 C on the transfer tray. " * 4
    title = chart_title("baseline", "smoke", "transfer", long_case, 4.2)
    lines = title.split("\n")
    assert lines[0] == "baseline | smoke | transfer"
    assert len(lines) > 2 and all(len(line) <= 63 for line in lines[1:])
    assert " ".join(lines[1:]) == long_case.strip()


def test_save_is_deterministic(tmp_path: Path) -> None:
    """Same figure, same PNG bytes, 150 dpi, no software string."""
    paths = []
    for name in ("a.png", "b.png"):
        fig = new_figure(1, 1)
        ax = fig.add_subplot(1, 1, 1)
        ax.plot([0.0, 1.0], [2.0, 3.0])
        paths.append(save_figure(fig, tmp_path / name))
    data = paths[0].read_bytes()
    assert data and data == paths[1].read_bytes()
    assert b"matplotlib" not in data.lower()
    assert fig.dpi == 150


def test_no_old_words_in_chart_modules() -> None:
    """No coating, quick, sweep or bars identifier or word is left in the chart code."""
    for name in CHART_MODULES:
        text = (REPORT / name).read_text(encoding="utf-8")
        assert not OLD_WORDS.search(text), name
    assert not (REPORT / "chart_sweep.py").exists()
    assert not (REPORT / "chart_bars.py").exists()
    assert not (REPORT / "chart_time.py").exists()
