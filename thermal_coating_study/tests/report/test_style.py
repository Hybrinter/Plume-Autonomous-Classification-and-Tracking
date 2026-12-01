"""Tests of the shared chart style."""

from pathlib import Path

from tcs.inputs.load import load_study
from tcs.report.limits import LimitKind
from tcs.report.style import (
    COLD_COLOR,
    GUIDELINE_COLOR,
    HOT_COLOR,
    Stat,
    chart_title,
    coating_color,
    coating_label,
    guideline_style,
    limit_style,
    new_figure,
    panel_grid,
    save_figure,
    stat_linestyle,
)

ROOT = Path(__file__).resolve().parents[2]


def test_value_line_styles() -> None:
    """Orbit maximum solid, minimum dashed, steady dotted."""
    assert stat_linestyle(Stat.MAX) == "-"
    assert stat_linestyle(Stat.MIN) == "--"
    assert stat_linestyle(Stat.STEADY) == ":"


def test_limit_styles() -> None:
    """Operating solid, survival dashed, hot red, cold blue, guideline grey."""
    assert limit_style(LimitKind.HOT_OPERATING) == (HOT_COLOR, "-")
    assert limit_style(LimitKind.HOT_SURVIVAL) == (HOT_COLOR, "--")
    assert limit_style(LimitKind.COLD_OPERATING) == (COLD_COLOR, "-")
    assert limit_style(LimitKind.COLD_SURVIVAL) == (COLD_COLOR, "--")
    assert guideline_style()[0] == GUIDELINE_COLOR


def test_coating_colours_from_study() -> None:
    """Coatings take colour and label from study.json."""
    study = load_study(ROOT / "study.json").value
    assert study is not None
    az93 = study.coatings[0]
    assert coating_color(az93, 0) == "#0072b2"
    assert coating_label(az93) == "AZ-93"


def test_panel_grid_and_title() -> None:
    """Grid shape and title parts."""
    assert panel_grid(8) == (3, 3)
    assert panel_grid(2) == (1, 2)
    assert panel_grid(8, 2) == (4, 2)
    title = chart_title("transfer", "Cooldown", "bol", True, "")
    assert title == "transfer | Cooldown | life bol | quick"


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
