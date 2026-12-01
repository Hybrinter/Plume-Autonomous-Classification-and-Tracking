"""Tests of tcs.report.heatflow_page (the end-to-end pages are tested in
tests/cases/test_heatflow_cmd.py)."""

from pathlib import Path

from tcs.report.heatflow_page import FlowPoint, heatflow_data, heatflow_page_path
from tcs.report.html_view import render_view_html
from tcs.report.table_rows import FlowKind, FlowRow

ROWS = (
    FlowRow("az93", FlowKind.CONDUCTOR, "ab", "a", "b", 1.5, 1.0, 2.0),
    FlowRow("az93", FlowKind.POWER, "a", "a", None, 1.5, 1.5, 1.5),
)
POINT = FlowPoint("hot", "beta+30", "operating", ROWS, {"az93": {"a": (20.0, 19.0, 21.0)}})


def test_page_path() -> None:
    """Pages live in <life>/heatflow/<case>__<point>.html."""
    assert heatflow_page_path(Path("r/e/eol"), "hot", "beta+30") == Path(
        "r/e/eol/heatflow/hot__beta+30.html"
    )


def test_data_keeps_the_pose_and_leaves_the_base() -> None:
    """Only the scene of the point's pose is kept; the base is not changed."""
    base = {"schema": "tcs-view/1", "scenes": [{"pose": "stowed"}, {"pose": "operating"}]}
    data = heatflow_data(base, "on_facility", "eol", POINT)
    assert data["scenes"] == [{"pose": "operating"}]
    assert base["scenes"] == [{"pose": "stowed"}, {"pose": "operating"}]
    assert "flows" not in base
    flows = data["flows"]
    assert isinstance(flows, dict)
    scene = (flows["environment"], flows["pose"], flows["life"])
    assert scene == ("on_facility", "operating", "eol")
    assert flows["coatings"] == {
        "az93": {
            "temps_c": {"a": [20.0, 19.0, 21.0]},
            "rows": [["conductor", "ab", "a", "b", 1.5, 1.0, 2.0],
                     ["power", "a", "a", None, 1.5, 1.5, 1.5]],
        }
    }  # fmt: skip
    assert '"point":"beta+30"' in render_view_html(data)


def test_data_without_the_pose_keeps_every_scene() -> None:
    """A pose without a scene keeps every scene of the environment."""
    base = {"scenes": [{"pose": "stowed"}]}
    assert heatflow_data(base, "e", "bol", POINT)["scenes"] == [{"pose": "stowed"}]
