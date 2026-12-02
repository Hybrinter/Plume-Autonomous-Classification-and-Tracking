"""Tests of tcs.report.heatflow_page (whole commands are tested in
tests/cases/test_heatflow_cmd.py)."""

import json
from pathlib import Path
from typing import Any

from tcs.report.flow_rows import FlowKind, FlowRow
from tcs.report.heatflow_page import FlowPage, heatflow_data, write_flow_files
from tcs.report.html_view_data import JsonObj
from tcs.report.tables import read_flows

ROWS = (
    FlowRow(FlowKind.CONDUCTOR, "ab", "a", "b", 1.5, 1.0, 2.0),
    FlowRow(FlowKind.POWER, "a", "a", None, 1.5, 1.5, 1.5),
)
BASE: JsonObj = {"schema": "tcs-view/2", "scenes": [{"pose": "stowed"}, {"pose": "operating"}]}
BOUND = FlowPage("hot", "high_olr", "high_olr", ("on_facility", "operating", None), ROWS,
                 {"a": (20.0, 20.0, 20.0)})  # fmt: skip
ORBIT = FlowPage("o", "low_olr", None, ("on_facility", "operating", "eol"), ROWS,
                 {"a": (20.0, 19.0, 21.0)})  # fmt: skip


def _page(path: Path) -> dict[str, Any]:
    """The JSON data embedded in a page."""
    text = path.read_text("utf-8")
    start = text.index('<script id="view-data" type="application/json">')
    start = text.index(">", start) + 1
    end = text.index("</script>", start)
    data: dict[str, Any] = json.loads(text[start:end].replace("<\\/", "</"))
    return data


def _keys(value: object) -> set[str]:
    """Every dict key in a JSON value, at any depth."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_bound_files_at_the_fixed_paths(tmp_path: Path) -> None:
    """A bound writes flows_<flux>.csv and heatflow_<flux>.html; life is null."""
    folder = tmp_path / "cases" / "hot"
    written = write_flow_files(folder, BASE, BOUND)
    assert written == [folder / "flows_high_olr.csv", folder / "heatflow_high_olr.html"]
    assert read_flows(written[0]) == list(ROWS)
    flows = _page(written[1])["flows"]
    assert (flows["case"], flows["flux"], flows["life"]) == ("hot", "high_olr", None)
    assert (flows["environment"], flows["pose"]) == ("on_facility", "operating")
    assert flows["rows"][0] == ["conductor", "ab", "a", "b", 1.5, 1.0, 2.0]
    assert flows["temps_c"] == {"a": [20.0, 20.0, 20.0]}


def test_orbit_files_and_no_coating(tmp_path: Path) -> None:
    """An orbit case writes flows.csv and heatflow.html; no key names a coating."""
    folder = tmp_path / "cases" / "o"
    written = write_flow_files(folder, BASE, ORBIT)
    assert written == [folder / "flows.csv", folder / "heatflow.html"]
    data = _page(written[1])
    assert data["flows"]["life"] == "eol" and data["flows"]["flux"] == "low_olr"
    assert not [k for k in _keys(data) if "coating" in k.lower()]


def test_data_keeps_the_pose_and_leaves_the_base() -> None:
    """Only the scene of the case's pose is kept; the base is not changed."""
    data = heatflow_data(BASE, BOUND)
    assert data["scenes"] == [{"pose": "operating"}]
    assert BASE["scenes"] == [{"pose": "stowed"}, {"pose": "operating"}]
    assert "flows" not in BASE


def test_data_without_the_pose_keeps_every_scene() -> None:
    """A pose without a scene keeps every scene of the environment."""
    base: JsonObj = {"scenes": [{"pose": "stowed"}]}
    assert heatflow_data(base, BOUND)["scenes"] == [{"pose": "stowed"}]
