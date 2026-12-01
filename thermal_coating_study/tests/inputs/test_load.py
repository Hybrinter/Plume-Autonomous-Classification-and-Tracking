"""Loader entry points: S1, S2, S8, S9, unit conversion and file loading."""

import json
from pathlib import Path
from typing import Any

import pytest
from tcs.inputs.fmt import format_json
from tcs.inputs.load import (
    environment_from_text,
    graph_from_text,
    load_graph,
    load_inputs,
    read_inputs_sections,
    study_from_text,
)
from tcs.types import Severity

ROOT = Path(__file__).resolve().parents[2]
ENVS = [ROOT / "environments" / f"{n}.json" for n in ("on_facility", "transfer", "worksite")]


def rules(findings: tuple[Any, ...]) -> list[str]:
    """Rule ids in order."""
    return [f.rule for f in findings]


def test_examples_load_without_findings() -> None:
    """Every installed example loads with no loader finding."""
    inputs = load_inputs(ROOT / "graphs" / "baseline.json", ENVS, ROOT / "study.json")
    assert inputs.findings == ()
    assert inputs.graph is not None and inputs.study is not None
    assert [e.name for e in inputs.environments] == ["on_facility", "transfer", "worksite"]


def test_duplicate_key_is_s1(example: dict[str, Any]) -> None:
    """A key written twice in one object is S1 and gives no object."""
    text = format_json(example["graph"]).replace(
        '"name": "baseline",', '"name": "baseline", "name": "x",'
    )
    loaded = graph_from_text(text, "baseline.json")
    assert loaded.value is None
    assert "S1" in rules(loaded.findings)
    s1 = [f for f in loaded.findings if f.rule == "S1"][0]
    assert s1.obj == "baseline.json:name" and s1.severity is Severity.ERROR


def test_duplicate_key_nested(example: dict[str, Any]) -> None:
    """A duplicate inside a surface names the surface path."""
    text = format_json(example["graph"]).replace(
        '{"id": "stbd_inner", "normal": "-y",',
        '{"id": "stbd_inner", "normal": "-y", "normal": "+y",',
    )
    loaded = graph_from_text(text, "baseline.json")
    objs = [f.obj for f in loaded.findings if f.rule == "S1"]
    assert objs == ["baseline.json:nodes[kick_stbd].surfaces[stbd_inner].normal"]


def test_invalid_json_is_s1() -> None:
    """Text that is not JSON is S1."""
    loaded = study_from_text('{"schema": ', "study.json")
    assert loaded.value is None and rules(loaded.findings) == ["S1"]


def test_unknown_key_is_s2(example: dict[str, Any]) -> None:
    """A misspelled key is S2 with the path and the allowed keys."""
    surface = example["graph"]["nodes"][8]["surfaces"][0]
    surface["x_mm"] = surface.pop("x_m")
    loaded = graph_from_text(format_json(example["graph"]), "baseline.json")
    assert loaded.value is None
    objs = {f.obj: f.message for f in loaded.findings}
    assert "baseline.json:nodes[kick_stbd].surfaces[stbd_outer].x_mm" in objs
    assert "baseline.json:nodes[kick_stbd].surfaces[stbd_outer].x_m" in objs
    assert set(rules(loaded.findings)) == {"S2"}


def test_wrong_type_is_s2(example: dict[str, Any]) -> None:
    """A string where a number belongs is S2."""
    example["study"]["space_temp_k"] = "3"
    loaded = study_from_text(format_json(example["study"]), "study.json")
    assert loaded.value is None
    assert [(f.rule, f.obj) for f in loaded.findings] == [("S2", "study.json:space_temp_k")]


def test_missing_key_is_s2(example: dict[str, Any]) -> None:
    """A missing required key is S2."""
    del example["envs"]["transfer"]["nodes"][0]["heat_capacity_j_per_k"]
    loaded = environment_from_text(format_json(example["envs"]["transfer"]), "transfer.json")
    assert [f.obj for f in loaded.findings] == ["transfer.json:nodes[tray].heat_capacity_j_per_k"]


def test_layout_is_s8(example: dict[str, Any]) -> None:
    """A file that is not in canonical layout is S8 WARN but still loads."""
    loaded = graph_from_text(json.dumps(example["graph"], indent=2), "baseline.json")
    assert loaded.value is not None
    assert [(f.rule, f.severity) for f in loaded.findings] == [("S8", Severity.WARN)]


def test_name_is_s9(example: dict[str, Any]) -> None:
    """A name that differs from the file stem is S9."""
    loaded = graph_from_text(format_json(example["graph"]), "other.json")
    assert rules(loaded.findings) == ["S9"]
    assert loaded.value is not None


def test_conversions(example: dict[str, Any]) -> None:
    """deg C becomes kelvin; deg C per minute K/s; hours seconds."""
    graph = graph_from_text(format_json(example["graph"]), "baseline.json").value
    assert graph is not None
    limits = graph.nodes[0].limits
    assert limits is not None
    assert limits.cold_survival_k == pytest.approx(253.15)
    assert limits.hot_survival_k == pytest.approx(343.15)
    assert limits.max_rate_k_per_s == pytest.approx(2.0 / 60.0)
    env = environment_from_text(format_json(example["envs"]["on_facility"]), "on_facility.json")
    assert env.value is not None
    temp = env.value.nodes[0].temp
    assert temp is not None and temp.temps_k == pytest.approx({"hot": 318.15, "cold": 238.15})
    power_loss = [c for c in env.value.cases if c.id == "power_loss"][0]
    assert power_loss.duration_s == pytest.approx(72.0 * 3600.0)
    study = study_from_text(format_json(example["study"]), "study.json").value
    assert study is not None and study.guideline is not None
    assert study.guideline.min_k == pytest.approx(227.15)


def test_unreadable_file(tmp_path: Path) -> None:
    """A missing file is S1."""
    loaded = load_graph(tmp_path / "missing.json")
    assert loaded.value is None and rules(loaded.findings) == ["S1"]


def test_inputs_sections() -> None:
    """Every section the examples cite exists in INPUTS.md."""
    sections = read_inputs_sections(ROOT / "INPUTS.md")
    cited = {"2.2", "2.3", "3.1", "3.2", "4", "5.1", "5.2", "5.3", "8.4", "8A.1", "8A.2"}
    assert cited | {"8A.3", "8A.4"} <= sections
