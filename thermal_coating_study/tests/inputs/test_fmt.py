"""Canonical writer: stability, round trip, layout and the check mode."""

import json
from pathlib import Path

import pytest
from tcs.inputs.fmt import format_file, format_text, inline, is_canonical

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    ROOT / "graphs" / "baseline.json",
    ROOT / "study.json",
    *(ROOT / "environments" / f"{n}.json" for n in ("on_facility", "transfer", "worksite")),
]
DESIGN = [
    ROOT / "design" / "baseline_graph.json",
    ROOT / "design" / "study.json",
    *(
        ROOT / "design" / "environments" / f"{n}.json"
        for n in ("on_facility", "transfer", "worksite")
    ),
]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_installed_files_are_canonical(path: Path) -> None:
    """The installed example files are already canonical."""
    assert is_canonical(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", DESIGN, ids=lambda p: p.name)
def test_stable_and_lossless(path: Path) -> None:
    """fmt(fmt(t)) == fmt(t) and the content is unchanged."""
    text = path.read_text(encoding="utf-8")
    once = format_text(text)
    assert format_text(once) == once
    assert json.loads(once) == json.loads(text)
    assert once.endswith("}\n") and "\r" not in once


def test_installed_equal_design() -> None:
    """Each installed file holds exactly the content of its design file."""
    for installed, design in zip(FILES, DESIGN, strict=True):
        assert json.loads(installed.read_text()) == json.loads(design.read_text())


def test_one_record_per_line() -> None:
    """Materials, nodes and parts get a line each; scalars keep their type."""
    text = format_text(
        '{"schema": "tcs-graph/1", "name": "g", "materials": {"a": {"tag": "GIVEN", '
        '"cp_j_per_kg_k": 1}, "b": {"cp_j_per_kg_k": 2.5}}, "nodes": [{"id": "n", '
        '"mass": [{"material": "a", "mass_kg": 0.1}, {"material": "b", "mass_kg": 1e-07}]}]}'
    )
    assert text.splitlines() == [
        "{",
        '  "schema": "tcs-graph/1",',
        '  "name": "g",',
        '  "materials": {',
        '    "a": {"cp_j_per_kg_k": 1, "tag": "GIVEN"},',
        '    "b": {"cp_j_per_kg_k": 2.5}',
        "  },",
        '  "nodes": [',
        '    {"id": "n",',
        '     "mass": [',
        '       {"material": "a", "mass_kg": 0.1},',
        '       {"material": "b", "mass_kg": 1e-07}',
        "     ]}",
        "  ]",
        "}",
    ]


def test_floats_round_trip() -> None:
    """Float text reads back to the identical float."""
    for value in (0.1, 1.0 / 3.0, 1.1111111, 6.02e23, -0.0, 5e-324):
        assert float(inline(value)) == value


def test_duplicate_refused() -> None:
    """fmt refuses a file with a key written twice."""
    with pytest.raises(ValueError, match="twice"):
        format_text('{"a": 1, "a": 2}')


def test_check_mode(tmp_path: Path) -> None:
    """--check reports without writing; the write mode fixes the file."""
    path = tmp_path / "g.json"
    path.write_text('{"schema": "tcs-graph/1",\n"name": "g"}', encoding="utf-8")
    assert format_file(path, check=True) is False
    assert not is_canonical(path.read_text(encoding="utf-8"))
    assert format_file(path, check=False) is False
    assert format_file(path, check=True) is True


def test_crlf_is_canonical() -> None:
    """Windows line ends do not make a canonical file non-canonical."""
    text = format_text('{"schema": "tcs-study/1"}')
    assert is_canonical(text.replace("\n", "\r\n"))
