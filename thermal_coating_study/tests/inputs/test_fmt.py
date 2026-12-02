"""Canonical writer: stability, round trip, layout and the check mode."""

import json
from pathlib import Path

import pytest
from tcs.inputs.fmt import format_file, format_text, inline, is_canonical

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    ROOT / "graphs" / "baseline.json",
    ROOT / "study.json",
    ROOT / "cases" / "baseline.json",
    *(ROOT / "environments" / f"{n}.json" for n in ("on_facility", "transfer", "worksite")),
    *(
        ROOT / "configs" / f"{n}.json"
        for n in ("geometry", "loads", "steady", "integrator", "orbit", "transient", "checks")
    ),
]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_installed_files_are_canonical(path: Path) -> None:
    """The installed example files are already canonical."""
    assert is_canonical(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_stable_and_lossless(path: Path) -> None:
    """fmt(fmt(t)) == fmt(t) and the content is unchanged."""
    text = path.read_text(encoding="utf-8")
    once = format_text(text)
    assert format_text(once) == once
    assert json.loads(once) == json.loads(text)
    assert once.endswith("}\n") and "\r" not in once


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


def test_sides_and_study_keys_order() -> None:
    """temp_c keys go high then low; study keys follow the study order."""
    assert inline({"low": -50.0, "high": 50.0, "tag": "ASSUMED"}) == (
        '{"high": 50.0, "low": -50.0, "tag": "ASSUMED"}'
    )
    text = format_text(
        '{"flux_sets": {"a": {"olr_w_per_m2": 1, "albedo": 0.2, "side": "low"}}, '
        '"mission_window": {"end": "2028-07-31", "start": "2028-01-01"}, '
        '"solar_constant_w_per_m2": 1361.0, "schema": "tcs-study/1"}'
    )
    assert text.splitlines() == [
        "{",
        '  "schema": "tcs-study/1",',
        '  "solar_constant_w_per_m2": 1361.0,',
        '  "mission_window": {"start": "2028-01-01", "end": "2028-07-31"},',
        '  "flux_sets": {',
        '    "a": {"side": "low", "albedo": 0.2, "olr_w_per_m2": 1}',
        "  }",
        "}",
    ]


def test_absorptance_map_order() -> None:
    """A finish writes absorptance bol before eol, then emittance and min_temp_c."""
    raw = {"min_temp_c": -40.0, "emittance": 0.81, "absorptance": {"eol": 0.1, "bol": 0.08}}
    assert inline(raw) == (
        '{"absorptance": {"bol": 0.08, "eol": 0.1}, "emittance": 0.81, "min_temp_c": -40.0}'
    )


def test_case_file_order() -> None:
    """A case file and its records follow the tcs-cases/1 order."""
    case = {
        "note": "n", "heatflow": True, "history": "full", "until_settled":
        {"max_orbits": 50, "reference": "o"}, "duration_orbits": 3, "duration_h": 1.0,
        "start": {"end_of": "o", "default_c": 0.0, "state_file": "s", "uniform_c": 20.0},
        "like": "o", "life": "eol", "duty": 0.5, "schedule": "imaging", "flux": "high_olr",
        "beta_deg": 75.0, "beta_search_deg": [0, 75], "mode": "imaging",
        "orientation": {"z": "zenith", "x": "ram"}, "attitude": "XVV_POS", "pose": "operating",
        "environment": "on_facility", "kind": "transient", "title": "t", "id": "c",
    }  # fmt: skip
    text = format_text(
        json.dumps(
            {"cases": [case], "description": "d", "name": "baseline", "schema": "tcs-cases/1"}
        )  # fmt: skip
    )
    lines = text.splitlines()
    assert lines[1:4] == [
        '  "schema": "tcs-cases/1",',
        '  "name": "baseline",',
        '  "description": "d",',
    ]
    assert lines[5] == (
        '    {"id": "c", "title": "t", "kind": "transient", "environment": "on_facility", '
        '"pose": "operating", "attitude": "XVV_POS", "orientation": {"x": "ram", "z": "zenith"}, '
        '"mode": "imaging", "beta_search_deg": [0, 75], "beta_deg": 75.0, "flux": "high_olr", '
        '"schedule": "imaging", "duty": 0.5, "life": "eol", "like": "o", "start": '
        '{"uniform_c": 20.0, "state_file": "s", "default_c": 0.0, "end_of": "o"}, '
        '"duration_h": 1.0, "duration_orbits": 3, "until_settled": {"reference": "o", '
        '"max_orbits": 50}, "history": "full", "heatflow": true, "note": "n"}'
    )
