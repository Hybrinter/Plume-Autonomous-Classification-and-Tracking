"""Tests of tcs.cases.run_record: tool hash, stamp and the partial merge."""

import json
from pathlib import Path

from tcs.cases.run_record import merge_run_json, stamp, tool_sha256


def test_hash_and_stamp() -> None:
    """The tool hash is stable; the stamp is UTC ISO 8601."""
    assert tool_sha256() == tool_sha256() and len(tool_sha256()) == 64
    assert stamp().endswith("Z") and "T" in stamp()


def test_merge_keeps_other_entries(tmp_path: Path) -> None:
    """A partial run keeps the entries of environments and lives it did not run."""
    old = {
        "environments": {"a": {"sha256": "1"}, "b": {"sha256": "2"}},
        "cases": [{"environment": "a", "life": "eol", "case": "x"},
                  {"environment": "b", "life": "bol", "case": "y"}],
    }  # fmt: skip
    path = tmp_path / "run.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    new: dict[str, object] = {
        "environments": {"b": {"sha256": "3"}},
        "cases": [{"environment": "b", "life": "bol", "case": "z"}],
    }
    merged = merge_run_json(path, new, True)
    assert merged["environments"] == {"a": {"sha256": "1"}, "b": {"sha256": "3"}}
    assert [c["case"] for c in merged["cases"]] == ["x", "z"]  # type: ignore[attr-defined]
    assert merge_run_json(path, new, False) is new
