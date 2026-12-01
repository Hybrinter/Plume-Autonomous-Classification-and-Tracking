"""Tests of draw_run on the synthetic run folder."""

import json
import time
from pathlib import Path

import pytest
from tcs.report.plot import draw_run, load_run_inputs, read_quick


def test_draw_run_writes_exactly_the_expected_files(
    run_dir: Path, expected_charts: dict[str, set[str]]
) -> None:
    """Every expected chart, nothing else; stale charts are removed; deterministic bytes."""
    stale = run_dir / "on_facility" / "eol" / "charts" / "time_gone__beta+0.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    start = time.perf_counter()
    written = draw_run(run_dir)
    elapsed = time.perf_counter() - start
    found: dict[str, set[str]] = {}
    for path in written:
        key = path.parent.parent.relative_to(run_dir).as_posix()
        found.setdefault(key, set()).add(path.name)
        assert path.stat().st_size > 0
    assert found == expected_charts
    for key, names in expected_charts.items():
        on_disk = {p.name for p in (run_dir / key / "charts").glob("*.png")}
        assert on_disk == names
    first = {p: p.read_bytes() for p in written}
    draw_run(run_dir)
    assert all(p.read_bytes() == data for p, data in first.items())
    assert elapsed < 30.0


def test_quick_flag(run_dir: Path) -> None:
    """quick comes from run.json; a missing run.json is not quick."""
    assert not read_quick(run_dir)
    (run_dir / "run.json").write_text(json.dumps({"quick": True}), encoding="utf-8")
    assert load_run_inputs(run_dir).quick
    (run_dir / "run.json").unlink()
    assert not read_quick(run_dir)


def test_missing_input_raises(run_dir: Path) -> None:
    """A run folder without its input copies is refused."""
    (run_dir / "input" / "study.json").unlink()
    with pytest.raises(ValueError, match="input copies"):
        draw_run(run_dir)
