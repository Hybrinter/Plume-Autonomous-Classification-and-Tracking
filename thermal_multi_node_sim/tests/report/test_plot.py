"""Tests of draw_run and load_run_view on the synthetic run folder."""

import json
from pathlib import Path

import pytest
from tcs.report.plot import draw_run, load_run_view, run_names
from tests.report.run_folder import (
    CASES,
    GRAPH,
    HISTORY_CASES,
    ORBIT_HOT,
    PEAK_CASES,
    build_run,
)

PNG = b"\x89PNG\r\n\x1a\n"


def _expected() -> set[str]:
    """Paths of every chart of the synthetic run, relative to the run folder."""
    out = {"charts/margins_on_facility.png"}
    out |= {f"cases/{case}/charts/history.png" for case in HISTORY_CASES}
    out |= {f"cases/{case}/charts/peaks.png" for case in PEAK_CASES}
    return out


def _on_disk(run_dir: Path) -> set[str]:
    """Every PNG file under the run folder, relative to it."""
    return {p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*.png")}


@pytest.mark.parametrize("inputs", [True, False])
def test_draw_run_writes_exactly_the_expected_files(tmp_path: Path, inputs: bool) -> None:
    """Every expected chart, nothing else; old charts go; a second call rewrites the same."""
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir, inputs=inputs)
    stale = [
        run_dir / "charts" / "margins_gone.png",
        run_dir / "cases" / ORBIT_HOT / "charts" / "peaks.png",
    ]
    for path in stale:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")
    written = draw_run(run_dir, False)
    assert {p.relative_to(run_dir).as_posix() for p in written} == _expected()
    assert len(written) == len(_expected())
    assert _on_disk(run_dir) == _expected()
    for path in written:
        data = path.read_bytes()
        assert len(data) > 10_000 and data.startswith(PNG)
    first = {p: p.read_bytes() for p in written}
    for path in written:
        path.unlink()
    again = draw_run(run_dir, False)
    assert again == written
    assert all(p.read_bytes() == data for p, data in first.items())


def test_all_nodes_and_missing_run_record(tmp_path: Path) -> None:
    """all_nodes draws too; a run folder without run.json is drawn with folder names."""
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir)
    (run_dir / "run.json").unlink()
    written = draw_run(run_dir, True)
    assert {p.relative_to(run_dir).as_posix() for p in written} == _expected()


def test_run_folder_without_tables_is_refused(tmp_path: Path) -> None:
    """A folder without summary.csv or margins.csv raises a clear error."""
    with pytest.raises(ValueError, match="summary.csv"):
        draw_run(tmp_path, False)
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir)
    (run_dir / "margins.csv").unlink()
    with pytest.raises(ValueError, match="margins.csv"):
        draw_run(run_dir, False)


def test_damaged_input_copy_is_refused(tmp_path: Path) -> None:
    """An input copy that is present but does not load raises."""
    run_dir = tmp_path / GRAPH / CASES
    build_run(run_dir, inputs=True)
    (run_dir / "input" / "graph.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="does not load"):
        draw_run(run_dir, False)


def test_run_names(tmp_path: Path) -> None:
    """Names from run.json, else from the two folders."""
    run_dir = tmp_path / "g_folder" / "c_folder"
    run_dir.mkdir(parents=True)
    assert run_names(run_dir) == ("g_folder", "c_folder")
    record = {"graph": {"name": "baseline"}, "cases": {"name": "smoke"}}
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    assert run_names(run_dir) == ("baseline", "smoke")
    (run_dir / "run.json").write_text("not json", encoding="utf-8")
    assert run_names(run_dir) == ("g_folder", "c_folder")


def test_run_view_reads_the_input_copies(synthetic_run: Path, synthetic_run_inputs: Path) -> None:
    """Labels, titles, order and tolerance come from the copies; ids without them."""
    view = load_run_view(synthetic_run_inputs, False)
    assert view.graph is not None and view.study is not None
    assert view.settle_tol_k == pytest.approx(0.1)
    assert view.case_order[0] == "of_hot_bound"
    assert view.case_titles[ORBIT_HOT].startswith("The payload images")
    assert view.env_labels["tray"] == "Transfer tray"
    assert (view.graph_name, view.cases_name) == (GRAPH, CASES)
    bare = load_run_view(synthetic_run, False)
    assert bare.graph is None and bare.study is None and bare.settle_tol_k is None
    assert bare.case_titles == {} and bare.case_order == () and bare.env_labels == {}
