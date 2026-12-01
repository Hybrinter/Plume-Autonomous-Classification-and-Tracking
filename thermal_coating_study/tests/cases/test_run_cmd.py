"""End-to-end tests of the run command (tcs.cases.run_cmd) on the chain bench."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tcs.cli import main
from tcs.report.tables import read_case_table, read_summary


def _run(files: tuple[Path, Path, Path], out: Path, *extra: str) -> int:
    """Run the command on a bench into ``out``."""
    graph, env, study = files
    args = ["run", str(graph), "--env", str(env), "--study", str(study), "--out", str(out),
            "--workers", "1", "--no-cache", *extra]  # fmt: skip
    return main(args)


def test_run_writes_the_folder(chain: tuple[Path, Path, Path], tmp_path: Path,
                               capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    """A full run writes every file; a --life run replaces only that life."""
    out = tmp_path / "runs"
    assert _run(chain, out) == 0, capsys.readouterr().out
    run = out / "chain"
    for rel in (
        "run.json",
        "summary.csv",
        "validation.md",
        "view.html",
        "input/chain.json",
        "input/study.json",
        "input/environments/bench.json",
        "bench/resolved/p.json",
        "bench/bol/tables/orb.csv",
        "bench/eol/states/tr__run.json",
        "bench/bol/charts/time_orb__beta+0.png",
        "bench/eol/charts/bars_all.png",
    ):
        assert (run / rel).is_file(), rel
    data: dict[str, Any] = json.loads((run / "run.json").read_text("utf-8"))
    assert data["quick"] is False and data["lives"] == ["bol", "eol"]
    assert data["solves"] == {"steady": 16, "cyclic": 16, "transient": 8}
    summary = read_summary(run / "summary.csv")
    assert {r.life for r in summary} == {"bol", "eol"}
    marker = run / "bench" / "eol" / "marker.txt"
    marker.write_text("keep")
    assert _run(chain, out, "--life", "bol") == 0
    assert marker.is_file()
    assert {r.life for r in read_summary(run / "summary.csv")} == {"bol", "eol"}
    assert not list(out.glob("*.tmp-*")) and not list(out.glob("*.old-*"))


def test_steady_only_and_partial(chain: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """--steady and --only write their own folders and never a full run."""
    out = tmp_path / "runs"
    assert _run(chain, out, "--steady", "--life", "bol") == 0
    rows = read_case_table(out / "chain__steady" / "bench" / "bol" / "tables" / "orb.csv")
    assert all(r.t_min_c == r.t_max_c and r.max_rate_c_per_min is None for r in rows)
    assert not (out / "chain__steady" / "bench" / "bol" / "tables" / "tr.csv").exists()
    assert _run(chain, out, "--only", "tr", "--life", "eol", "--quick") == 0
    tables = out / "chain__partial" / "bench" / "eol" / "tables"
    assert sorted(p.name for p in tables.glob("*.csv") if "__" not in p.name) == [
        "st.csv",
        "tr.csv",
    ]
    assert json.loads((out / "chain__partial" / "run.json").read_text("utf-8"))["quick"] is True
    assert not (out / "chain").exists()


def test_errors_stop_before_solving(
    bench_writer: Callable[..., tuple[Path, Path, Path]],
    chain_dicts: tuple[dict[str, Any], ...],
    tmp_path: Path,
) -> None:
    """A where naming no point (S4) stops the run; bad options exit 2."""
    graph, env, study = chain_dicts
    env["cases"][2]["at"]["where"] = {"beta_deg": 10.0}
    files = bench_writer(tmp_path / "in", graph, env, study)
    out = tmp_path / "runs"
    assert _run(files, out) == 1
    text = (out / "chain" / "validation.md").read_text("utf-8")
    assert "S4" in text and "no point of case" in text
    assert not (out / "chain" / "bench" / "bol").exists()
    assert _run(files, out, "--life", "mol") == 2
    assert _run(files, out, "--only", "nope") == 2
