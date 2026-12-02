"""Tests of tcs.cases.run_cmd: whole runs of the tray bench with reduced geometry and the
chart call replaced: the run folder tree, the tables, run.json, findings.md, worker
count, a changed configs copy, a blocked case, state-file starts, stops before the solve,
the swap of the run folder, the printed margins block, --no-charts, two runs of one
target at once (real processes), the main-process solve against the pool, one load view
per run and the solve kernel in run.json."""

import contextlib
import csv
import dataclasses
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, Protocol

import pytest
import tcs.cases.run_cmd as run_cmd
from tcs import env as env_module
from tcs.cases import envload, runner, work
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.bounds import bound_fluxes
from tcs.cases.envload import ViewStore
from tcs.cases.run_cmd import RunRequest, execute_run, request_of
from tcs.cases.solve_case import CaseSolution
from tcs.check_cmd import TOOL_ROOT
from tcs.cli import build_parser, main
from tcs.inputs.load import load_study
from tcs.inputs.load_config import CONFIG_FILES, DEFAULT_CONFIG_DIR
from tcs.report.heatflow_page import PageSource
from tcs.report.margins_text import HEADER, MAX_LINES
from tcs.report.tables import MARGIN_COLUMNS, SUMMARY_COLUMNS, read_summary
from tcs.types import Side

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip
CASES: list[dict[str, Any]] = [
    {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_search_deg": [0, 30]},
    {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    ORBIT,
    {"id": "settle", "kind": "transient", "like": "o", "start": {"end_of": "o"},
     "until_settled": {"reference": "o"}},
    {"id": "warm", "kind": "transient", "like": "o", "start": {"uniform_c": 20.0},
     "duration_orbits": 2},
]  # fmt: skip
NAME = "bench_cases"
NODES = ("a", "b", "tray")
CHART = Path("charts") / "margins_bench.png"


def _fake_charts(run_dir: Path) -> list[Path]:
    """Stand-in for the chart code: one file in the run folder."""
    path = run_dir / CHART
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return [path]


class Bench(Protocol):
    """The run bench of the conftest (``RunBench``)."""

    @property
    def root(self) -> Path:
        """Tool-like folder."""
        ...

    @property
    def graph(self) -> Path:
        """Graph file."""
        ...

    @property
    def study(self) -> Path:
        """Study file."""
        ...

    @property
    def configs(self) -> Path:
        """Reduced configs folder."""
        ...


def _request(
    bench: Bench, cases: Path, out: Path, workers: int = 1, config_dir: Path | None = None
) -> RunRequest:
    """A run request of a bench."""
    return RunRequest(
        bench.graph, cases, bench.study, config_dir or bench.configs, out, workers, True,
        bench.root / "cache", bench.root,
    )  # fmt: skip


def _files(folder: Path) -> set[str]:
    """Every file under a folder, as POSIX paths relative to it."""
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


@dataclass(frozen=True)
class Base:
    """The base run: bench, case file, output root, exit code and printed text."""

    bench: Bench
    cases: Path
    out: Path
    code: int
    printed: str

    @property
    def run_dir(self) -> Path:
        """The run folder."""
        return self.out / "chain" / NAME


@pytest.fixture(scope="module")
def base(
    tmp_path_factory: pytest.TempPathFactory,
    tray_run_bench_writer: Callable[[Path], Bench],
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> Iterator[Base]:
    """One run of the tray bench with every case kind, one worker."""
    folder = tmp_path_factory.mktemp("base")
    bench = tray_run_bench_writer(folder / "tool")
    cases = case_file_writer(folder / "cases", NAME, CASES)
    out = folder / "runs"
    buffer = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(buffer):
        mp.setattr(run_cmd, "draw_charts", _fake_charts)
        code = execute_run(_request(bench, cases, out))
    yield Base(bench, cases, out, code, buffer.getvalue())


@pytest.fixture
def charts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the chart call for one test."""
    monkeypatch.setattr(run_cmd, "draw_charts", _fake_charts)


def test_run_writes_the_tree(base: Base) -> None:
    """The run folder holds exactly the files of spec 6; the check files sit beside it."""
    assert base.code == 0, base.printed
    expected = {
        "run.json", "summary.csv", "margins.csv", "findings.md", CHART.as_posix(),
        "input/graph.json", "input/study.json", "input/cases.json",
        "input/environments/bench.json",
        *(f"input/configs/{name}" for name in CONFIG_FILES),
        "cases/o/history.csv", "cases/o/state.json",
        "cases/settle/peaks.csv", "cases/settle/state.json",
        "cases/warm/peaks.csv", "cases/warm/state.json",
    }  # fmt: skip
    assert _files(base.run_dir) == expected
    graph_dir = base.out / "chain"
    assert (graph_dir / "validation.md").is_file() and (graph_dir / "view.html").is_file()
    assert (graph_dir / "bench" / "resolved" / "p.json").is_file()
    assert not list(graph_dir.glob("*.tmp-*"))
    assert "run chain/bench_cases: 0 ERROR" in base.printed
    assert "seconds: trace" in base.printed


def test_summary_and_margins(base: Base) -> None:
    """Header, rows per case (a bound has one row per flux set of its side and node)."""
    text = (base.run_dir / "summary.csv").read_text("utf-8")
    assert text.splitlines()[0] == ",".join(SUMMARY_COLUMNS)
    study = load_study(base.bench.study).value
    assert study is not None
    n_high = len(bound_fluxes(study, Side.HIGH))
    n_low = len(bound_fluxes(study, Side.LOW))
    rows = read_summary(base.run_dir / "summary.csv")
    assert len(rows) == len(NODES) * (n_high + n_low + 3)
    hot = [r for r in rows if r.case == "hot"]
    assert [r.flux for r in hot[:: len(NODES)]] == list(bound_fluxes(study, Side.HIGH))
    assert [r.node for r in hot[: len(NODES)]] == list(NODES)
    assert [r.case for r in rows[-3 * len(NODES) :: len(NODES)]] == ["o", "settle", "warm"]
    margins = (base.run_dir / "margins.csv").read_text("utf-8").splitlines()
    assert margins[0] == ",".join(MARGIN_COLUMNS)
    assert margins[1].startswith("bench,operating,a,")
    assert any(line.startswith("bench,survival,a,") for line in margins)


def test_run_json(base: Base) -> None:
    """run.json: schema, hashes, seven config hashes, seconds, cases, load totals."""
    data = json.loads((base.run_dir / "run.json").read_text("utf-8"))
    assert data["schema"] == "tcs-run/3"
    assert data["graph"]["name"] == "chain" and len(data["graph"]["sha256"]) == 64
    assert data["cases"] == {
        "name": NAME, "file": f"{NAME}.json", "sha256": data["cases"]["sha256"],
    }  # fmt: skip
    assert set(data["environments"]) == {"bench"}
    assert list(data["configs"]["files"]) == list(CONFIG_FILES)
    assert all(len(v) == 64 for v in data["configs"]["files"].values())
    assert set(data["seconds"]) == {"total", "trace", "solve", "report"}
    assert data["seconds"]["total"] >= data["seconds"]["solve"] > 0.0
    assert data["charts_drawn"] is True
    assert data["workers"] == 1 and len(data["tool_sha256"]) == 64
    assert data["geometry"] == {"traced": 1, "from_cache": 0}
    assert data["solved"] == {"bound_hot": 1, "bound_cold": 1, "orbit": 1, "transient": 2}
    assert data["findings"]["ERROR"] == 0
    by_id = {c["id"]: c for c in data["case_results"]}
    assert list(by_id) == ["hot", "cold", "o", "settle", "warm"]
    assert all(c["status"] == "solved" for c in by_id.values())
    assert by_id["settle"]["stopped"] == "settled" and by_id["settle"]["settle_orbit"] >= 1
    assert by_id["warm"] == {
        "id": "warm", "kind": "transient", "environment": "bench", "status": "solved",
        "orbits": 2, "stopped": "duration",
    }  # fmt: skip
    study = load_study(base.bench.study).value
    assert study is not None
    loads = data["bound_loads"]
    assert [x["flux"] for x in loads] == list(bound_fluxes(study, Side.HIGH))
    assert all(set(x) == {"case", "flux", "envelope_total_w", "instant_total_w"} for x in loads)


def test_findings_md(base: Base) -> None:
    """findings.md is written; with no case finding it says so."""
    text = (base.run_dir / "findings.md").read_text("utf-8")
    assert text.startswith("# Findings of the cases: chain / bench_cases")


class _Pools:
    """Spy on the process pool of the solve: counts the pools started."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace the pool class of tcs.cases.work with a counting subclass."""
        self.started = 0
        spy = self

        class Counted(ProcessPoolExecutor):
            """The real pool, counted."""

            def __init__(
                self, max_workers: int, mp_context: BaseContext,
                initializer: Callable[[tuple[EnvSetup, ...]], None],
                initargs: tuple[tuple[EnvSetup, ...]],
            ) -> None:  # fmt: skip
                """Count and start."""
                spy.started += 1
                super().__init__(
                    max_workers=max_workers, mp_context=mp_context, initializer=initializer,
                    initargs=initargs,
                )  # fmt: skip

        monkeypatch.setattr(work, "ProcessPoolExecutor", Counted)


def _same_files(a: Path, b: Path) -> None:
    """Both run folders hold the same files, byte-identical but run.json."""
    assert _files(a) == _files(b)
    for name in sorted(_files(a) - {"run.json"}):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_worker_count_does_not_change_the_tables(
    base: Base, tmp_path: Path, charts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers in the spawn pool (threshold lowered) give byte-identical tables."""
    pools = _Pools(monkeypatch)
    monkeypatch.setattr(runner, "POOL_MIN_CASES", 1)
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, base.cases, out, workers=2)) == 0
    assert pools.started == 1
    for name in ("summary.csv", "margins.csv"):
        assert (out / "chain" / NAME / name).read_bytes() == (base.run_dir / name).read_bytes()
    _same_files(out / "chain" / NAME, base.run_dir)
    data = json.loads((out / "chain" / NAME / "run.json").read_text("utf-8"))
    assert data["workers"] == 2 and data["solve_processes"] == 2


def test_small_case_file_solves_in_this_process(
    base: Base, tmp_path: Path, charts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below the threshold no pool starts, whatever --workers says."""
    assert len(CASES) < runner.POOL_MIN_CASES
    pools = _Pools(monkeypatch)
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, base.cases, out, workers=4)) == 0
    assert pools.started == 0
    data = json.loads((out / "chain" / NAME / "run.json").read_text("utf-8"))
    assert data["workers"] == 4 and data["solve_processes"] == 1
    _same_files(out / "chain" / NAME, base.run_dir)


def test_run_json_solve_kernel(
    kernel: str, base: Base, tmp_path: Path, charts: None,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """run.json names the solve and trace kernels; only the numpy fallback writes its
    stderr line, once."""
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, base.cases, out)) == 0
    data = json.loads((out / "chain" / NAME / "run.json").read_text("utf-8"))
    assert data["kernels"] == {"solve": kernel, "trace": kernel}
    assert data["solve_processes"] == 1
    printed = capsys.readouterr()
    assert printed.err.count("Numba is not available") == (1 if kernel == "numpy" else 0)
    assert "Numba" not in printed.out
    _same_files(out / "chain" / NAME, base.run_dir)


def test_one_view_per_run_and_pages_reuse_the_solve(
    base: Base, tmp_path: Path, charts: None, monkeypatch: pytest.MonkeyPatch,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> None:  # fmt: skip
    """One prepare_view per (geometry, frame, environment) across resolve, solve and pages;
    the pages compute no unit loads; the pool run writes the same files."""
    cases = case_file_writer(tmp_path / "cases", NAME, [
        {**CASES[0], "heatflow": True}, CASES[1], {**ORBIT, "heatflow": True}, *CASES[3:],
    ])  # fmt: skip
    counts = {"view": 0, "product": 0}
    real_view, real_product = envload.prepare_view, env_module._cap_product
    real_pages = run_cmd.write_heatflow_files

    def counted_view(*args: object) -> object:
        """Count and build."""
        counts["view"] += 1
        return real_view(*args)

    def counted_product(*args: object) -> object:
        """Count and compute."""
        counts["product"] += 1
        return real_product(*args)

    in_pages: list[dict[str, int]] = []

    def pages(
        run_dir: Path, solutions: Sequence[CaseSolution], setups: Mapping[str, EnvSetup],
        source: PageSource, flux: str | None, assemblers: Mapping[str, Assembler] | None = None,
        views: ViewStore | None = None,
    ) -> list[Path]:  # fmt: skip
        """Write the pages and record what they computed."""
        before = dict(counts)
        written: list[Path] = real_pages(
            run_dir, solutions, setups, source, flux, assemblers=assemblers, views=views
        )
        in_pages.append({k: counts[k] - before[k] for k in counts})
        return written

    monkeypatch.setattr(envload, "prepare_view", counted_view)
    monkeypatch.setattr(env_module, "_cap_product", counted_product)
    monkeypatch.setattr(run_cmd, "write_heatflow_files", pages)
    main_out = tmp_path / "main"
    assert execute_run(_request(base.bench, cases, main_out, workers=2)) == 0
    assert counts["view"] == 1 and counts["product"] > 0
    assert in_pages == [{"view": 0, "product": 0}]
    main_dir = main_out / "chain" / NAME
    assert (main_dir / "cases" / "hot").is_dir() and (main_dir / "cases" / "o").is_dir()
    pools = _Pools(monkeypatch)
    monkeypatch.setattr(runner, "POOL_MIN_CASES", 1)
    pool_out = tmp_path / "pool"
    assert execute_run(_request(base.bench, cases, pool_out, workers=2)) == 0
    assert pools.started == 1
    _same_files(main_dir, pool_out / "chain" / NAME)
    for env_name in ("bench",):
        resolved = Path(env_name) / "resolved" / "p.json"
        a, b = main_out / "chain" / resolved, pool_out / "chain" / resolved
        assert a.read_bytes() == b.read_bytes()


def test_config_dir_copy_changes_the_result(
    base: Base,
    tmp_path: Path,
    charts: None,
    configs_writer: Callable[[Path, dict[str, dict[str, Any]]], Path],
) -> None:
    """A configs copy with orbit.tol_k 0.5 runs fewer orbits; input/configs holds it."""
    folder = configs_writer(tmp_path / "cfg", {"orbit.json": {"tol_k": 0.5}})
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, base.cases, out, config_dir=folder)) == 0
    run_dir = out / "chain" / NAME

    def orbits(path: Path) -> int | None:
        """Orbits of case o."""
        return next(r.orbits for r in read_summary(path / "summary.csv") if r.case == "o")

    before, after = orbits(base.run_dir), orbits(run_dir)
    assert before is not None and after is not None and after < before
    copy = json.loads((run_dir / "input" / "configs" / "orbit.json").read_text("utf-8"))
    assert copy["tol_k"] == 0.5
    old = json.loads((base.run_dir / "run.json").read_text("utf-8"))["configs"]["files"]
    new = json.loads((run_dir / "run.json").read_text("utf-8"))["configs"]["files"]
    assert old["orbit.json"] != new["orbit.json"] and old["steady.json"] == new["steady.json"]


def test_failed_reference_blocks_only_its_dependants(
    base: Base,
    tmp_path: Path,
    charts: None,
    configs_writer: Callable[[Path, dict[str, dict[str, Any]]], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With orbit.max_orbits 1 the orbit does not converge: its settle transient is blocked,
    the other cases are solved, E2 names both and the exit code is 1."""
    folder = configs_writer(tmp_path / "cfg", {"orbit.json": {"max_orbits": 1}})
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, base.cases, out, config_dir=folder)) == 1
    run_dir = out / "chain" / NAME
    data = json.loads((run_dir / "run.json").read_text("utf-8"))
    status = {c["id"]: c["status"] for c in data["case_results"]}
    assert status == {"hot": "solved", "cold": "solved", "o": "not_converged",
                      "settle": "blocked", "warm": "solved"}  # fmt: skip
    md = (run_dir / "findings.md").read_text("utf-8")
    line = next(x for x in md.splitlines() if "cases[settle]" in x)
    assert "| E2 | ERROR |" in line and "'settle'" in line and "'o'" in line
    assert not (run_dir / "cases" / "settle").exists()
    assert {r.case for r in read_summary(run_dir / "summary.csv")} == {"hot", "cold", "o", "warm"}
    assert "ERROR E2" in capsys.readouterr().out


def test_state_file_start_through_a_run(
    base: Base, tmp_path: Path, charts: None,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> None:  # fmt: skip
    """A transient from the state file of the base run (path relative to the case file)
    ends where the same transient from end_of ends."""
    folder = tmp_path / "cases"
    folder.mkdir()
    (folder / "start.json").write_bytes((base.run_dir / "cases" / "o" / "state.json").read_bytes())
    cases = case_file_writer(folder, "chained", [
        ORBIT,
        {"id": "via_end", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_orbits": 1},
        {"id": "via_file", "kind": "transient", "like": "o",
         "start": {"state_file": "start.json", "default_c": -50.0}, "duration_orbits": 1},
    ])  # fmt: skip
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, cases, out)) == 0
    run_dir = out / "chain" / "chained"
    end = json.loads((run_dir / "cases" / "via_end" / "state.json").read_text("utf-8"))
    via = json.loads((run_dir / "cases" / "via_file" / "state.json").read_text("utf-8"))
    assert list(via["temps_c"]) == list(NODES)
    for node in NODES:
        assert via["temps_c"][node] == pytest.approx(end["temps_c"][node], abs=2e-6)
    assert "No findings." in (run_dir / "findings.md").read_text("utf-8")


def _forbid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the trace and the solve fail if they are reached."""

    def boom(*_: object) -> None:
        """Fail."""
        raise AssertionError("reached")

    monkeypatch.setattr(run_cmd, "trace_and_resolve", boom)
    monkeypatch.setattr(run_cmd, "solve_run", boom)


def test_missing_state_file_stops_before_the_solve(
    base: Base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """A state file that does not exist is an I1 ERROR; nothing is traced or solved."""
    _forbid(monkeypatch)
    cases = case_file_writer(tmp_path / "cases", "lost", [
        ORBIT,
        {"id": "t", "kind": "transient", "like": "o",
         "start": {"state_file": "none.json", "default_c": 0.0}, "duration_orbits": 1},
    ])  # fmt: skip
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, cases, out)) == 1
    printed = capsys.readouterr().out
    assert "ERROR I1 lost.json:cases[t].start.state_file" in printed
    assert "not solved" in printed
    assert "I1" in (out / "chain" / "validation.md").read_text("utf-8")
    assert not (out / "chain" / "lost").exists()


def test_input_error_stops_before_the_trace(
    base: Base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> None:  # fmt: skip
    """An unknown flux set is an input ERROR: pages written, nothing traced or solved."""
    _forbid(monkeypatch)
    cases = case_file_writer(tmp_path / "cases", "bad", [{**ORBIT, "flux": "none"}])
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, cases, out)) == 1
    assert (out / "chain" / "validation.md").is_file()
    assert not (out / "chain" / "bad").exists()


def test_failed_run_keeps_and_good_run_replaces_the_folder(
    base: Base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that fails while writing leaves the old folder untouched; the next one
    replaces it whole."""
    out = tmp_path / "runs"
    monkeypatch.setattr(run_cmd, "draw_charts", _fake_charts)
    assert execute_run(_request(base.bench, base.cases, out)) == 0
    run_dir = out / "chain" / NAME
    marker = run_dir / "marker.txt"
    marker.write_text("old", encoding="utf-8")
    before = (run_dir / "summary.csv").read_bytes()

    def fail(run_dir: Path) -> list[Path]:
        """Fail in the chart step."""
        raise RuntimeError("chart failure")

    monkeypatch.setattr(run_cmd, "draw_charts", fail)
    with pytest.raises(RuntimeError, match="chart failure"):
        execute_run(_request(base.bench, base.cases, out))
    assert marker.is_file() and (run_dir / "summary.csv").read_bytes() == before
    assert not list(run_dir.parent.glob(f"{NAME}.*"))
    monkeypatch.setattr(run_cmd, "draw_charts", _fake_charts)
    assert execute_run(_request(base.bench, base.cases, out)) == 0
    assert not marker.exists() and (run_dir / "summary.csv").read_bytes() == before


def test_case_file_named_like_an_environment_is_refused(
    base: Base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> None:  # fmt: skip
    """A case file named like an environment would replace its resolved files: exit 2."""
    _forbid(monkeypatch)
    cases = case_file_writer(tmp_path / "cases", "bench", [ORBIT])
    assert execute_run(_request(base.bench, cases, tmp_path / "runs")) == 2


def test_heatflow_flag_writes_pages(
    base: Base, tmp_path: Path, charts: None,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> None:  # fmt: skip
    """With "heatflow": true an orbit case gets flows.csv and heatflow.html, a bound one
    pair per flux set of its side; a case without the flag gets none."""
    flagged = [
        {**CASES[0], "heatflow": True}, CASES[1], {**ORBIT, "heatflow": True},
        {**ORBIT, "id": "plain"},
    ]  # fmt: skip
    cases = case_file_writer(tmp_path / "cases", "flagged", flagged)
    out = tmp_path / "runs"
    assert execute_run(_request(base.bench, cases, out)) == 0
    run_dir = out / "chain" / "flagged"
    study = load_study(base.bench.study).value
    assert study is not None
    high = bound_fluxes(study, Side.HIGH)
    hot = {f"flows_{f}.csv" for f in high} | {f"heatflow_{f}.html" for f in high}
    assert _files(run_dir / "cases" / "hot") == hot
    assert not (run_dir / "cases" / "cold").exists()
    assert {"flows.csv", "heatflow.html"} <= _files(run_dir / "cases" / "o")
    assert not {"flows.csv", "heatflow.html"} & _files(run_dir / "cases" / "plain")


def test_request_of_the_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults: tool folder paths, TCS_WORKERS else half the processors, the cache on."""
    monkeypatch.delenv("TCS_WORKERS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    args = build_parser().parse_args(["run", "g.json", "c.json"])
    req = request_of(args)
    assert (req.graph, req.cases) == (Path("g.json"), Path("c.json"))
    assert req.study == TOOL_ROOT / "study.json" and req.out_root == TOOL_ROOT / "runs"
    assert req.config_dir == DEFAULT_CONFIG_DIR and req.use_cache and req.workers == 12
    monkeypatch.setenv("TCS_WORKERS", "5")
    assert request_of(args).workers == 5
    args = build_parser().parse_args(
        ["run", "g.json", "c.json", "--workers", "0", "--no-cache", "--out", "o"]
    )
    req = request_of(args)
    assert req.workers == 1 and not req.use_cache and req.out_root == Path("o")


def _block(printed: str) -> list[str]:
    """The margins block of the printed text of a run."""
    lines = printed.splitlines()
    first = lines.index(HEADER)
    end = next(i for i in range(first + 1, len(lines)) if not lines[i].startswith("  "))
    return lines[first:end]


def _expected_block(margins_csv: Path) -> list[str]:
    """The block made independently from the cells of margins.csv (every group fits)."""
    with margins_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["environment"], row["regime"]), []).append(row)

    def side(word: str, group: list[dict[str, str]], column: str, case: str) -> str:
        """Smallest margin of a column, first row on a tie."""
        have = [r for r in group if r[column]]
        if not have:
            return f"{word} none"
        best = min(have, key=lambda r: float(r[column]))
        return f"{word} {best[column]} at {best['node']} ({best[case]})"

    lines = [HEADER]
    for (environment, regime), group in groups.items():
        hot = side("hot", group, "margin_hot_k", "peak_max_case")
        cold = side("cold", group, "margin_cold_k", "peak_min_case")
        lines.append(f"  {environment} {regime}: {hot}, {cold}")
    return lines


def test_margins_block_equals_margins_csv(base: Base) -> None:
    """The printed block holds the smallest margins of margins.csv per environment and
    regime, at most 12 lines, before the last lines of the run."""
    block = _block(base.printed)
    assert block == _expected_block(base.run_dir / "margins.csv")
    assert 2 <= len(block) <= MAX_LINES
    lines = base.printed.splitlines()
    last = next(i for i, x in enumerate(lines) if x.startswith("run chain/bench_cases: 0 ERROR"))
    assert lines.index(HEADER) < last


def test_margins_printed_before_pages_and_charts(
    base: Base, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """The block is printed when the heat-flow pages and the charts are written."""
    cases = case_file_writer(tmp_path / "cases", NAME, [{**CASES[0], "heatflow": True}, ORBIT])
    printed: list[str] = []
    events: list[tuple[str, bool]] = []
    real_pages = run_cmd.write_heatflow_files

    def seen(event: str) -> None:
        """Record whether the block was printed at an event."""
        printed.append(capsys.readouterr().out)
        events.append((event, HEADER in "".join(printed)))

    def pages(
        run_dir: Path, solutions: Sequence[CaseSolution], setups: Mapping[str, EnvSetup],
        source: PageSource, flux: str | None, assemblers: Mapping[str, Assembler] | None = None,
        views: ViewStore | None = None,
    ) -> list[Path]:  # fmt: skip
        """Write the pages after recording."""
        seen("pages")
        written: list[Path] = real_pages(
            run_dir, solutions, setups, source, flux, assemblers=assemblers, views=views
        )
        return written

    def charts(run_dir: Path) -> list[Path]:
        """Draw the stand-in chart after recording."""
        seen("charts")
        return _fake_charts(run_dir)

    monkeypatch.setattr(run_cmd, "write_heatflow_files", pages)
    monkeypatch.setattr(run_cmd, "draw_charts", charts)
    assert execute_run(_request(base.bench, cases, tmp_path / "runs")) == 0
    assert events == [("pages", True), ("charts", True)]
    printed.append(capsys.readouterr().out)
    block = _block("".join(printed))
    assert block == _expected_block(tmp_path / "runs" / "chain" / NAME / "margins.csv")


def test_no_charts_run_then_plot(
    base: Base, tmp_path: Path,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """--no-charts: every file but the charts and run.json is byte-identical to a run
    with charts; run.json says no charts were drawn; plot then draws the same charts."""
    cases = case_file_writer(tmp_path / "cases", NAME, [{**CASES[0], "heatflow": True},
                                                        *CASES[1:]])  # fmt: skip
    with_charts = _request(base.bench, cases, tmp_path / "with")
    assert execute_run(with_charts) == 0
    no_charts = _request(base.bench, cases, tmp_path / "without")
    assert execute_run(dataclasses.replace(no_charts, charts=False)) == 0
    printed = capsys.readouterr().out
    assert f"  {len(CASES)} cases, 0 charts, 1 worker(s)" in printed
    drawn, bare = tmp_path / "with" / "chain" / NAME, tmp_path / "without" / "chain" / NAME
    charts = {name for name in _files(drawn) if name.endswith(".png")}
    assert {"charts/margins_bench.png", "cases/o/charts/history.png"} <= charts
    assert _files(bare) == _files(drawn) - charts
    for name in _files(bare) - {"run.json"}:
        assert (bare / name).read_bytes() == (drawn / name).read_bytes(), name
    assert json.loads((drawn / "run.json").read_text("utf-8"))["charts_drawn"] is True
    assert json.loads((bare / "run.json").read_text("utf-8"))["charts_drawn"] is False
    assert main(["plot", str(bare)]) == 0
    assert _files(bare) == _files(drawn)


def test_request_no_charts() -> None:
    """run --no-charts gives a request without charts; the default draws them."""
    assert request_of(build_parser().parse_args(["run", "g.json", "c.json"])).charts
    args = build_parser().parse_args(["run", "g.json", "c.json", "--no-charts"])
    assert not request_of(args).charts


_RACER = """
import json, os, sys, time
from pathlib import Path
import tcs.cases.run_cmd as run_cmd
from tcs.cases.assemble import EnvSetup
from tcs.cases.run_cmd import RunRequest, execute_run

a = json.loads(sys.argv[1])

def charts(run_dir):
    barrier = Path(a["barrier"])
    (barrier / str(os.getpid())).touch()
    end = time.monotonic() + 300.0
    while len(list(barrier.iterdir())) < 2 and time.monotonic() < end:
        time.sleep(0.002)
    path = run_dir / "charts" / "margins_bench.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    return [path]

run_cmd.draw_charts = charts
req = RunRequest(Path(a["graph"]), Path(a["cases"]), Path(a["study"]), Path(a["configs"]),
                 Path(a["out"]), 1, True, Path(a["cache"]), Path(a["root"]))
sys.exit(execute_run(req))
"""


def _racer(base: Base, out: Path, barrier: Path) -> subprocess.Popen[str]:
    """Start one run of the base case file in a new process."""
    bench = base.bench
    spec = {
        "graph": str(bench.graph), "cases": str(base.cases), "study": str(bench.study),
        "configs": str(bench.configs), "out": str(out), "cache": str(bench.root / "cache"),
        "root": str(bench.root), "barrier": str(barrier),
    }  # fmt: skip
    return subprocess.Popen(
        [sys.executable, "-c", _RACER, json.dumps(spec)],
        cwd=TOOL_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )  # fmt: skip


@pytest.mark.parametrize("round_", ["together", "held_1", "held_2"])
def test_two_runs_of_one_target(base: Base, tmp_path: Path, round_: str) -> None:
    """Two processes run the same case file into the same folder: started together, or the
    second started while the first holds its written temporary folder (so the second
    cleans leftovers then); both wait for each other before the swap. Both end with exit
    code 0 and the folder afterwards is one complete run with nothing left beside it."""
    out = tmp_path / "runs"
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    first = _racer(base, out, barrier)
    if round_.startswith("held"):
        end = time.monotonic() + 300.0
        while not any(barrier.iterdir()) and first.poll() is None and time.monotonic() < end:
            time.sleep(0.01)
    second = _racer(base, out, barrier)
    texts = [p.communicate(timeout=600)[0] for p in (first, second)]
    codes = [first.returncode, second.returncode]
    assert codes == [0, 0], "\n".join(texts)
    run_dir = out / "chain" / NAME
    assert _files(run_dir) == _files(base.run_dir)
    for name in ("summary.csv", "margins.csv"):
        assert (run_dir / name).read_bytes() == (base.run_dir / name).read_bytes()
    json.loads((run_dir / "run.json").read_text("utf-8"))
    assert sorted(p.name for p in run_dir.parent.iterdir() if p.name.startswith(NAME)) == [NAME]
