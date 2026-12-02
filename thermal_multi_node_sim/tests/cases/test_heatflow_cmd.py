"""Tests of the heatflow command (tcs.cases.heatflow_cmd) on the tray run bench with
reduced geometry: an orbit case, a bound with and without --flux, wrong requests, the
files in the case folder and the exit codes."""

import json
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Protocol

import pytest
import tcs.cases.heatflow_cmd as heatflow_cmd
from tcs.cases.bounds import bound_fluxes
from tcs.cases.heatflow_cmd import HeatflowRequest, execute_heatflow, request_of
from tcs.cases.runner import SolveRun
from tcs.cases.solve_case import CaseSolution, Failed
from tcs.check_cmd import TOOL_ROOT
from tcs.cli import build_parser
from tcs.inputs.case_schema import CaseDef
from tcs.inputs.load import load_study
from tcs.report.tables import read_flows
from tcs.types import Side

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip
CASES: list[dict[str, Any]] = [
    {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0},
    {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    ORBIT,
    {"id": "warm", "kind": "transient", "like": "o", "start": {"uniform_c": 20.0},
     "duration_orbits": 1},
]  # fmt: skip
NAME = "hf_cases"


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


@pytest.fixture
def cases_file(
    tray_run_bench: Bench,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
) -> Path:
    """The case file of the tests, beside the bench."""
    return case_file_writer(tray_run_bench.root / "cases", NAME, CASES)


def _run(bench: Bench, cases: Path, out: Path, case: str, flux: str | None = None) -> int:
    """Run the command on the bench."""
    req = HeatflowRequest(
        bench.graph, cases, bench.study, case, flux, bench.configs, out, 1, False,
        bench.root / "cache", bench.root,
    )  # fmt: skip
    return execute_heatflow(req)


def _page(path: Path) -> dict[str, Any]:
    """The JSON data embedded in a page."""
    text = path.read_text("utf-8")
    start = text.index('<script id="view-data" type="application/json">')
    start = text.index(">", start) + 1
    end = text.index("</script>", start)
    data: dict[str, Any] = json.loads(text[start:end].replace("<\\/", "</"))
    return data


def _files(folder: Path) -> set[str]:
    """Every file under a folder, as POSIX paths relative to it."""
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def _high(bench: Bench) -> tuple[str, ...]:
    """The high flux sets of the bench study."""
    study = load_study(bench.study).value
    assert study is not None
    return bound_fluxes(study, Side.HIGH)


def test_orbit_case(
    tray_run_bench: Bench, cases_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An orbit case: flows.csv and heatflow.html in its case folder; the resolved file
    where check writes it; other files of the run folder are left alone."""
    out = tmp_path / "runs"
    run_dir = out / "chain" / NAME
    run_dir.mkdir(parents=True)
    (run_dir / "summary.csv").write_text("old", encoding="utf-8")
    assert _run(tray_run_bench, cases_file, out, "o") == 0
    printed = capsys.readouterr().out
    folder = run_dir / "cases" / "o"
    assert _files(folder) == {"flows.csv", "heatflow.html"}
    assert (run_dir / "summary.csv").read_text("utf-8") == "old"
    assert (out / "chain" / "bench" / "resolved" / "p.json").is_file()
    assert not (out / "chain" / "view.html").exists()
    assert "wrote" in printed and "heatflow.html" in printed
    data = _page(folder / "heatflow.html")
    flows = data["flows"]
    assert (flows["case"], flows["flux"], flows["life"]) == ("o", "bench_low", "bol")
    assert (flows["environment"], flows["pose"]) == ("bench", "p")
    assert set(flows["temps_c"]) == {"a", "b", "tray"}
    assert len(flows["rows"]) == len(read_flows(folder / "flows.csv")) > 0
    assert [s["pose"] for s in data["scenes"]] == ["p"]
    assert _run(tray_run_bench, cases_file, out, "o", "bench_low") == 0


def test_bound_case_with_and_without_flux(
    tray_run_bench: Bench, cases_file: Path, tmp_path: Path
) -> None:
    """A bound writes one pair per flux set of its side, or only the --flux pair."""
    high = _high(tray_run_bench)
    out = tmp_path / "runs"
    assert _run(tray_run_bench, cases_file, out, "hot") == 0
    folder = out / "chain" / NAME / "cases" / "hot"
    want = {f"flows_{f}.csv" for f in high} | {f"heatflow_{f}.html" for f in high}
    assert _files(folder) == want
    flows = _page(folder / f"heatflow_{high[0]}.html")["flows"]
    assert (flows["case"], flows["flux"], flows["life"]) == ("hot", high[0], None)
    one = tmp_path / "one"
    assert _run(tray_run_bench, cases_file, one, "hot", high[-1]) == 0
    folder = one / "chain" / NAME / "cases" / "hot"
    assert _files(folder) == {f"flows_{high[-1]}.csv", f"heatflow_{high[-1]}.html"}


def test_wrong_requests(
    tray_run_bench: Bench, cases_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unknown case, a transient, a flux set not of the case: exit 1, nothing written."""
    out = tmp_path / "runs"
    assert _run(tray_run_bench, cases_file, out, "nope") == 1
    assert "case 'nope' is not in the case file; bound and orbit cases: hot, cold, o" in (
        capsys.readouterr().out
    )
    assert _run(tray_run_bench, cases_file, out, "warm") == 1
    assert "'warm' is a transient" in capsys.readouterr().out
    assert _run(tray_run_bench, cases_file, out, "cold", _high(tray_run_bench)[0]) == 1
    assert "has the flux sets" in capsys.readouterr().out
    assert _run(tray_run_bench, cases_file, out, "o", "low_olr") == 1
    assert "has flux set 'bench_low' only" in capsys.readouterr().out
    assert not out.exists()


def test_input_error_stops(
    tray_run_bench: Bench,
    case_file_writer: Callable[[Path, str, list[dict[str, Any]]], Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An input ERROR (unknown environment) gives exit 1 with the findings."""
    bad = [{**ORBIT, "environment": "nowhere"}]
    cases = case_file_writer(tmp_path / "c", NAME, bad)
    assert _run(tray_run_bench, cases, tmp_path / "runs", "o") == 1
    printed = capsys.readouterr().out
    assert "not solved" in printed and "ERROR" in printed


def test_failed_solve(
    tray_run_bench: Bench,
    cases_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed solve gives exit 1 and writes nothing into the case folder."""

    def failed(
        setups: object, cases: Sequence[CaseDef], wanted: Collection[str], *rest: object
    ) -> SolveRun:
        """Every wanted case fails."""
        lost = {c.id: Failed(c, "no root", None) for c in cases if c.id in wanted}
        solutions: dict[str, CaseSolution] = dict(lost)
        return SolveRun(solutions, 1, {})

    monkeypatch.setattr(heatflow_cmd, "solve_run", failed)
    out = tmp_path / "runs"
    assert _run(tray_run_bench, cases_file, out, "o") == 1
    assert "case 'o' failed: no root" in capsys.readouterr().out
    assert not (out / "chain" / NAME).exists()


def test_not_converged_is_written_with_exit_1(
    tray_run_bench: Bench,
    cases_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    configs_writer: Callable[[Path, dict[str, dict[str, Any]]], Path],
) -> None:
    """An orbit that does not converge is written; its E2 ERROR gives exit 1."""
    folder = configs_writer(tmp_path / "cfg", {"orbit.json": {"max_orbits": 1}})
    req = HeatflowRequest(
        tray_run_bench.graph, cases_file, tray_run_bench.study, "o", None, folder,
        tmp_path / "runs", 1, False, tray_run_bench.root / "cache", tray_run_bench.root,
    )  # fmt: skip
    assert execute_heatflow(req) == 1
    assert "ERROR E2" in capsys.readouterr().out
    assert (tmp_path / "runs" / "chain" / NAME / "cases" / "o" / "heatflow.html").is_file()


def test_request_of_the_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defaults: the tool folder, the installed configs, TCS_WORKERS workers, the cache on."""
    monkeypatch.setenv("TCS_WORKERS", "6")
    args = build_parser().parse_args(["heatflow", "g.json", "c.json", "--case", "x"])
    req = request_of(args)
    assert (req.case, req.flux, req.workers, req.use_cache) == ("x", None, 6, True)
    assert req.out_root == TOOL_ROOT / "runs" and req.root == TOOL_ROOT
    args = build_parser().parse_args(
        ["heatflow", "g", "c", "--case", "x", "--flux", "f", "--workers", "3", "--no-cache"]
    )
    req = request_of(args)
    assert (req.flux, req.workers, req.use_cache) == ("f", 3, False)
