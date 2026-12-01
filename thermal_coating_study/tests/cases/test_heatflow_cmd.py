"""Tests of the heatflow command (tcs.cases.heatflow_cmd) and of the heat-flow pages that run
writes, on the chain and plate benches."""

import argparse
import copy
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tcs.cases.heatflow_cmd import request_problem
from tcs.cli import main
from tcs.inputs.load import load_inputs
from tcs.report.tables import read_flows

BOUNDARY = {"sink", "space"}


def _page(path: Path) -> dict[str, Any]:
    """The JSON data embedded in a page."""
    text = path.read_text("utf-8")
    start = text.index('<script id="view-data" type="application/json">')
    start = text.index(">", start) + 1
    end = text.index("</script>", start)
    data: dict[str, Any] = json.loads(text[start:end].replace("<\\/", "</"))
    return data


def _net_into_nodes(rows: list[list[Any]]) -> dict[str, float]:
    """Net mean flow into every node from conductor, radiation, power and env rows."""
    net: dict[str, float] = {}
    for kind, _id, a, b, mean, _lo, _hi in rows:
        if kind in ("conductor", "radiation"):
            net[a] = net.get(a, 0.0) - mean
            net[b] = net.get(b, 0.0) + mean
        elif kind in ("power", "env_solar", "env_albedo", "env_earth_ir"):
            net[a] = net.get(a, 0.0) + mean
    return net


def _heatflow(files: tuple[Path, Path, Path], out: Path, *extra: str) -> int:
    """Run the heatflow command on a bench into ``out``."""
    graph, env, study = files
    return main(["heatflow", str(graph), "--env", str(env), "--study", str(study),
                 "--out", str(out), "--no-cache", *extra])  # fmt: skip


def _check_page(page: Path, csv: Path, coatings: list[str], nodes: set[str]) -> dict[str, Any]:
    """Structure of a heat-flow page: every coating, every node, rows equal to the CSV."""
    data = _page(page)
    flows = data["flows"]
    assert list(flows["coatings"]) == coatings
    table = read_flows(csv)
    for coating, block in flows["coatings"].items():
        assert set(block["temps_c"]) == nodes
        mine = [r for r in table if r.coating == coating]
        assert len(mine) == len(block["rows"]) > 0
        for row, cells in zip(mine, block["rows"], strict=True):
            assert cells[0] == row.kind.value.lower() and cells[1:4] == [row.id, row.a, row.b]
            assert cells[4] == pytest.approx(row.mean_w, rel=1e-5, abs=1e-9)
    return data


def test_heatflow_steady_point(
    chain: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A steady point: page, flow table and state file; each floating node balances."""
    out = tmp_path / "runs"
    assert _heatflow(chain, out, "--life", "eol", "--case", "st", "--beta", "45") == 0
    printed = capsys.readouterr().out
    life = out / "chain" / "bench" / "eol"
    page = life / "heatflow" / "st__beta+45.html"
    csv = life / "tables" / "flows_st__beta+45.csv"
    state = json.loads((life / "states" / "st__beta+45.json").read_text("utf-8"))
    assert "wrote" in printed and page.is_file()
    study = json.loads(chain[2].read_text("utf-8"))
    coatings = [c["id"] for c in study["coatings"]]
    data = _check_page(page, csv, coatings, {"a", "b"})
    assert data["flows"]["case"] == "st" and data["flows"]["life"] == "eol"
    assert [s["pose"] for s in data["scenes"]] == ["p"]
    assert state["at"] == "steady state" and list(state["temps_c"]) == coatings
    for block in data["flows"]["coatings"].values():
        net = _net_into_nodes(block["rows"])
        assert {n for n in net if n not in BOUNDARY} == {"a", "b"}
        for node, value in net.items():
            if node not in BOUNDARY:
                assert abs(value) < 1e-6, (node, value)
        assert abs(net["sink"] - 10.0) < 1e-6
    assert not (out / "chain" / "bench" / "resolved").exists()


def test_heatflow_one_coating_with_sun(
    plate: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One coating: the sunlit plate balances absorbed Sun against radiation to space."""
    study = json.loads(plate[2].read_text("utf-8"))
    study["schedules"] = {"off": study["schedules"]["off"]}
    plate[2].write_text(json.dumps(study), encoding="utf-8")
    out = tmp_path / "runs"
    code = _heatflow(plate, out, "--life", "bol", "--case", "st", "--beta", "90",
                     "--coating", "az93")  # fmt: skip
    assert code == 0, capsys.readouterr().out
    life = out / "plate" / "sun" / "bol"
    data = _check_page(life / "heatflow" / "st__beta+90.html",
                       life / "tables" / "flows_st__beta+90.csv", ["az93"], {"pl"})  # fmt: skip
    rows = data["flows"]["coatings"]["az93"]["rows"]
    solar = sum(r[4] for r in rows if r[0] == "env_solar")
    to_space = sum(r[4] for r in rows if r[0] == "surface_net_to_space")
    assert solar > 0.1
    assert to_space == pytest.approx(solar, rel=1e-4)
    assert abs(_net_into_nodes(rows)["pl"]) < 1e-4 * solar


def test_run_writes_heatflow_pages(
    chain: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """run writes one page per heatflow entry; the heatflow command repeats it exactly."""
    graph, env, study = chain
    out = tmp_path / "runs"
    args = ["run", str(graph), "--env", str(env), "--study", str(study), "--out", str(out),
            "--workers", "1", "--no-cache", "--life", "eol"]  # fmt: skip
    assert main(args) == 0, capsys.readouterr().out
    life = out / "chain" / "bench" / "eol"
    (page,) = sorted((life / "heatflow").glob("*.html"))
    case, point = page.stem.split("__")
    assert case == "orb"
    csv = life / "tables" / f"flows_{case}__{point}.csv"
    coatings = [c["id"] for c in json.loads(study.read_text("utf-8"))["coatings"]]
    data = _check_page(page, csv, coatings, {"a", "b"})
    for block in data["flows"]["coatings"].values():
        net = _net_into_nodes(block["rows"])
        for node in ("a", "b"):
            assert abs(net[node]) < 1e-3 * 10.0, (node, net[node])
    beta = point.removeprefix("beta")
    first = csv.read_bytes()
    out2 = tmp_path / "again"
    assert _heatflow(chain, out2, "--life", "eol", "--case", "orb", "--beta", beta) == 0
    again = out2 / "chain" / "bench" / "eol"
    assert (again / "tables" / csv.name).read_bytes() == first
    assert (again / "heatflow" / page.name).read_bytes() == page.read_bytes()


def _request(
    case: str = "orb", coating: str | None = None, duty: float | None = None,
    attitude: int | None = None,
) -> argparse.Namespace:  # fmt: skip
    """A Namespace with the request options."""
    return argparse.Namespace(case=case, coating=coating, duty=duty, attitude=attitude)


def test_request_problems(
    bench_writer: Callable[..., tuple[Path, Path, Path]],
    chain_dicts: tuple[dict[str, Any], ...],
    tmp_path: Path,
) -> None:
    """Unknown case or coating, a transient, duty and attitude give one clear message."""
    graph, env_d, study_d = chain_dicts
    files = bench_writer(tmp_path / "in", graph, env_d, study_d)
    inputs = load_inputs(files[0], [files[1]], files[2])
    env, study = inputs.environments[0], inputs.study
    assert study is not None

    def problem(case: str = "orb", coating: str | None = None, duty: float | None = None,
                attitude: int | None = None) -> str | None:  # fmt: skip
        """Message of a request."""
        return request_problem(env, study, _request(case, coating, duty, attitude))[1]

    req, msg = request_problem(env, study, _request())
    assert msg is None and req is not None
    assert req.duty == pytest.approx(0.3) and req.orientation is None and len(req.coatings) == 4
    assert "case 'nope' is not in bench.json; choose one of: st, orb" in str(problem(case="nope"))
    assert "is a transient" in str(problem(case="tr"))
    assert "coating 'x' is not in the study" in str(problem(coating="x"))
    assert "constant schedule; leave out --duty" in str(problem(case="st", duty=0.5))
    assert "give a value from 0 to 1" in str(problem(duty=1.5))
    assert "station environment" in str(problem(attitude=3))
    swept = replace(env, cases=tuple(
        replace(c, duty=(0.2, 0.5)) if c.id == "orb" else c for c in env.cases))  # fmt: skip
    msg = request_problem(swept, study, _request())[1]
    assert msg == "case 'orb' sweeps duty (0.2, 0.5); give one with --duty"
    assert request_problem(swept, study, _request(duty=0.5))[1] is None


def test_request_attitude_in_a_free_environment(
    bench_writer: Callable[..., tuple[Path, Path, Path]],
    chain_dicts: tuple[dict[str, Any], ...],
    tmp_path: Path,
) -> None:
    """A free environment takes orientations 0 to 23; the default is the case's first."""
    graph, env_d, study_d = chain_dicts
    env_d = copy.deepcopy(env_d)
    env_d["attitude"] = {"kind": "free", "set": "axis_aligned_24"}
    for case in env_d["cases"]:
        case.pop("attitude", None)
    env_d["cases"][1]["orientations"] = [5, 6]
    files = bench_writer(tmp_path / "in", graph, env_d, study_d)
    inputs = load_inputs(files[0], [files[1]], files[2])
    env, study = inputs.environments[0], inputs.study
    assert study is not None
    req, _ = request_problem(env, study, _request())
    assert req is not None and req.orientation == 5
    req, _ = request_problem(env, study, _request(attitude=23))
    assert req is not None and req.orientation == 23
    msg = request_problem(env, study, _request(attitude=24))[1]
    assert msg == "--attitude 24: bench has orientations 0 to 23"
