"""Tests of tcs.cases.runner and tcs.cases.outputs: the chain solved and written."""

from pathlib import Path

from tcs.cases.assemble import EnvSetup
from tcs.cases.outputs import write_life
from tcs.cases.runner import RunOptions, make_env_run, solve_all
from tcs.cases.work import Executor
from tcs.report.tables import read_case_table, read_flows, read_history
from tcs.resolve.exchange import Life


def test_solve_and_write_the_chain(chain_setup: EnvSetup, tmp_path: Path) -> None:
    """Every case solves; picks, chart points, transient start and files."""
    options = RunOptions((Life.BOL,), None, False, tmp_path)
    er = make_env_run(chain_setup, options)
    with Executor(1, (chain_setup,)) as executor:
        solve_all([er], options, executor)
    orb = er.cases[("bol", "orb")]
    assert orb.chart_points == ["beta+0"]
    tr = er.cases[("bol", "tr")]
    assert [p.name for p in tr.points] == ["run"] and tr.rows
    first = tr.rows[0]
    assert abs(first.t_min_c - 0.0) < 1e-6 and first.converged is None
    assert er.solves == {"STEADY": 8, "CYCLIC": 8, "TRANSIENT": 4}
    written = write_life(er, Life.BOL, tmp_path / "bol", "0" * 64)
    names = sorted(p.relative_to(tmp_path / "bol").as_posix() for p in written)
    assert names == sorted([
        "tables/st.csv", "tables/orb.csv", "tables/tr.csv", "tables/orb__beta+0_history.csv",
        "tables/tr__run_history.csv", "tables/flows_orb__beta+0.csv", "states/orb__beta+0.json",
        "states/tr__run.json",
    ])  # fmt: skip
    rows = read_case_table(tmp_path / "bol" / "tables" / "orb.csv")
    assert len(rows) == 4 * 2 * 2 and rows[0].duty_actual is not None
    hist = read_history(tmp_path / "bol" / "tables" / "orb__beta+0_history.csv")
    assert hist.nodes == ("a", "b") and hist.rows[0].t_s == 0.0
    assert {r.mode for r in hist.rows} == {"on", "off"}
    assert read_flows(tmp_path / "bol" / "tables" / "flows_orb__beta+0.csv")
