"""Tests of tcs.cases.runner: the cases a subset needs, level-by-level solving, blocked
cases, the main-process threshold and the assemblers a solve hands on."""

import json
from typing import Any

import numpy as np
import pytest
from tcs.cases import runner
from tcs.cases.assemble import EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.runner import needed_cases, solve_processes, solve_run
from tcs.cases.solve_case import Failed, TransientSolution
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip


def _cases(*entries: dict[str, Any]) -> list[CaseDef]:
    """Resolved cases of a case file made of the entries."""
    items = [{"title": e["id"], **e} for e in entries]
    loaded = cases_from_text(json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": items}),
                             "t.json")  # fmt: skip
    assert loaded.value is not None, loaded.findings
    return list(resolve_cases(loaded.value))


def _tr(cid: str, ref: str) -> dict[str, Any]:
    """A one-orbit transient like o that starts at the end of ``ref``."""
    return {"id": cid, "kind": "transient", "like": "o", "start": {"end_of": ref},
            "duration_orbits": 1}  # fmt: skip


CASES = _cases(
    {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
    ORBIT,
    _tr("t1", "o"),
    _tr("t2", "t1"),
    {"id": "u", "kind": "transient", "like": "o", "start": {"uniform_c": 10.0},
     "duration_orbits": 1},
)  # fmt: skip


def test_needed_cases() -> None:
    """A wanted case brings every case it refers to, in file order."""
    assert [c.id for c in needed_cases(CASES, None)] == ["cold", "o", "t1", "t2", "u"]
    assert [c.id for c in needed_cases(CASES, ["t2"])] == ["o", "t1", "t2"]
    assert [c.id for c in needed_cases(CASES, {"cold", "u", "nothing"})] == ["cold", "u"]


def test_solve_run_in_order(chain_setup: EnvSetup) -> None:
    """Every case solved in file order; a chained transient starts at the end of the one
    before; a subset solves only what it needs."""
    sols = solve_run({"bench": chain_setup}, CASES, None, {}, 1, ViewStore()).solutions
    assert list(sols) == ["cold", "o", "t1", "t2", "u"]
    t1, t2 = sols["t1"], sols["t2"]
    assert isinstance(t1, TransientSolution) and isinstance(t2, TransientSolution)
    np.testing.assert_array_equal(t2.start_k, t1.run.final_k)
    part = solve_run({"bench": chain_setup}, CASES, ["t1"], {}, 1, ViewStore()).solutions
    assert list(part) == ["o", "t1"]
    p1 = part["t1"]
    assert isinstance(p1, TransientSolution)
    np.testing.assert_array_equal(p1.run.final_k, t1.run.final_k)


def test_blocked_cases(chain_setup: EnvSetup) -> None:
    """A failed orbit blocks its transient and the one after; the others are solved."""
    broken = [c if c.id != "o" else _cases({**ORBIT, "schedule": "nothing"})[0] for c in CASES]
    sols = solve_run({"bench": chain_setup}, broken, None, {}, 1, ViewStore()).solutions
    o, t1, t2 = sols["o"], sols["t1"], sols["t2"]
    assert isinstance(o, Failed) and o.blocked_by is None
    assert isinstance(t1, Failed) and t1.blocked_by == "o"
    assert isinstance(t2, Failed) and t2.blocked_by == "t1"
    assert not isinstance(sols["cold"], Failed)
    assert isinstance(sols["u"], TransientSolution)


def test_solve_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Below the threshold, or with one worker, this process solves; else the pool."""
    limit = runner.POOL_MIN_CASES
    assert solve_processes(limit - 1, 6) == 1
    assert solve_processes(limit, 6) == 6
    assert solve_processes(10 * limit, 1) == 1
    monkeypatch.setattr(runner, "POOL_MIN_CASES", 2)
    assert solve_processes(1, 4) == 1 and solve_processes(2, 4) == 4


def test_solve_run_hands_on_its_assemblers(chain_setup: EnvSetup) -> None:
    """solve_run gives one process and the assemblers of this process, which hold the store
    given; its solutions equal those of a solve with a store of its own."""
    store = ViewStore()
    run = solve_run({"bench": chain_setup}, CASES, None, {}, 1, store)
    assert run.processes == 1 and list(run.assemblers) == ["bench"]
    asm = run.assemblers["bench"]
    assert asm.setup is chain_setup and asm.views is store and len(store) == 1
    plain = solve_run({"bench": chain_setup}, CASES, None, {}, 1, ViewStore()).solutions
    assert list(plain) == list(run.solutions)
    a, b = plain["t2"], run.solutions["t2"]
    assert isinstance(a, TransientSolution) and isinstance(b, TransientSolution)
    np.testing.assert_array_equal(a.run.final_k, b.run.final_k)
