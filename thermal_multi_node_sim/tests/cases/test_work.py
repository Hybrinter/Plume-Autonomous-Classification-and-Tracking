"""Tests of tcs.cases.work: tasks solved in this process and in a spawn pool."""

import json
import pickle
from typing import Any

import numpy as np
from tcs.cases.assemble import EnvSetup
from tcs.cases.solve_case import OrbitSolution, TransientSolution
from tcs.cases.work import Executor, SolveTask, init_worker, run_task
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip


def _cases() -> dict[str, CaseDef]:
    """An orbit, a second orbit at another beta and a transient from a state map."""
    items = [
        {"title": "o", **ORBIT},
        {"title": "o30", **ORBIT, "id": "o30", "beta_deg": 30.0},
        {"id": "t", "title": "t", "kind": "transient", "like": "o",
         "start": {"state_file": "s.json", "default_c": 5.0}, "duration_orbits": 1},
    ]  # fmt: skip
    loaded = cases_from_text(json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": items}),
                             "t.json")  # fmt: skip
    assert loaded.value is not None, loaded.findings
    return {c.id: c for c in resolve_cases(loaded.value)}


def test_run_task_uses_the_state_map(chain_setup: EnvSetup) -> None:
    """A task carries its state map; the task pickles."""
    init_worker((chain_setup,))
    task = SolveTask(_cases()["t"], 0, {}, {"a": 30.0})
    assert pickle.loads(pickle.dumps(task)).case.id == "t"
    sol = run_task(task)
    assert isinstance(sol, TransientSolution)
    names = [n.name for n in sol.problem.network.nodes]
    assert sol.start_k[names.index("a")] == 303.15 and sol.start_k[names.index("b")] == 278.15


def test_pool_and_serial_agree(chain_setup: EnvSetup) -> None:
    """Two spawn workers give the same solutions, in task order, as this process."""
    cases = _cases()
    tasks = [SolveTask(cases["o30"], 0, {}, None), SolveTask(cases["o"], 0, {}, None)]
    with Executor(1, (chain_setup,)) as ex:
        serial = ex.run(tasks)
    with Executor(2, (chain_setup,)) as ex:
        pooled = ex.run(tasks)
    assert [s.case.id for s in pooled] == ["o30", "o"]
    for a, b in zip(serial, pooled, strict=True):
        assert isinstance(a, OrbitSolution) and isinstance(b, OrbitSolution)
        np.testing.assert_array_equal(a.result.t_max_k, b.result.t_max_k)
        assert a.result.orbits == b.result.orbits
