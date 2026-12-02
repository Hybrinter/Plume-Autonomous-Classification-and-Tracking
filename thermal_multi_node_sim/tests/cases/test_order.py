"""Tests of tcs.cases.order: solve levels and dependents."""

import json
from typing import Any

import pytest
from tcs.cases.order import dependents, solve_levels
from tcs.inputs.case_schema import CaseDef, resolve_cases
from tcs.inputs.load import cases_from_text

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "kind": "orbit", "beta_deg": 0.0, "flux": "bench_low",
                         "schedule": "win", "life": "bol"}  # fmt: skip


def _cases(*cases: dict[str, Any]) -> tuple[CaseDef, ...]:
    """Resolved cases of a case file made of the given entries."""
    entries = [{"title": "t", **c} for c in cases]
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": entries})
    loaded = cases_from_text(text, "t.json")
    assert loaded.value is not None, loaded.findings
    return resolve_cases(loaded.value)


def _transient(cid: str, end_of: str | None, settle: str | None = None) -> dict[str, Any]:
    """A transient like orbit o with an end_of or uniform start."""
    start = {"end_of": end_of} if end_of is not None else {"uniform_c": 20.0}
    stop: dict[str, Any] = {"duration_h": 1.0}
    if settle is not None:
        stop = {"until_settled": {"reference": settle}}
    return {"id": cid, "kind": "transient", "like": "o", "start": start, **stop}


def _file() -> tuple[CaseDef, ...]:
    """Bounds, an orbit and a chain of transients, written out of order."""
    return _cases(
        _transient("t2", "t1"),
        {**PLACE, "id": "hot", "kind": "bound_hot", "mode": "on", "beta_deg": 0.0},
        _transient("t1", "o", "o"),
        {**ORBIT, "id": "o"},
        {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
        _transient("t0", None),
        _transient("t3", "t2"),
    )


def test_levels_follow_the_references() -> None:
    """Bounds and orbits first, then each transient after the cases it refers to."""
    assert solve_levels(_file()) == (("hot", "o", "cold"), ("t1", "t0"), ("t2",), ("t3",))
    assert solve_levels(()) == ()


def test_dependents_are_direct_and_indirect() -> None:
    """Every case that depends on a case, in file order."""
    cases = _file()
    assert dependents(cases, "o") == ("t2", "t1", "t3")
    assert dependents(cases, "t2") == ("t3",)
    assert dependents(cases, "hot") == ()


def test_cycle_raises() -> None:
    """Two transients that end on each other are a cycle."""
    cases = _cases({**ORBIT, "id": "o"}, _transient("a", "b"), _transient("b", "a"))
    with pytest.raises(ValueError, match="cycle"):
        solve_levels(cases)


def test_missing_reference_raises() -> None:
    """A reference to no case of the file raises."""
    cases = _cases({**ORBIT, "id": "o"}, _transient("a", "nothing"))
    with pytest.raises(ValueError, match="nothing"):
        solve_levels(cases)
