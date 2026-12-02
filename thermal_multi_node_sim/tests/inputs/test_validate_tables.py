"""Tables of rules O1 and P1 and the source check P2."""

import math
from collections.abc import Callable
from typing import Any

import pytest
from tcs.inputs.validate import ValidationReport
from tcs.inputs.validate_tables import src_sections
from tcs.types import Finding

Run = Callable[[Any], ValidationReport]
Mutate = Callable[[Any], list[Finding]]


def test_o1_finish_table(example: dict[str, Any], run: Run) -> None:
    """O1 lists every payload surface with its finish, net area, share and optics."""
    report = run(example)
    rows = {row.surface: row for row in report.finishes}
    assert len(rows) == 38
    assert rows["jetson_outer"].area_m2 == pytest.approx(0.009)
    assert rows["vis_front"].area_m2 == pytest.approx(math.pi * 0.02**2)
    assert sum(row.share for row in rows.values()) == pytest.approx(1.0)
    others = [row for row in rows.values() if row.finish != "silver_teflon_10mil"]
    assert len(others) == 10
    assert sum(row.share for row in others) == pytest.approx(0.1008, abs=5e-4)
    tape = rows["stbd_outer"]
    assert (tape.absorptance_bol, tape.absorptance_eol, tape.emittance) == (0.08, 0.1, 0.81)
    assert tape.min_temp_c == pytest.approx(-40.0)
    glass = rows["vis_front"]
    assert glass.absorptance_bol == glass.absorptance_eol and glass.min_temp_c is None
    o1 = [f for f in report.findings if f.rule == "O1"]
    assert [f.obj for f in o1] == ["baseline.json:(table)"]
    assert "silver_teflon_10mil 89.9%" in o1[0].message


def test_o1_unknown_finish_row(example: dict[str, Any], run: Run) -> None:
    """A surface whose finish is not defined has a row without optics."""
    example["graph"]["nodes"][8]["surfaces"][0]["finish"] = "az93"
    rows = {row.surface: row for row in run(example).finishes}
    row = rows[example["graph"]["nodes"][8]["surfaces"][0]["id"]]
    assert row.finish == "az93" and row.absorptance_bol is None and row.emittance is None


def test_p1_tables(example: dict[str, Any], run: Run) -> None:
    """P1 counts tags and selects the values that wait for Aegis by their note."""
    before = run(example).provenance
    assert before.counts["ASSUMED"] == len(before.assumed_open)
    assert {row.obj for row in before.waits_for_aegis} == {
        "on_facility.json:nodes[neighbours]",
        "on_facility.json:nodes[neighbours].surfaces[facility_underside]",
    }
    example["envs"]["transfer"]["mount"]["note"] = "Waits for Aegis (question 18)"
    after = run(example).provenance
    assert len(after.waits_for_aegis) == len(before.waits_for_aegis) + 1


def test_p2_unknown_section(example: dict[str, Any], new_findings: Mutate) -> None:
    """A src naming a section INPUTS.md does not have is P2."""
    example["graph"]["materials"]["copper"]["src"] = "INPUTS 8.4, 9.9 (typo)"
    found = new_findings(example)
    assert {f.rule for f in found} == {"P2"}
    assert "9.9" in found[0].message


def test_src_sections() -> None:
    """Section lists are read after the word INPUTS only."""
    assert src_sections("INPUTS 4, 8A.3") == ["4", "8A.3"]
    assert src_sections("INPUTS 8A.1; research/x.md") == ["8A.1"]
    assert src_sections("INPUTS 5.2 (0 W while holding)") == ["5.2"]
    assert src_sections("research/orbital_heating.md 3.2") == []
