"""Tables of rules O1, O4, P1 and the source check P2."""

import math
from collections.abc import Callable
from typing import Any

import pytest
from tcs.inputs.validate import ValidationReport
from tcs.inputs.validate_tables import src_sections
from tcs.types import Finding

Run = Callable[[Any], ValidationReport]
Mutate = Callable[[Any], list[Finding]]


def test_o1_fixed_finish_table(example: dict[str, Any], run: Run) -> None:
    """O1 lists the ten fixed-finish surfaces with net areas and shares."""
    report = run(example)
    rows = {row.surface: row for row in report.fixed_finishes}
    assert len(rows) == 10
    assert rows["jetson_outer"].area_m2 == pytest.approx(0.009)
    assert rows["vis_front"].area_m2 == pytest.approx(math.pi * 0.02**2)
    assert sum(row.share for row in rows.values()) == pytest.approx(0.1008, abs=5e-4)
    assert report.findings[0].rule != "O1" or report.findings[0].obj == "baseline.json:(table)"


def test_o4_coating_table(example: dict[str, Any], run: Run) -> None:
    """O4 lists every coating with both lives, emittance and minimum temperature."""
    rows = {row.id: row for row in run(example).coatings}
    assert list(rows) == ["az93", "azw_la2", "silver_teflon_10mil", "silver_teflon_5mil"]
    assert rows["azw_la2"].absorptance_eol == pytest.approx(0.1)
    assert rows["silver_teflon_5mil"].min_temp_c == pytest.approx(-40.0)
    assert rows["az93"].min_temp_c is None
    assert "specular" in (rows["silver_teflon_10mil"].note or "")


def test_p1_tables(example: dict[str, Any], run: Run) -> None:
    """P1 counts tags and selects the values that wait for Aegis by their note."""
    before = run(example).provenance
    assert before.counts["ASSUMED"] == len(before.assumed_open)
    assert {row.obj for row in before.waits_for_aegis} == {
        "on_facility.json:mount",
        "on_facility.json:finishes.pc_plate",
        "on_facility.json:nodes[facility]",
        "on_facility.json:nodes[neighbours]",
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
    assert src_sections("research/coating_requirements.md 4.2") == []
