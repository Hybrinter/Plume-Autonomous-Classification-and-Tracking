"""Tests of tcs.report.validation_md: section order, severity order, escaping, duplicates."""

from tcs.inputs.validate_tables import FinishRow, ProvenanceRow, ProvenanceTable
from tcs.report.validation_md import count_by_severity, render_validation_md, unique_findings
from tcs.types import Finding, Severity

FINISHES = (
    FinishRow("jetson_outer", "jetson", "pcb_conformal", 0.009, 0.035, 0.8, 0.85, 0.9, None),
    FinishRow("cover_outer", "cover", "silver_teflon_10mil", 0.02, 0.08, 0.08, 0.1, 0.81, -40.0),
    FinishRow("odd", "cover", "unknown", 0.001, 0.004, None, None, None, None),
)
PROV = ProvenanceTable(
    {"GIVEN": 3, "ASSUMED": 1},
    (ProvenanceRow("g.json:mount", "ASSUMED", None, "Waits for Aegis"),),
    (ProvenanceRow("g.json:mount", "ASSUMED", None, "Waits for Aegis"),),
)
FINDINGS = [
    Finding("K3", Severity.INFO, "e.json:sky[a]", "overlaps b"),
    Finding("G6", Severity.WARN, "e.json:(geometry)", "moved | by 0.02"),
    Finding("G1", Severity.ERROR, "g.json:nodes[a].surfaces[s]", "bad\nshape"),
    Finding("K3", Severity.INFO, "e.json:sky[a]", "overlaps b"),
]


def _text() -> str:
    """The rendered page."""
    return render_validation_md("baseline", FINISHES, FINDINGS, PROV, ["on_facility"])


def test_section_order() -> None:
    """Finish table, findings by severity, then provenance."""
    text = _text()
    order = [
        text.index("## Payload surfaces and their finishes (O1)"),
        text.index("### ERROR (1)"),
        text.index("### WARN (1)"),
        text.index("### INFO (1)"),
        text.index("## Provenance (P1)"),
        text.index("### Values that wait for Aegis (1)"),
        text.index("### ASSUMED and OPEN values (1)"),
    ]
    assert order == sorted(order)
    assert text.startswith("# Validation of baseline\n")
    assert "Findings: 1 ERROR, 1 WARN, 1 INFO." in text


def test_finish_table_has_optics_per_life() -> None:
    """Each surface row gives its finish with absorptance bol and eol, emittance, minimum."""
    text = _text()
    assert (
        "| Surface | Node | Finish | Area (m^2) | Share of payload area | Absorptance bol "
        "| Absorptance eol | Emittance | Min temp (C) |"
    ) in text
    assert (
        "| cover_outer | cover | silver_teflon_10mil | 0.020000 | 8.00 % | 0.080 | 0.100 "
        "| 0.810 | -40.0 |"
    ) in text
    assert "| odd | cover | unknown | 0.001000 | 0.40 % |  |  |  |  |" in text
    assert "| total | | | 0.030000 | 11.90 % | | | | |" in text


def test_no_coating_left() -> None:
    """The page has no coating section, word or swept-coating sentence."""
    text = _text()
    assert "coating" not in text.lower() and "swept" not in text and "O4" not in text


def test_cells_are_escaped_and_ascii() -> None:
    """A pipe and a line break inside a message do not break the table."""
    text = _text()
    assert "moved \\| by 0.02" in text and "bad shape" in text
    assert text.isascii() and text.endswith("\n") and not text.endswith("\n\n")
    assert "| jetson_outer | jetson | pcb_conformal | 0.009000 | 3.50 % | 0.800 | 0.850" in text


def test_duplicates_listed_once() -> None:
    """Equal findings appear once and count once."""
    unique = unique_findings(FINDINGS)
    assert len(unique) == 3
    assert count_by_severity(unique) == {Severity.ERROR: 1, Severity.WARN: 1, Severity.INFO: 1}
    assert _text().count("overlaps b") == 1


def test_empty_sections() -> None:
    """Empty tables and severities say None."""
    empty = ProvenanceTable({}, (), ())
    text = render_validation_md("x", (), [], empty, [])
    assert text.count("None.") == 6 and "Environments: none." in text
