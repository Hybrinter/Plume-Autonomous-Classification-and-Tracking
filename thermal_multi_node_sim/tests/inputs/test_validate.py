"""The example files pass every static rule with no ERROR and no WARN."""

from pathlib import Path

from tcs.inputs.load import load_inputs, read_inputs_sections
from tcs.inputs.validate import has_error, validate_all
from tcs.types import Finding, Severity

ROOT = Path(__file__).resolve().parents[2]


def test_examples_clean() -> None:
    """The installed examples load and validate without ERROR or WARN."""
    envs = [ROOT / "environments" / f"{n}.json" for n in ("on_facility", "transfer", "worksite")]
    inputs = load_inputs(ROOT / "graphs" / "baseline.json", envs, ROOT / "study.json")
    assert inputs.graph is not None and inputs.study is not None
    assert len(inputs.environments) == 3
    report = validate_all(inputs, read_inputs_sections(ROOT / "INPUTS.md"))
    bad = [f for f in report.findings if f.severity is not Severity.INFO]
    assert bad == []
    assert [f.rule for f in report.findings[:2]] == ["O1", "P1"]
    assert not any(f.rule in ("O2", "O4") for f in report.findings)
    assert len(report.finishes) == 38


def test_has_error() -> None:
    """has_error sees an ERROR among other findings."""
    info = Finding("T4", Severity.INFO, "a.json:x", "m")
    error = Finding("S2", Severity.ERROR, "a.json:y", "m")
    assert not has_error([info])
    assert has_error([info, error])
