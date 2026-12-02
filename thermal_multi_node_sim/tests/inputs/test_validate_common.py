"""Id rules and the finding collector."""

from tcs.inputs.validate_common import SEVERITY, Out, check_id, check_unique
from tcs.types import Severity


def test_check_id() -> None:
    """Well-formed ids pass; bad and reserved ids are S3."""
    out = Out("g.json")
    check_id(out, "nodes[a]", "kick_stbd2", "node id")
    assert out.findings == []
    check_id(out, "nodes[b]", "2kick", "node id")
    check_id(out, "nodes[c]", "mount", "node id")
    assert [f.rule for f in out.findings] == ["S3", "S3"]
    assert out.findings[0].obj == "g.json:nodes[b]"


def test_check_unique() -> None:
    """The second use of an id is reported."""
    out = Out("g.json")
    check_unique(out, [("a", "p1"), ("b", "p2"), ("a", "p3")], "id")
    assert [f.obj for f in out.findings] == ["g.json:p3"]


def test_severities() -> None:
    """Severities follow the spec table."""
    assert SEVERITY["S7"] is Severity.WARN
    assert SEVERITY["T4"] is Severity.INFO
    assert SEVERITY["K2"] is Severity.ERROR
    assert "O2" not in SEVERITY and "O4" not in SEVERITY
