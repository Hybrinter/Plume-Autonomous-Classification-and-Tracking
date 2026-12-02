"""The strict field accessor."""

from tcs.inputs.load_reader import Fields, Sink


def test_unread_key_is_unknown() -> None:
    """Keys no accessor read are reported by done()."""
    sink = Sink("f.json")
    fields = Fields(sink, {"x_m": 1.0, "colour": "red"}, "nodes[a]")
    assert fields.number("x_m") == 1.0
    fields.done()
    assert [f.obj for f in sink.findings] == ["f.json:nodes[a].colour"]
    assert sink.failed


def test_bool_is_not_a_number() -> None:
    """true is not accepted as a number."""
    sink = Sink("f.json")
    fields = Fields(sink, {"g": True}, "")
    assert fields.opt_number("g") is None
    assert [f.rule for f in sink.findings] == ["S2"]
