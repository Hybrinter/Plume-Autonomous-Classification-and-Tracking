"""Strict JSON parsing."""

from tcs.inputs.load_json import JsonObject, parse_json


def test_duplicates_remembered() -> None:
    """A key written twice is recorded; the last value wins."""
    value, error = parse_json('{"a": 1, "b": 2, "a": 3}')
    assert error is None
    assert isinstance(value, JsonObject)
    assert value.duplicates == ["a"] and value["a"] == 3


def test_nan_rejected() -> None:
    """NaN is not JSON."""
    value, error = parse_json('{"a": NaN}')
    assert value is None and error is not None
