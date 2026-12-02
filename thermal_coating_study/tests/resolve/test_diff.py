"""Tests of the shared parts of ``diff``: the 2 percent rule, number changes, the report."""

from tcs.resolve.diff import (
    NOT_LISTED,
    ChangeKind,
    FieldChange,
    Group,
    ItemChange,
    Section,
    Tolerance,
    moved,
    number_change,
    ordered_union,
    render_report,
    tolerance_lines,
)

TOL = Tolerance("area", "m2", 1e-6)


def test_moved_relative_and_floor() -> None:
    """A change must pass both 2 percent of a and the absolute floor."""
    assert moved(1.0, 1.021, 1e-6)
    assert not moved(1.0, 1.019, 1e-6)
    assert not moved(1e-7, 5e-7, 1e-6)
    assert moved(0.0, 2e-6, 1e-6)
    assert not moved(0.0, 0.5e-6, 1e-6)


def test_moved_percent_is_of_a() -> None:
    """The percentage is taken of the value of graph a."""
    assert moved(100.0, 97.9, 0.0)
    assert not moved(100.0, 98.1, 0.0)


def test_number_change_formats_units_and_percent() -> None:
    """A moved number carries both values with unit, the difference and the percent."""
    change = number_change("area_m2", 0.0015, 0.00135, TOL, False)
    assert change == FieldChange("area_m2", "0.0015 m2", "0.00135 m2", "-0.00015 m2, -10.0 %")
    assert number_change("area_m2", 0.0015, 0.00151, TOL, False) is None


def test_number_change_absent() -> None:
    """Absent values: reported always, or counted as 0 for sees and links."""
    plain = number_change("x", None, 1e-9, TOL, False)
    assert plain is not None and plain.a == "(absent)"
    assert number_change("x", None, 0.5e-6, TOL, True) is None
    listed = number_change("x", None, 0.01, TOL, True)
    assert listed is not None and listed.a == NOT_LISTED and listed.b == "0.01 m2"


def test_ordered_union_keeps_file_order() -> None:
    """Keys of a first, then the new keys of b."""
    assert ordered_union(["c", "a", "b"], ["a", "d", "c", "e"]) == ["c", "a", "b", "d", "e"]


def test_render_report_layout() -> None:
    """The report is ASCII, ends with one newline and names empty groups."""
    item = ItemChange(ChangeKind.CHANGED, "n1", (FieldChange("mass_kg", "1", "2", "+1"),), "")
    added = ItemChange(ChangeKind.ADDED, "n2", (), '{"kind": "diffusion"}')
    sections = [
        Section("Records", ("note",), (Group("nodes", (item, added)), Group("limits", ()))),
        Section("Other", (), ()),
    ]
    text = render_report("diff a -> b", ["a: x"], sections)
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert text.isascii()
    assert "### nodes (1 changed, 1 added, 0 removed)" in text
    assert "  - `mass_kg`: 1 -> 2  (+1)" in text
    assert '- ADDED `n2`: {"kind": "diffusion"}' in text
    assert "limits: no change" in text
    assert "## 2. Other" in text
    assert render_report("diff a -> b", ["a: x"], sections) == text


def test_tolerance_lines_list_floors() -> None:
    """The header states the rule and every floor."""
    text = "\n".join(tolerance_lines([TOL, Tolerance("share", "", 0.002)]))
    assert "2 % of |a|" in text and "area 1e-06 m2" in text and "share 0.002" in text


def test_absolute_tolerance_has_no_percent() -> None:
    """A tolerance without the relative rule compares on the floor and writes no percent."""
    temp = Tolerance("temperature", "C", 0.01, relative=False)
    assert number_change("temp_c.high", 0.0, 0.005, temp, False) is None
    change = number_change("temp_c.high", 60.0, 60.5, temp, False)
    assert change == FieldChange("temp_c.high", "60 C", "60.5 C", "+0.5 C")
    assert number_change("temp_c.high", 100.0, 101.0, temp, False) is not None
    text = "\n".join(tolerance_lines([TOL, temp]))
    assert "Compared on the absolute floor only: temperature." in text
