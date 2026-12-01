"""Tests of tcs.cases.folders: names, swap, roll-back and leftovers."""

import os
from pathlib import Path

import pytest
from tcs.cases.folders import SwapError, clean_leftovers, swap_in, target_name, temp_path


def test_names() -> None:
    """Suffixes for quick, steady and partial runs."""
    assert target_name("g", False, False, False) == "g"
    assert target_name("g", True, False, False) == "g__quick"
    assert target_name("g", True, True, False) == "g__steady"
    assert target_name("g", False, True, True) == "g__partial"
    assert temp_path(Path("r/g")) == Path(f"r/g.tmp-{os.getpid()}")


def test_swap_replaces_and_cleans(tmp_path: Path) -> None:
    """New content replaces the old; nothing old is left."""
    target = tmp_path / "g"
    (target / "x").mkdir(parents=True)
    (target / "x" / "f.csv").write_text("old")
    new = temp_path(target)
    (new / "x").mkdir(parents=True)
    (new / "x" / "f.csv").write_text("new")
    assert swap_in([(new, target)]) == []
    assert (target / "x" / "f.csv").read_text() == "new" and not new.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["g"]


def test_locked_target_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed move aside restores every target and deletes nothing."""
    a, b = tmp_path / "a", tmp_path / "b"
    for p in (a, b):
        p.mkdir()
        (p / "f").write_text("old")
    na, nb = tmp_path / "na", tmp_path / "nb"
    for p in (na, nb):
        p.mkdir()
    real = Path.rename

    def fake(self: Path, target: Path) -> Path:
        """Fail for b like a locked file on Windows."""
        if self == b:
            raise PermissionError("locked")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", fake)
    with pytest.raises(SwapError, match="b"):
        swap_in([(na, a), (nb, b)])
    assert (a / "f").read_text() == "old" and (b / "f").read_text() == "old"
    assert na.exists() and nb.exists()


def test_leftovers_are_removed(tmp_path: Path) -> None:
    """tmp and old folders next to and inside the target go, one line each."""
    target = tmp_path / "g"
    (target / "env" / "bol.old-99").mkdir(parents=True)
    (tmp_path / "g.tmp-12").mkdir()
    (tmp_path / "g.old-13").mkdir()
    lines = clean_leftovers(target)
    assert len(lines) == 3 and all(line.startswith("removed") for line in lines)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["g"]
