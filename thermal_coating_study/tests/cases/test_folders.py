"""Tests of tcs.cases.folders: the run folder path, the swap and the leftovers."""

import os
from pathlib import Path

import pytest
from tcs.cases.folders import (
    SwapError,
    clean_leftovers,
    remove_path,
    run_folder,
    swap_in,
    temp_path,
)


def test_paths(tmp_path: Path) -> None:
    """runs/<graph>/<cases> and the temporary name beside it."""
    target = run_folder(tmp_path, "baseline", "hot_cases")
    assert target == tmp_path / "baseline" / "hot_cases"
    assert temp_path(target) == target.parent / f"hot_cases.tmp-{os.getpid()}"


def test_swap_into_a_new_and_an_old_target(tmp_path: Path) -> None:
    """The new folder becomes the target; an old target is replaced whole."""
    target = tmp_path / "g" / "c"
    new = tmp_path / "new"
    new.mkdir()
    (new / "a.txt").write_text("1", encoding="utf-8")
    assert swap_in(new, target) == []
    assert (target / "a.txt").read_text("utf-8") == "1" and not new.exists()
    newer = tmp_path / "newer"
    newer.mkdir()
    (newer / "b.txt").write_text("2", encoding="utf-8")
    assert swap_in(newer, target) == []
    assert sorted(p.name for p in target.iterdir()) == ["b.txt"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["c"]


def test_swap_failure_keeps_the_old_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A target that cannot be moved aside raises SwapError and stays as it was."""
    target = tmp_path / "c"
    target.mkdir()
    (target / "old.txt").write_text("old", encoding="utf-8")
    new = tmp_path / "new"
    new.mkdir()
    real = Path.rename

    def locked(self: Path, other: Path) -> Path:
        """Refuse to move the target."""
        if self == target:
            raise PermissionError("locked")
        return real(self, other)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(SwapError, match="unchanged"):
        swap_in(new, target)
    assert (target / "old.txt").read_text("utf-8") == "old" and new.is_dir()


def test_leftovers_are_removed(tmp_path: Path) -> None:
    """Temporary and old folders beside the target are removed; others stay."""
    target = tmp_path / "c"
    target.mkdir()
    (tmp_path / "c.tmp-1").mkdir()
    (tmp_path / "c.old-2").write_text("x", encoding="utf-8")
    (tmp_path / "other.tmp-3").mkdir()
    lines = clean_leftovers(target)
    assert len(lines) == 2 and all(line.startswith("removed leftover") for line in lines)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c", "other.tmp-3"]
    remove_path(tmp_path / "other.tmp-3")
    remove_path(tmp_path / "none")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c"]
