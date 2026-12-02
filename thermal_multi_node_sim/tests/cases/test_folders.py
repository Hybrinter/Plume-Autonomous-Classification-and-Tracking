"""Tests of tcs.cases.folders: the run folder path, the unique names, the swap (also when
another run moves or fills the target between its steps) and the leftovers of dead,
live and unknown processes."""

import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import tcs.cases.folders as folders
from tcs.cases.folders import (
    Owner,
    SwapError,
    clean_leftovers,
    leftover_pid,
    owner_state,
    remove_path,
    run_folder,
    swap_in,
    temp_path,
)


def _dead_pid() -> int:
    """The pid of a child process that has ended and been reaped."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


@pytest.fixture
def sleeper() -> Iterator[int]:
    """The pid of a child process that sleeps while the test runs."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield child.pid
    child.kill()
    child.wait()


def test_paths(tmp_path: Path) -> None:
    """runs/<graph>/<cases> and the temporary name beside it: pid and a random part, new on
    each call."""
    target = run_folder(tmp_path, "baseline", "hot_cases")
    assert target == tmp_path / "baseline" / "hot_cases"
    names = {temp_path(target) for _ in range(50)}
    assert len(names) == 50
    for name in names:
        assert name.parent == target.parent
        assert re.fullmatch(rf"hot_cases\.tmp-{os.getpid()}-[0-9a-f]{{8}}", name.name)
        assert leftover_pid(target, name) == os.getpid()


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
    """Temporary and old folders of dead processes beside the target are removed; others
    stay."""
    target = tmp_path / "c"
    target.mkdir()
    dead = _dead_pid()
    (tmp_path / f"c.tmp-{dead}-89abcdef").mkdir()
    (tmp_path / f"c.old-{dead}-0a1b2c3d").write_text("x", encoding="utf-8")
    (tmp_path / "other.tmp-3").mkdir()
    lines = clean_leftovers(target)
    assert len(lines) == 2 and all(line.startswith("removed leftover") for line in lines)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c", "other.tmp-3"]
    remove_path(tmp_path / "other.tmp-3")
    remove_path(tmp_path / "none")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["c"]


def test_owner_state(sleeper: int) -> None:
    """This process and a sleeping child are alive; a reaped child is dead; pid 0 is unknown."""
    assert owner_state(os.getpid())[0] is Owner.ALIVE
    assert owner_state(sleeper)[0] is Owner.ALIVE
    assert owner_state(_dead_pid())[0] is Owner.DEAD
    assert owner_state(0)[0] is Owner.UNKNOWN


def test_leftovers_of_live_and_unknown_owners_are_kept(tmp_path: Path, sleeper: int) -> None:
    """Leftovers of a live child, of this process and without a pid are kept and reported;
    the one of a dead process is removed."""
    target = tmp_path / "c"
    live = tmp_path / f"c.tmp-{sleeper}-00ff00ff"
    own = temp_path(target)
    odd = tmp_path / "c.old-x1"
    dead = tmp_path / f"c.tmp-{_dead_pid()}-12345678"
    for path in (live, own, odd, dead):
        path.mkdir()
    lines = clean_leftovers(target)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([live.name, own.name, odd.name])
    assert f"kept leftover {live} (process {sleeper} is running)" in lines
    assert f"kept leftover {own} (process {os.getpid()} is running)" in lines
    assert f"kept leftover {odd} (no process id in its name)" in lines
    assert f"removed leftover {dead}" in lines and len(lines) == 4


def test_leftover_pid_forms(tmp_path: Path) -> None:
    """``<pid>-<random>`` of both kinds gives the pid; other names, a bare ``<pid>``
    among them, give none."""
    target = tmp_path / "c"
    assert leftover_pid(target, tmp_path / "c.tmp-123-abcdef01") == 123
    assert leftover_pid(target, tmp_path / "c.old-45-0a") == 45
    bad = ("c.tmp-", "c.tmp-0", "c.tmp-x", "c.old-12-XYZ", "c.tmp-1-2-3", "d.tmp-5", "c.old-45")
    for name in bad:
        assert leftover_pid(target, tmp_path / name) is None


def _two_folders(tmp_path: Path) -> tuple[Path, Path]:
    """An old target with old.txt and a new folder with new.txt."""
    target = tmp_path / "g" / "c"
    target.mkdir(parents=True)
    (target / "old.txt").write_text("old", encoding="utf-8")
    new = tmp_path / "g" / "c.tmp-new"
    new.mkdir()
    (new / "new.txt").write_text("new", encoding="utf-8")
    return target, new


def test_swap_when_another_run_moves_the_target_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The target disappears just before it is moved aside: the swap tries again and ends
    with the new folder in place and nothing left beside it."""
    target, new = _two_folders(tmp_path)
    real = Path.rename
    calls: list[Path] = []

    def other_run_first(self: Path, other: Path) -> Path:
        """On the first move of the target, another run has just moved it away."""
        if self == target and not calls:
            calls.append(self)
            real(target, tmp_path / "elsewhere")
            raise FileNotFoundError(2, "No such file or directory", str(target))
        return real(self, other)

    monkeypatch.setattr(Path, "rename", other_run_first)
    assert swap_in(new, target) == []
    assert calls == [target]
    assert sorted(p.name for p in target.iterdir()) == ["new.txt"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["c"]


def test_swap_when_another_run_fills_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another run puts its folder at the target between the two renames: the swap tries
    again, moves that folder aside and ends with the new folder in place; both folders
    moved aside are deleted."""
    target, new = _two_folders(tmp_path)
    real = Path.rename
    calls: list[Path] = []

    def other_run_between(self: Path, other: Path) -> Path:
        """On the first move of the new folder, another run has just swapped in."""
        if self == new and not calls:
            calls.append(self)
            target.mkdir()
            (target / "other.txt").write_text("other", encoding="utf-8")
        return real(self, other)

    monkeypatch.setattr(Path, "rename", other_run_between)
    assert swap_in(new, target) == []
    assert calls == [new]
    assert sorted(p.name for p in target.iterdir()) == ["new.txt"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["c"]


def test_swap_that_keeps_failing_puts_the_old_folder_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new folder can never be moved: after the wait SwapError is raised, the old folder
    is back at the target and the new one where it was."""
    target, new = _two_folders(tmp_path)
    real = Path.rename

    def new_locked(self: Path, other: Path) -> Path:
        """Refuse to move the new folder."""
        if self == new:
            raise PermissionError("locked")
        return real(self, other)

    monkeypatch.setattr(Path, "rename", new_locked)
    with pytest.raises(SwapError, match="unchanged"):
        swap_in(new, target, wait_s=0.1)
    assert sorted(p.name for p in target.iterdir()) == ["old.txt"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["c", new.name]


def test_swap_wait_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A swap that cannot succeed stops after about its wait."""
    target, new = _two_folders(tmp_path)
    monkeypatch.setattr(folders, "SWAP_PAUSE_S", 0.01)
    real = Path.rename

    def never(self: Path, other: Path) -> Path:
        """Refuse every move of the target."""
        if self == target:
            raise PermissionError("locked")
        return real(self, other)

    monkeypatch.setattr(Path, "rename", never)
    start = time.monotonic()
    with pytest.raises(SwapError):
        swap_in(new, target, wait_s=0.2)
    assert 0.2 <= time.monotonic() - start < 2.0
    assert (target / "old.txt").is_file() and new.is_dir()
