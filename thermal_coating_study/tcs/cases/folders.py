"""Output folders of ``run``: names, the temporary folder, safe replacement and the
clean-up of leftovers (spec 5.12 "Replaced safely"; notes R1, R2, R17, R26).

Names: ``runs/<graph>`` for a full run; ``__quick`` for ``--quick``, ``__steady`` for
``--steady`` and ``__partial`` for ``--only`` (``--only`` wins over ``--steady``, which
wins over ``--quick``). A run writes ``<target>.tmp-<pid>`` and swaps it in.

Swap (R17), for a list of (new, target) pairs: first every existing target is renamed to
``<target>.old-<pid>``; if one rename fails (a file is locked, as by a spreadsheet on
Windows) the renames already done are undone, nothing is deleted and ``SwapError`` names
the target and the cause. Then every new path is renamed to its target, and the old ones
are deleted (a delete that fails is reported and left for the next run). Only renames
inside one folder are used, which works on Windows and needs no symlink.

Leftovers (R26): ``<name>.tmp-*`` and ``<name>.old-*`` next to the target, and ``*.old-*``
and ``*.tmp-*`` up to two levels inside it (the swap of one environment or life), are
removed at the start of the next run.

Classes: SwapError. Functions: target_name, temp_path, remove_path, clean_leftovers,
swap_in.

Satisfies: spec 5.12, notes R1, R2, R17, R26.
"""

import os
import shutil
from collections.abc import Sequence
from pathlib import Path


class SwapError(Exception):
    """The new results could not be swapped in; the old run is intact."""


def target_name(graph: str, quick: bool, steady: bool, partial: bool) -> str:
    """Run folder name. Inputs: graph (str); quick, steady, partial (bool). Outputs: str."""
    if partial:
        return f"{graph}__partial"
    if steady:
        return f"{graph}__steady"
    if quick:
        return f"{graph}__quick"
    return graph


def temp_path(target: Path) -> Path:
    """``<target>.tmp-<pid>``. Inputs: target. Outputs: Path."""
    return target.with_name(f"{target.name}.tmp-{os.getpid()}")


def _old_path(target: Path) -> Path:
    """``<target>.old-<pid>``. Inputs: target. Outputs: Path."""
    return target.with_name(f"{target.name}.old-{os.getpid()}")


def remove_path(path: Path) -> None:
    """Delete a file or a folder tree. Inputs: path. Outputs: None (OSError on failure)."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def clean_leftovers(target: Path) -> list[str]:
    """Remove leftovers of a crashed run (see module notes).

    Inputs: target (Path). Outputs: list[str]: one line per path removed or kept.
    """
    found: list[Path] = []
    parent = target.parent
    if parent.is_dir():
        for pattern in (f"{target.name}.tmp-*", f"{target.name}.old-*"):
            found += sorted(parent.glob(pattern))
    if target.is_dir():
        for pattern in ("*.old-*", "*.tmp-*", "*/*.old-*", "*/*.tmp-*"):
            found += sorted(target.glob(pattern))
    lines: list[str] = []
    for path in found:
        try:
            remove_path(path)
            lines.append(f"removed leftover {path}")
        except OSError as exc:
            lines.append(f"could not remove leftover {path} ({exc})")
    return lines


def swap_in(pairs: Sequence[tuple[Path, Path]]) -> list[str]:
    """Replace every target by its new path (see module notes).

    Inputs: pairs (Sequence[(new, target)]). Outputs: list[str]: lines about old paths
    that could not be deleted. Raises SwapError when a target cannot be moved aside.
    """
    moved: list[tuple[Path, Path]] = []
    for _, target in pairs:
        if not target.exists():
            continue
        old = _old_path(target)
        try:
            target.rename(old)
        except OSError as exc:
            for back_target, back_old in reversed(moved):
                back_old.rename(back_target)
            raise SwapError(
                f"cannot replace '{target}' ({exc}); close the file that is open there and "
                "run again. The old results are unchanged."
            ) from exc
        moved.append((target, old))
    for new, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        new.rename(target)
    lines: list[str] = []
    for _, old in moved:
        try:
            remove_path(old)
        except OSError as exc:
            lines.append(f"could not delete {old} ({exc}); the next run removes it")
    return lines
