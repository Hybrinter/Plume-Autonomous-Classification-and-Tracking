"""The run folder of ``run``: its path, the temporary folder, the swap and the clean-up of
leftovers (spec 5.3, 6).

Path: ``<out>/<graph name>/<cases name>/`` (``run_folder``), so two case files of one
graph do not replace each other. A run writes ``<target>.tmp-<pid>`` beside it and swaps
it in at the end, so a run that fails leaves the old folder untouched.

Swap: if the target exists it is renamed to ``<target>.old-<pid>``; if that rename fails
(a file is locked, as by a spreadsheet on Windows) nothing is changed and ``SwapError``
names the target and the cause. Then the new folder is renamed to the target and the old
one deleted (a delete that fails is reported and left for the next run). Only renames
inside one folder are used, which works on Windows and needs no symlink.

Leftovers: ``<name>.tmp-*`` and ``<name>.old-*`` beside the target are removed at the
start of the next run.

Classes: SwapError. Functions: run_folder, temp_path, remove_path, clean_leftovers,
swap_in.

Satisfies: spec 5.3 (output folder), 6 (temporary folder swapped in).
"""

import os
import shutil
from pathlib import Path


class SwapError(Exception):
    """The new results could not be swapped in; the old run folder is intact."""


def run_folder(out_root: Path, graph: str, cases: str) -> Path:
    """``<out_root>/<graph>/<cases>``.

    Inputs: out_root (Path): ``runs/`` or ``--out``; graph (str): graph name; cases (str):
        case-file name. Outputs: Path.
    """
    return out_root / graph / cases


def temp_path(target: Path) -> Path:
    """``<target>.tmp-<pid>``. Inputs: target (Path). Outputs: Path."""
    return target.with_name(f"{target.name}.tmp-{os.getpid()}")


def _old_path(target: Path) -> Path:
    """``<target>.old-<pid>``. Inputs: target (Path). Outputs: Path."""
    return target.with_name(f"{target.name}.old-{os.getpid()}")


def remove_path(path: Path) -> None:
    """Delete a file or a folder tree.

    Inputs: path (Path). Outputs: None. Notes: raises OSError on failure; a path that
        does not exist is no error.
    """
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def clean_leftovers(target: Path) -> list[str]:
    """Remove the temporary and old folders of an earlier run that crashed.

    Inputs: target (Path). Outputs: list[str]: one line per path removed or kept.
    """
    found: list[Path] = []
    parent = target.parent
    if parent.is_dir():
        for pattern in (f"{target.name}.tmp-*", f"{target.name}.old-*"):
            found += sorted(parent.glob(pattern))
    lines: list[str] = []
    for path in found:
        try:
            remove_path(path)
            lines.append(f"removed leftover {path}")
        except OSError as exc:
            lines.append(f"could not remove leftover {path} ({exc})")
    return lines


def swap_in(new: Path, target: Path) -> list[str]:
    """Replace the target folder by the new one (see module notes).

    Inputs: new (Path): the complete temporary folder; target (Path).
    Outputs: list[str]: lines about an old folder that could not be deleted.
    Notes: raises SwapError when the target cannot be moved aside; then the target is
        unchanged and the new folder stays where it is.
    """
    old = _old_path(target)
    moved = False
    if target.exists():
        try:
            target.rename(old)
        except OSError as exc:
            raise SwapError(
                f"cannot replace '{target}' ({exc}); close the file that is open there and "
                "run again. The old results are unchanged."
            ) from exc
        moved = True
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        new.rename(target)
    except OSError as exc:
        if moved:
            old.rename(target)
        raise SwapError(f"cannot move the new results to '{target}' ({exc}).") from exc
    if not moved:
        return []
    try:
        remove_path(old)
    except OSError as exc:
        return [f"could not delete {old} ({exc}); the next run removes it"]
    return []
