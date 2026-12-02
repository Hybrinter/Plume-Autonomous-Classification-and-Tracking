"""The run folder of ``run``: its path, the temporary folder, the swap and the clean-up of
leftovers (spec 5.3, 6; speed-up spec 5).

Path: ``<out>/<graph name>/<cases name>/`` (``run_folder``), so two case files of one
graph do not replace each other. A run writes ``<target>.tmp-<pid>-<random>`` beside it
and swaps it in at the end, so a run that fails leaves the old folder untouched.

Names: ``temp_path`` and the moved-aside name ``<target>.old-<pid>-<random>`` carry the
process id and 8 random hex digits, so no two runs (two processes, or two threads of one
process) can have the same name. Each call gives a new name: a run makes its temporary
name once and carries it.

Swap (``swap_in``): one attempt is: if the target exists, rename it to a new
``<target>.old-<pid>-<random>``; then rename the new folder to the target. Another run
of the same graph and case file can move the target away, or put its own folder there,
between these steps; then the attempt fails and is made again (the target is examined
again on each attempt) every ``SWAP_PAUSE_S`` until ``SWAP_WAIT_S`` has passed. So of two
runs that swap together both end complete, and the one that swaps last is in the folder.
Every folder moved aside by the call is deleted when the swap succeeds (a delete that
fails is reported and left for the next run). If the swap still fails at the end of the
wait (a file is locked, as by a spreadsheet on Windows), the last folder moved aside is
put back when the target is empty, the new folder stays where it is and ``SwapError``
names the target and the cause. Only renames inside one folder are used, which works on
Windows and needs no symlink.

Leftovers (``clean_leftovers``): ``<name>.tmp-*`` and ``<name>.old-*`` beside the target
are removed only when the process that made them is not alive. The pid is read from the
name (``<pid>-<random>``). A leftover of a live process (another run that is writing,
or this process) is kept. A leftover whose owner cannot be tested (a name without a
pid in that form, access denied, any other error) is kept and reported. A pid that
the system has given to a new process makes a dead run's leftover look alive; it is
kept until a later run.

Liveness (``owner_state``): on POSIX ``os.kill(pid, 0)`` (``ProcessLookupError``: dead,
``PermissionError``: alive). On Windows ``os.kill`` would end the process and is never
called; ``OpenProcess`` with ``PROCESS_QUERY_LIMITED_INFORMATION`` and
``GetExitCodeProcess`` (``STILL_ACTIVE`` = 259: alive) are called through ``ctypes``.
``OpenProcess`` failing with ``ERROR_INVALID_PARAMETER`` means no such process (dead);
any other failure (access denied) means the owner cannot be tested.

Classes: SwapError, Owner. Functions: run_folder, temp_path, remove_path, leftover_pid,
owner_state, clean_leftovers, swap_in.

Satisfies: spec 5.3 (output folder), 6 (temporary folder swapped in); speed-up spec 5
items 1 to 3.
"""

import enum
import os
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

SWAP_WAIT_S: float = 3.0
SWAP_PAUSE_S: float = 0.02
RANDOM_BYTES = 4
_LEFTOVER_KINDS: tuple[str, ...] = ("tmp", "old")
_PID_PART = re.compile(r"([0-9]+)-[0-9a-f]+")
_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_INVALID_PARAMETER = 87


class SwapError(Exception):
    """The new results could not be swapped in; the new folder is where it was."""


class Owner(enum.Enum):
    """State of the process that made a leftover."""

    ALIVE = "ALIVE"
    DEAD = "DEAD"
    UNKNOWN = "UNKNOWN"


def run_folder(out_root: Path, graph: str, cases: str) -> Path:
    """``<out_root>/<graph>/<cases>``.

    Inputs: out_root (Path): ``runs/`` or ``--out``; graph (str): graph name; cases (str):
        case-file name. Outputs: Path.
    """
    return out_root / graph / cases


def _unique(target: Path, kind: str) -> Path:
    """``<target>.<kind>-<pid>-<random>``, a new name on each call.

    Inputs: target (Path); kind (str): ``tmp`` or ``old``. Outputs: Path.
    """
    return target.with_name(f"{target.name}.{kind}-{os.getpid()}-{secrets.token_hex(RANDOM_BYTES)}")


def temp_path(target: Path) -> Path:
    """``<target>.tmp-<pid>-<random>``: a new name on each call (make it once per run).

    Inputs: target (Path). Outputs: Path.
    """
    return _unique(target, "tmp")


def remove_path(path: Path) -> None:
    """Delete a file or a folder tree.

    Inputs: path (Path). Outputs: None. Notes: raises OSError on failure; a path that
        does not exist is no error.
    """
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def leftover_pid(target: Path, leftover: Path) -> int | None:
    """The pid in the name of a leftover of the target.

    Inputs: target (Path); leftover (Path): ``<target>.tmp-...`` or ``<target>.old-...``.
    Outputs: int | None: the pid (at least 1), or None when the name holds none.
    Notes: accepts ``<pid>-<random hex>`` only; any other name has no pid.
    """
    for kind in _LEFTOVER_KINDS:
        prefix = f"{target.name}.{kind}-"
        if leftover.name.startswith(prefix):
            match = _PID_PART.fullmatch(leftover.name[len(prefix) :])
            if match is None:
                return None
            pid = int(match.group(1))
            return pid if pid >= 1 else None
    return None


def _windows_state(pid: int) -> tuple[Owner, str]:
    """Liveness of a process on Windows, through ``ctypes`` (module notes).

    Inputs: pid (int). Outputs: (Owner, str): the state and, for UNKNOWN, why.
    Notes: never calls ``os.kill``, which ends the process on Windows. On other systems
        the body is skipped and UNKNOWN returned.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == _ERROR_INVALID_PARAMETER:
                return Owner.DEAD, ""
            return Owner.UNKNOWN, f"OpenProcess of process {pid} failed, error {error}"
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                error = ctypes.get_last_error()
                return Owner.UNKNOWN, f"GetExitCodeProcess of process {pid} failed, error {error}"
            return (Owner.ALIVE if code.value == _STILL_ACTIVE else Owner.DEAD), ""
        finally:
            kernel32.CloseHandle(handle)
    return Owner.UNKNOWN, "not Windows"


def _posix_state(pid: int) -> tuple[Owner, str]:
    """Liveness of a process on POSIX with ``os.kill(pid, 0)`` (no signal is sent).

    Inputs: pid (int): at least 1. Outputs: (Owner, str): the state and, for UNKNOWN, why.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return Owner.DEAD, ""
    except PermissionError:
        return Owner.ALIVE, ""
    except OSError as exc:
        return Owner.UNKNOWN, f"cannot test process {pid} ({exc})"
    return Owner.ALIVE, ""


def owner_state(pid: int) -> tuple[Owner, str]:
    """Whether the process ``pid`` is alive (module notes).

    Inputs: pid (int). Outputs: (Owner, str): the state and, for UNKNOWN, why.
    Notes: this process is ALIVE; a pid below 1 is UNKNOWN (``os.kill(0, 0)`` would test
        the process group).
    """
    if pid == os.getpid():
        return Owner.ALIVE, ""
    if pid < 1:
        return Owner.UNKNOWN, f"no process {pid}"
    if sys.platform == "win32":
        return _windows_state(pid)
    return _posix_state(pid)


def clean_leftovers(target: Path) -> list[str]:
    """Remove the temporary and old folders of earlier runs whose process has ended.

    Inputs: target (Path).
    Outputs: list[str]: one line per leftover removed, kept or not removable.
    Notes: see the module notes; a leftover of a live process is kept with a line too.
    """
    found: list[Path] = []
    parent = target.parent
    if parent.is_dir():
        for kind in _LEFTOVER_KINDS:
            found += sorted(parent.glob(f"{target.name}.{kind}-*"))
    lines: list[str] = []
    for path in found:
        pid = leftover_pid(target, path)
        if pid is None:
            lines.append(f"kept leftover {path} (no process id in its name)")
            continue
        state, why = owner_state(pid)
        if state is Owner.ALIVE:
            lines.append(f"kept leftover {path} (process {pid} is running)")
            continue
        if state is Owner.UNKNOWN:
            lines.append(f"kept leftover {path} ({why})")
            continue
        try:
            remove_path(path)
            lines.append(f"removed leftover {path}")
        except OSError as exc:
            lines.append(f"could not remove leftover {path} ({exc})")
    return lines


def _attempt(new: Path, target: Path, aside: list[Path]) -> OSError | None:
    """One attempt of the swap (module notes).

    Inputs: new (Path); target (Path); aside (list[Path]): the folders this swap moved
        aside, oldest first; a folder moved aside now is appended.
    Outputs: OSError | None: the cause of a failed attempt, None when the new folder is
        the target.
    """
    if target.exists():
        old = _unique(target, "old")
        try:
            target.rename(old)
        except OSError as exc:
            return exc
        aside.append(old)
    try:
        new.rename(target)
    except OSError as exc:
        return exc
    return None


def _delete(paths: list[Path]) -> list[str]:
    """Delete folders moved aside. Inputs: paths (list[Path]).

    Outputs: list[str]: a line per folder that could not be deleted.
    """
    lines: list[str] = []
    for path in paths:
        try:
            remove_path(path)
        except OSError as exc:
            lines.append(f"could not delete {path} ({exc}); the next run removes it")
    return lines


def _give_up(target: Path, aside: list[Path], cause: OSError) -> str:
    """Put the last folder moved aside back when the target is empty; the error text.

    Inputs: target (Path); aside (list[Path]): emptied; cause (OSError): last failure.
    Outputs: str: the message of the SwapError.
    Notes: the folders moved aside before the last one were replaced by later runs and
        are deleted; one that cannot be put back stays and is named in the message.
    """
    kept: Path | None = None
    if aside and not target.exists():
        last = aside.pop()
        try:
            last.rename(target)
        except OSError:
            kept = last
    _delete(aside)
    aside.clear()
    if kept is not None:
        return (
            f"cannot move the new results to '{target}' ({cause}); the old results are in '{kept}'."
        )
    return (
        f"cannot replace '{target}' ({cause}); close the file that is open there and run "
        "again. The old results are unchanged."
    )


def swap_in(new: Path, target: Path, wait_s: float = SWAP_WAIT_S) -> list[str]:
    """Replace the target folder by the new one, retrying for a short time (module notes).

    Inputs: new (Path): the complete temporary folder; target (Path); wait_s (float), s:
        how long failed attempts are made again; ``run`` relies on the default
        ``SWAP_WAIT_S``, the tests pass shorter times.
    Outputs: list[str]: lines about old folders that could not be deleted.
    Notes: raises SwapError when every attempt failed; then the new folder stays where
        it is and the target holds a complete run folder (the old one put back, or the
        one another run swapped in), unless the message names where the old one is.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_s
    aside: list[Path] = []
    while True:
        cause = _attempt(new, target, aside)
        if cause is None:
            return _delete(aside)
        if time.monotonic() >= deadline:
            raise SwapError(_give_up(target, aside, cause)) from cause
        time.sleep(SWAP_PAUSE_S)
