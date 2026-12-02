"""Optional Numba acceleration: the single place of the tool that knows about Numba.

Public names: ``numba_available``, ``kernel_name``, ``fallback_reason``, ``warn_fallback``,
``jit`` and the test hook ``set_disabled``. Every other module asks this one whether the
compiled kernels can run, and decorates its kernels with ``jit``.

Non-obvious behaviour:
- Lazy and once. ``import tcs.accel`` does not import Numba. The first call of
  ``numba_available`` (directly, or through ``kernel_name``, ``fallback_reason``,
  ``warn_fallback`` or ``jit``) tries ``import numba`` once and remembers the result for
  the life of the process. A lock makes the attempt happen once also when two threads ask
  at the same time.
- Opt-out. With the environment variable ``TCS_NO_NUMBA`` equal to ``"1"`` the import is
  not tried and the numpy kernels run.
- Cache folder. Before the import, ``NUMBA_CACHE_DIR`` is set with ``setdefault`` to
  ``.cache/numba`` of the tool folder (the parent of ``tcs/``). Numba reads the variable
  when it is imported, so a value set later has no effect; a value the caller set first is
  kept.
- Error model. ``jit`` compiles with ``error_model="numpy"``: a float division by zero
  gives inf or nan as in numpy. Numba's default model raises ``ZeroDivisionError``.
- No ``parallel=True`` and no ``fastmath``: the threads come from the tool's own pool, and
  the floating-point operations keep the order of the source.
- ``jit`` depends only on the real import result, never on the test hook: it compiles
  whenever Numba imported, also while ``set_disabled(True)`` is in force, so a kernel
  module first imported inside a numpy-kernel test is still compiled for later tests.
  ``TCS_NO_NUMBA=1`` or a failed import makes it return the function unchanged. Code that
  must honour the test hook chooses its kernel with ``kernel_name()`` at call time.
- ``warn_fallback`` writes to stderr, never stdout, and only once per process. Nothing in
  this module calls it; the command layer calls it from the main process.

Satisfies: speed-up spec 4.2 items 9, 13; 4.3 item 1.
"""

import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, cast

NO_NUMBA_VARIABLE: str = "TCS_NO_NUMBA"
"""Environment variable that, set to ``"1"``, turns the compiled kernels off."""

NUMBA_CACHE_DIR: Path = Path(__file__).resolve().parent.parent / ".cache" / "numba"
"""Default folder of the compiled-kernel cache: ``.cache/numba`` of the tool folder."""

KERNEL_COMPILED: str = "compiled"
KERNEL_NUMPY: str = "numpy"


@dataclass(slots=True)
class _AccelState:
    """Process-wide memory of the Numba import and of the warning.

    Fields:
        checked (bool): the import was tried (or skipped through ``TCS_NO_NUMBA``).
        numba (ModuleType | None): the imported module, None when not available.
        reason (str | None): why Numba is not available, None when it is.
        disabled (bool): the test hook forces the fallback.
        warned (bool): ``warn_fallback`` has written its line in this process.
    Notes: the defaults are the state before the first call; the module state
        ``_STATE`` is built with them.
    """

    checked: bool = False
    numba: ModuleType | None = None
    reason: str | None = None
    disabled: bool = False
    warned: bool = False


_STATE = _AccelState()
_LOCK = threading.Lock()


def _check_once() -> None:
    """Try ``import numba`` the first time it is called and store the result in ``_STATE``.

    Inputs: none. Outputs: None.

    Notes: sets ``NUMBA_CACHE_DIR`` with ``setdefault`` before the import. Any exception of
    the import (not only ``ImportError``: a broken llvmlite can raise ``OSError``) counts
    as "not available", with the exception type and text as the reason.
    """
    with _LOCK:
        if _STATE.checked:
            return
        _STATE.checked = True
        if os.environ.get(NO_NUMBA_VARIABLE) == "1":
            _STATE.reason = f"{NO_NUMBA_VARIABLE} is set"
            return
        os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE_DIR))
        try:
            import numba
        except Exception as exc:  # any failure means the numpy fallback
            _STATE.reason = f"import numba failed: {type(exc).__name__}: {exc}"
            return
        _STATE.numba = numba


def numba_available() -> bool:
    """Tell whether the compiled kernels can run in this process.

    Inputs: none. Outputs: bool, True when Numba was imported and the test hook is off.

    Notes: the first call tries the import (see the module notes); later calls only read
    the stored result. While ``set_disabled(True)`` is in force it returns False without
    trying the import.
    """
    if _STATE.disabled:
        return False
    _check_once()
    return _STATE.numba is not None


def kernel_name() -> str:
    """Name of the kernel set that runs, for ``run.json``.

    Inputs: none. Outputs: str, ``"compiled"`` when Numba is available, else ``"numpy"``.
    """
    return KERNEL_COMPILED if numba_available() else KERNEL_NUMPY


def fallback_reason() -> str | None:
    """Short cause of the numpy fallback.

    Inputs: none. Outputs: str | None, None when Numba is available; else
    ``"disabled"`` (test hook), ``"TCS_NO_NUMBA is set"``, or the import error text.
    """
    if _STATE.disabled:
        return "disabled"
    if numba_available():
        return None
    return _STATE.reason


def warn_fallback() -> None:
    """Write one line to stderr the first time it is called when Numba is not available.

    Inputs: none. Outputs: None.

    Notes: the line names the cause and the cost. It goes to stderr so that the first line
    of stdout of a command stays its own output. Later calls in the same process write
    nothing; ``set_disabled`` resets this.
    """
    if numba_available() or _STATE.warned:
        return
    _STATE.warned = True
    print(
        f"thermal: Numba is not available ({fallback_reason()}); the numpy kernels run "
        "instead: a new geometry takes minutes, not seconds.",
        file=sys.stderr,
    )


def jit[F: Callable[..., Any]](fn: F) -> F:
    """Compile ``fn`` with Numba when it is available, else return it unchanged.

    Inputs: fn (F), a function written in the Numba-compatible subset of Python and numpy.
    Outputs: F, the compiled dispatcher (typed as ``fn``) or ``fn`` itself.

    Notes: options are ``cache=True, nogil=True, error_model="numpy"``; never
    ``parallel=True``, never ``fastmath``. Compilation happens on the first call, not
    here. It ignores ``set_disabled``: it compiles whenever the import succeeded, so a
    function decorated while the test hook is on is still a compiled dispatcher. With
    ``TCS_NO_NUMBA=1`` or a failed import it returns ``fn`` unchanged.
    """
    _check_once()
    if _STATE.numba is None:
        return fn
    decorate = _STATE.numba.njit(cache=True, nogil=True, error_model="numpy")
    return cast(F, decorate(fn))


def set_disabled(flag: bool) -> None:
    """Force the numpy fallback in this process, or end the forcing. For tests only.

    Inputs: flag (bool), True to make ``numba_available`` report False with the reason
    ``"disabled"``; False to restore the real result of the import.
    Outputs: None.

    Notes: meant for tests and for comparing the compiled and the numpy kernels in one
    process without ``TCS_NO_NUMBA``. Each call resets the "warned once" state of
    ``warn_fallback``. It does not affect ``jit``: functions decorated while it is set
    are still compiled; only ``numba_available``, ``kernel_name``, ``fallback_reason`` and
    ``warn_fallback`` see it.
    """
    _STATE.disabled = flag
    _STATE.warned = False
