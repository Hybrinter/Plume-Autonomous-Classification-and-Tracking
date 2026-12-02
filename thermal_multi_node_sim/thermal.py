"""Entry script of the thermal tool: ``python thermal.py <command> ...`` (spec 5.13).

Sets ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` to ``"1"`` with
``os.environ.setdefault`` at import, before anything imports numpy: the tool runs its own
thread and process pools, and extra BLAS threads only add processor time. A value the
caller already set is kept. Spawned pool workers re-import this script as ``__mp_main__``,
so they get the same defaults. Then the script puts the tool folder on ``sys.path`` so
``tcs`` imports from any working directory and runs ``tcs.cli.main``. The ``__main__``
guard and the lazy import of ``tcs.cli`` keep the script safe for process pools that spawn
(Windows).

Satisfies: spec 5.13; speed-up spec 4.2 item 12.
"""

import os
import sys
from pathlib import Path

THREAD_VARIABLES: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def set_thread_defaults() -> None:
    """Set each BLAS/OpenMP thread variable to ``"1"`` unless it is already set.

    Inputs: none. Outputs: None.

    Notes: it must run before numpy is first imported; the BLAS library reads the
    variables only once, when it loads.
    """
    for name in THREAD_VARIABLES:
        os.environ.setdefault(name, "1")


set_thread_defaults()


def _run() -> int:
    """Run the command line. Outputs: int, exit code."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tcs.cli import main

    code: int = main()
    return code


if __name__ == "__main__":
    raise SystemExit(_run())
