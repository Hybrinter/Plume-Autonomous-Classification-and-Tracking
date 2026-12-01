"""Entry script of the thermal tool: ``python thermal.py <command> ...`` (spec 5.13).

Puts the tool folder on ``sys.path`` so ``tcs`` imports from any working directory, then
runs ``tcs.cli.main``. The ``__main__`` guard keeps the script safe for process pools that
spawn (Windows).

Satisfies: spec 5.13.
"""

import sys
from pathlib import Path


def _run() -> int:
    """Run the command line. Outputs: int, exit code."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tcs.cli import main

    code: int = main()
    return code


if __name__ == "__main__":
    raise SystemExit(_run())
