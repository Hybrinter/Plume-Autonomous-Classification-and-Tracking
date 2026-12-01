"""Run the ISS thermal extremes study.

    uv run python -m analysis.studies.iss_thermal_extremes

Contains:
  - main: run every case and print the written paths.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Run the study with the spec in assumptions.py.

    Args:
        argv: Unused; kept for a uniform study entry point.

    Returns:
        Process exit code (0 on success).
    """
    from analysis.studies.iss_thermal_extremes.report import write_all

    results, figures = write_all()
    print(results)
    for path in figures:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
