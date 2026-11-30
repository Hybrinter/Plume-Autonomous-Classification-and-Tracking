"""M3 review check 3: cold case of the named designs over the WHOLE beta grid.

Run from the study folder: uv run python research/scoping/m3_checks/cold_beta_scan.py

S7 ran the cold case only at beta -75 and at the steady worst beta (-60). S6 found the
cyclic worst lens at -45 or 0. This script solves C-COLD cyclic (instrument off, Jetson
10 W constant) for the six named designs, three corners, every beta of the grid, and
then the lens minimum against a constant Jetson power at each design's worst beta of the
COLD corner. Writes cold_beta_scan.csv next to this file.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tcs.studies import (  # noqa: E402
    BETA_GRID,
    c_cold_spec,
    cold_schedule,
    design_by_name,
    full_settings,
    solve_spec,
)
from tcs.types import CORNER_COLD, CORNER_HOT, CORNER_NOMINAL  # noqa: E402

NAMES = (
    "BASELINE",
    "BEST_COATINGS_ONLY",
    "BEST_STRAP_ASBUILT",
    "BEST_MIN_PLATE",
    "BEST_BALANCED",
    "BEST_HOT",
)
LENS = ("vis_lens_front", "vis_lens_barrel", "swir_lens")


def solve(name: str, corner, beta: float, jet_w: float) -> tuple[float, float, float, bool]:
    """Return (lens min, vis camera min, vis camera max, converged) of one cold run."""
    d = replace(design_by_name(name), cold_schedule=cold_schedule(jet_w))
    sol = solve_spec(c_cold_spec(d, corner, beta), True, full_settings())
    assert sol.summary is not None
    rows = {r.node: r for r in sol.summary.rows}
    lens = min(rows[n].min_c for n in LENS)
    return lens, rows["vis_camera"].min_c, rows["vis_camera"].max_c, sol.converged


def main() -> None:
    """Run the scan and write the table."""
    out = []
    for name in NAMES:
        for corner in (CORNER_COLD, CORNER_NOMINAL, CORNER_HOT):
            for beta in BETA_GRID:
                lens, cam_min, cam_max, ok = solve(name, corner, beta, 10.0)
                out.append((name, corner.name, beta, 10.0, lens, cam_min, cam_max, ok))
    worst = {}
    for name, corner, beta, _, lens, _, _, _ in out:
        if corner == "COLD" and (name not in worst or lens < worst[name][1]):
            worst[name] = (beta, lens)
    for name in NAMES:
        beta = worst[name][0]
        for jet in (7.5, 12.5, 15.0, 20.0, 25.0):
            lens, cam_min, cam_max, ok = solve(name, CORNER_COLD, beta, jet)
            out.append((name, "COLD", beta, jet, lens, cam_min, cam_max, ok))
    with (HERE / "cold_beta_scan.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["design", "corner", "beta_deg", "jetson_w", "lens_min_c", "vis_camera_min_c",
             "vis_camera_max_c", "converged"]
        )  # fmt: skip
        for r in out:
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.3f}", f"{r[5]:.3f}", f"{r[6]:.3f}", r[7]])
    print(f"wrote {len(out)} rows")


if __name__ == "__main__":
    main()
