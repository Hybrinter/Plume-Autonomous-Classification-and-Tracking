"""M3 review check 5: cold case of the as-built-strap design that S6 stage 2 never solved.

Run from the study folder: uv run python research/scoping/m3_checks/missed_asbuilt_cold.py

C-COLD cyclic, instrument off, Jetson 10 W constant, every beta of the grid, three corners,
for the design P az93 / S silver Teflon / black cavity / 0.078 m^2 / strap as built (see
missed_asbuilt_design.py). Prints the coldest lens margin and the visible-camera minimum.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tcs.design_search import SearchDesign  # noqa: E402
from tcs.studies import (  # noqa: E402
    BETA_GRID,
    c_cold_spec,
    full_settings,
    prime_view_factors,
    solve_spec,
    view_factor_entry,
    view_factor_keys,
)
from tcs.types import CORNER_COLD, CORNER_HOT, CORNER_NOMINAL  # noqa: E402

CORNERS = {"COLD": CORNER_COLD, "NOMINAL": CORNER_NOMINAL, "HOT": CORNER_HOT}
LENS = ("vis_lens_front", "vis_lens_barrel", "swir_lens")
MISSED = SearchDesign(
    "az93", "silver_teflon_10mil", "silver_teflon_10mil", "black_anodize", "black_anodize",
    "az93", 0.078, None, False,
)  # fmt: skip


def one(arg: tuple[str, float]) -> tuple[str, float, float, float]:
    """Solve one cold run; return (corner, beta, lens margin, vis camera minimum)."""
    corner, beta = arg
    sol = solve_spec(c_cold_spec(MISSED.named("MISSED"), CORNERS[corner], beta), True, full_settings())
    assert sol.summary is not None and sol.converged
    rows = {r.node: r for r in sol.summary.rows}
    return corner, beta, min(rows[n].min_c for n in LENS) + 20.0, rows["vis_camera"].min_c


def main() -> None:
    """Print the worst cold lens margin per corner."""
    entries = tuple(view_factor_entry(k) for k in view_factor_keys(full_settings()))
    prime_view_factors(entries)
    args = [(c, b) for c in CORNERS for b in BETA_GRID]
    with ProcessPoolExecutor(8, initializer=prime_view_factors, initargs=(entries,)) as pool:
        out = list(pool.map(one, args))
    for c in CORNERS:
        sel = [o for o in out if o[0] == c]
        w = min(sel, key=lambda o: o[2])
        print(f"{c:8s} worst lens margin {w[2]:+.2f} K at beta {w[1]:+.0f}; "
              f"vis camera min {min(o[3] for o in sel):.1f} C")  # fmt: skip


if __name__ == "__main__":
    main()
