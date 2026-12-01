"""M3 review check 4: duty cycle of the as-built-strap design that S6 stage 2 never solved.

Run from the study folder: uv run python research/scoping/m3_checks/missed_asbuilt_design.py

s6_exhaustive_cyclic.py found a cold-ok design with the strap as built that beats the named
BEST_STRAP_ASBUILT in both margins (black cavity, 0.078 m^2 plate). This script computes
its largest sustainable duty cycle (one window per orbit, same method as S7: worst raw hot
margin over every limited node, linear interpolation between solved duties, minimum over
betas) at the three corners, and the same for BEST_STRAP_ASBUILT as a control against
s7_sustainable.csv. Nothing under results/ is touched.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tcs.design_search import SearchDesign  # noqa: E402
from tcs.duty_cycle import DutySpec, Pattern, max_fitting_duty, run_duty  # noqa: E402
from tcs.studies import (  # noqa: E402
    CASE_B_HOT,
    design_by_name,
    full_settings,
    prime_view_factors,
    view_factor_entry,
    view_factor_keys,
)
from tcs.types import CORNER_COLD, CORNER_HOT, CORNER_NOMINAL  # noqa: E402

BETAS = (-75.0, -60.0, -30.0, 0.0, 15.0, 30.0, 60.0, 75.0)
DUTIES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
CORNERS = {"COLD": CORNER_COLD, "NOMINAL": CORNER_NOMINAL, "HOT": CORNER_HOT}
MISSED = SearchDesign(
    "az93", "silver_teflon_10mil", "silver_teflon_10mil", "black_anodize", "black_anodize",
    "az93", 0.078, None, False,
)  # fmt: skip


def design(tag: str):
    """Return the NamedDesign of a tag."""
    if tag == "MISSED_ASBUILT_0078_BLACK":
        return MISSED.named(tag)
    return design_by_name(tag)


def one(arg: tuple[str, str, float, float]) -> tuple[str, str, float, float, float, str, float]:
    """Solve one duty run; return (tag, corner, beta, duty, worst hot margin, node, actual)."""
    tag, corner, beta, duty = arg
    item = DutySpec(
        design(tag), CASE_B_HOT, CORNERS[corner], beta, Pattern.ONE, duty, 10.0, 10.0, "chk", False
    )
    rows = [r for r in run_duty(item, full_settings()).rows if r.limit_kind == "hot_operating"]
    worst = min(rows, key=lambda r: r.margin_c)
    return tag, corner, beta, duty, worst.margin_c, worst.node, worst.duty_actual


def sustainable(pts: list[tuple[float, float]], cap: float) -> float:
    """Return the duty where the margin crosses zero (linear), capped at the sunlit arc."""
    pts = sorted(pts)
    d = np.array([p[0] for p in pts])
    m = np.array([p[1] for p in pts])
    if m[0] < 0.0:
        return 0.0
    if np.all(m >= 0.0):
        return cap
    i = int(np.argmax(m < 0.0))
    return float(d[i - 1] + (d[i] - d[i - 1]) * m[i - 1] / (m[i - 1] - m[i]))


def main() -> None:
    """Run both designs and print the sustainable duty per corner."""
    print("MISSED key:", MISSED.key())
    entries = tuple(view_factor_entry(k) for k in view_factor_keys(full_settings()))
    prime_view_factors(entries)
    args = [
        (t, c, b, d)
        for t in ("MISSED_ASBUILT_0078_BLACK", "BEST_STRAP_ASBUILT")
        for c in CORNERS
        for b in BETAS
        for d in DUTIES
    ]
    with ProcessPoolExecutor(8, initializer=prime_view_factors, initargs=(entries,)) as pool:
        out = list(pool.map(one, args, chunksize=6))
    for tag in ("MISSED_ASBUILT_0078_BLACK", "BEST_STRAP_ASBUILT"):
        for c in CORNERS:
            best = (9.0, 0.0, "")
            for b in BETAS:
                sel = [o for o in out if o[0] == tag and o[1] == c and o[2] == b]
                pts = [(o[6], o[4]) for o in sel]
                sd = sustainable(pts, max_fitting_duty(Pattern.ONE, b))
                node = min(sel, key=lambda o: o[4])[5]
                if sd < best[0]:
                    best = (sd, b, node)
            m50 = min(o[4] for o in out if o[0] == tag and o[1] == c and o[3] == 0.5)
            print(f"{tag:28s} {c:8s} sustainable {best[0]:.3f} at beta {best[1]:+.0f} "
                  f"({best[2]}); worst margin at duty 0.5: {m50:+.2f} K")  # fmt: skip


if __name__ == "__main__":
    main()
