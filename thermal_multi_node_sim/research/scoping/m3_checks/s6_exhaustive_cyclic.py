"""M3 review check 2: can the two-stage S6 selection miss a better design?

Run from the study folder:
    uv run python research/scoping/m3_checks/s6_exhaustive_cyclic.py

Cyclic B-HOT and C-COLD (nominal corner, reference schedules, same case builders as S6)
for EVERY design of the sub-factorial with the silver-Teflon Jetson face, black assembly
and no heat pipe (240 designs; the levers that every stage-2 winner shares), not only the
stage-1 candidates. Hot betas: the whole positive half of the grid plus -75 and -15. Cold
betas: -75 to +30. Writes s6_exhaustive_cyclic.csv next to this file. Nothing under
results/ is touched.
"""

import csv
import itertools
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tcs.design_search import (  # noqa: E402
    CAVITY_OPTIONS,
    COVER_OPTIONS,
    KICK_OPTIONS,
    PLATE_OPTIONS_M2,
    STRAP_OPTIONS_W_PER_K,
    SearchDesign,
)
from tcs.studies import (  # noqa: E402
    b_hot_spec,
    c_cold_spec,
    full_settings,
    prime_view_factors,
    solve_spec,
    view_factor_entry,
    view_factor_keys,
)
from tcs.types import CORNER_NOMINAL  # noqa: E402

HOT_BETAS = (-75.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
COLD_BETAS = (-75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0)
LENS = ("vis_lens_front", "vis_lens_barrel", "swir_lens")


@dataclass(slots=True, frozen=True)
class Out:
    """Result of one design: key, hot margin/node/beta, cold lens margin/beta, vis cam min."""

    key: str
    hot_margin: float
    hot_node: str
    hot_beta: float
    cold_lens_margin: float
    cold_beta: float
    vis_cam_min: float
    ok: bool


def evaluate(d: SearchDesign) -> Out:
    """Solve the cyclic hot and cold cases of one design."""
    s = full_settings()
    nd = d.named(d.key())
    best = (math.inf, "", math.nan)
    ok = True
    for b in HOT_BETAS:
        sol = solve_spec(b_hot_spec(nd, CORNER_NOMINAL, b), True, s)
        ok = ok and sol.converged
        if sol.summary is None:
            continue
        for r in sol.summary.rows:
            m = r.margin_hot_k
            if m is not None and m < best[0]:
                best = (m, r.node, b)
    cold = (math.inf, math.nan)
    cam = math.inf
    for b in COLD_BETAS:
        sol = solve_spec(c_cold_spec(nd, CORNER_NOMINAL, b), True, s)
        ok = ok and sol.converged
        if sol.summary is None:
            continue
        for r in sol.summary.rows:
            if r.node in LENS and r.min_c + 20.0 < cold[0]:
                cold = (r.min_c + 20.0, b)
            if r.node == "vis_camera":
                cam = min(cam, r.min_c)
    return Out(d.key(), best[0], best[1], best[2], cold[0], cold[1], cam, ok)


def main() -> None:
    """Run the sub-factorial and write the table."""
    designs = [
        SearchDesign(p, sb, "silver_teflon_10mil", cav, "black_anodize", cov, a, g, False)
        for p, sb, cav, cov, a, g in itertools.product(
            KICK_OPTIONS,
            KICK_OPTIONS,
            CAVITY_OPTIONS,
            COVER_OPTIONS,
            PLATE_OPTIONS_M2,
            STRAP_OPTIONS_W_PER_K,
        )
    ]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    entries = tuple(view_factor_entry(k) for k in view_factor_keys(full_settings()))
    prime_view_factors(entries)
    with ProcessPoolExecutor(
        max_workers=8, initializer=prime_view_factors, initargs=(entries,)
    ) as pool:
        outs = list(pool.map(evaluate, designs, chunksize=4))
    with (HERE / "s6_exhaustive_cyclic.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["design_key", "hot_margin_c", "hot_node", "hot_beta_deg", "cold_lens_margin_c",
             "cold_beta_deg", "vis_camera_min_c", "converged"]
        )  # fmt: skip
        for o in outs:
            w.writerow(
                [o.key, f"{o.hot_margin:.4f}", o.hot_node, o.hot_beta, f"{o.cold_lens_margin:.4f}",
                 o.cold_beta, f"{o.vis_cam_min:.4f}", o.ok]
            )  # fmt: skip
    print(f"wrote {len(outs)} designs")


if __name__ == "__main__":
    main()
