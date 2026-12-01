"""M3 review check 1: independent duty-cycle spot check, energy balance, time-step test.

Run from the study folder: uv run python research/scoping/m3_checks/duty_spot_check.py

BEST_BALANCED, B-HOT, nominal corner, beta 15 deg, one window per orbit.
- Path A: tcs.duty_cycle.duty_case (the S7 schedule builder).
- Path B: tcs.studies.build_spec with OperatingSchedule(imaging_min_per_orbit), the S2
  schedule builder (tcs.boundaries), a separate code path for the same physical schedule.
- Energy balance over the converged cycle (tcs.boundaries.energy_check) and a hand check
  of the mean internal power against duty * P_imaging + (1 - duty) * P_idle.
- Time step halved (30 s to 15 s) and tolerance tightened.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tcs.boundaries import energy_check  # noqa: E402
from tcs.duty_cycle import Pattern, duty_case, eclipse_half_s, imaging_windows  # noqa: E402
from tcs.network import steady_loads  # noqa: E402
from tcs.solve import solve_cyclic  # noqa: E402
from tcs.studies import (  # noqa: E402
    PERIOD_S,
    b_hot_spec,
    build_spec,
    design_by_name,
    full_settings,
    hot_schedule,
)
from tcs.types import CORNER_NOMINAL  # noqa: E402

S = full_settings()
DESIGN = design_by_name("BEST_BALANCED")
BETA = 15.0
NODES = ("vis_camera", "swir_camera", "motor_stator", "jetson", "vis_lens_barrel")


def peak(res, name: str) -> float:
    """Return the cycle maximum of one node in deg C."""
    return float(np.max(res.temps_k[:, res.node_names.index(name)])) - 273.15


def run_a(duty: float, dt: float, tol: float):
    """Solve path A (duty_case) and return (case, result, windows)."""
    spec = b_hot_spec(DESIGN, CORNER_NOMINAL, BETA)
    case, w = duty_case(spec, DESIGN.hot_schedule, Pattern.ONE, duty, S.n_steps)
    res = solve_cyclic(case.network, case.schedule, dt, tol, S.max_orbits)
    return case, res, w


def run_b(duty: float, dt: float, tol: float):
    """Solve path B (boundaries schedule with imaging minutes) and return (case, result)."""
    d = replace(DESIGN, hot_schedule=hot_schedule(duty * PERIOD_S / 60.0))
    spec = b_hot_spec(d, CORNER_NOMINAL, BETA)
    case = build_spec(spec, S.n_steps)
    res = solve_cyclic(case.network, case.schedule, dt, tol, S.max_orbits)
    return case, res


def main() -> None:
    """Print the spot-check table."""
    print(f"period {PERIOD_S:.1f} s, eclipse half {eclipse_half_s(BETA):.1f} s")
    rows = []
    for duty in (0.55, 0.569, 0.575, 0.60):
        case, res, w = run_a(duty, S.dt_s, S.tol_k)
        st, ln = w.windows[0]
        ctr = ((st + 0.5 * ln + 0.5 * PERIOD_S) % PERIOD_S) - 0.5 * PERIOD_S
        eb = energy_check(case, res)
        free = np.array([not n.boundary for n in case.network.nodes])
        p_mean = case.internal_power_w
        p_hand = duty * 50.0 + (1.0 - duty) * (10.0 / 0.9)
        print(
            f"A duty {duty:.3f}: window {ln:.0f} s centred {ctr:+.1f} s from noon, fits {w.fits}; "
            f"orbits {res.orbits_run}, conv {res.converged}; mean internal {p_mean:.3f} W "
            f"(hand {p_hand:.3f}); energy load {eb.load_w:.3f} rejected {eb.rejected_w:.3f} "
            f"stored {eb.stored_w:+.4f} imbalance {eb.imbalance_w:+.4f} W rel {eb.relative:.2e}; "
            f"steady-load sum {float(np.sum(steady_loads(case.schedule)[free])):.3f} W"
        )
        print("   peaks C: " + ", ".join(f"{n} {peak(res, n):.3f}" for n in NODES))
        rows.append((duty, peak(res, "vis_camera")))
    (d0, t0), (d1, t1) = rows[0], rows[2]
    print(f"A crossing of 45 C between {d0} and {d1}: duty {d0 + (d1 - d0) * (45 - t0) / (t1 - t0):.4f}")
    for duty in (0.55, 0.575):
        case, res = run_b(duty, S.dt_s, S.tol_k)
        print(f"B duty {duty:.3f}: vis_camera peak {peak(res, 'vis_camera'):.3f} C, conv {res.converged}")
    for duty in (0.55, 0.575):
        _, res, _ = run_a(duty, 0.5 * S.dt_s, 0.25 * S.tol_k)
        print(
            f"A duty {duty:.3f} dt 15 s tol 0.005 K: vis_camera peak {peak(res, 'vis_camera'):.3f} C, "
            f"orbits {res.orbits_run}"
        )
    _, res, _ = run_a(0.575, 0.25 * S.dt_s, 0.25 * S.tol_k)
    print(f"A duty 0.575 dt 7.5 s: vis_camera peak {peak(res, 'vis_camera'):.3f} C")
    w = imaging_windows(Pattern.ONE, 0.7, BETA)
    print(f"clip test duty 0.7: fits {w.fits}, duty_actual {w.duty_actual:.4f}, max fit {w.max_fit:.4f}")


if __name__ == "__main__":
    main()
