"""RESULTS.md and figures for the ISS thermal extremes study.

Generated artifact, not an STE descriptive doc.

Contains:
  - RADIATOR_CANDIDATES: coatings traded for the radiator.
  - write_all: run every case, write figures and RESULTS.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from analysis.studies.iss_thermal_extremes.assumptions import (
    C_TO_K,
    COLD_ALBEDO,
    COLD_OLR_W_M2,
    COLD_SOLAR_W_M2,
    DEFAULT_SPEC,
    HOT_ALBEDO,
    HOT_OLR_W_M2,
    HOT_SOLAR_W_M2,
    ISS_ALTITUDE_M,
    OUT_DIR,
    STUDY_DIR,
    PayloadSpec,
    build_model,
    face_area,
)
from analysis.studies.iss_thermal_extremes.coatings import (
    A276,
    AZ93,
    AZWLA2,
    OSR_AG_FEP,
    S13GP,
    Z93P,
    Coating,
)
from analysis.studies.iss_thermal_extremes.environment import period_s
from analysis.studies.iss_thermal_extremes.figures import plot_radiator_sweep, plot_worst_orbits
from analysis.studies.iss_thermal_extremes.model import march_orbits
from analysis.studies.iss_thermal_extremes.sweep import (
    area_sweep,
    cooldown_start,
    radiator_trade,
    required_heater_w,
    worst_cold,
    worst_cooldown_s,
    worst_hot,
)

RADIATOR_CANDIDATES: tuple[Coating, ...] = (AZWLA2, Z93P, AZ93, OSR_AG_FEP, S13GP, A276)
SWEEP_COATINGS: tuple[Coating, ...] = (AZ93, OSR_AG_FEP, S13GP, A276)


def _c(k: float) -> str:
    """Format a kelvin value as degrees Celsius.

    Args:
        k: Temperature, K.

    Returns:
        String such as ``-12.3``.
    """
    return "n/a" if math.isnan(k) else f"{k - C_TO_K:.1f}"


def _a(m2: float) -> str:
    """Format an area, or a dash for NaN.

    Args:
        m2: Area, m^2.

    Returns:
        String with four decimals.
    """
    return "none fits" if math.isnan(m2) else f"{m2:.4f}"


def _h(seconds: float) -> str:
    """Format a duration in hours.

    Args:
        seconds: Duration, s. Infinity means the limit is never reached.

    Returns:
        String such as ``3.2 h``.
    """
    if math.isnan(seconds):
        return "n/a"
    if math.isinf(seconds):
        return "never (within horizon)"
    return f"{seconds / 3600.0:.1f} h"


def _w(watts: float) -> str:
    """Format a heater rating.

    Args:
        watts: Heater rating, W. NaN means more than the search bound.

    Returns:
        String such as ``12.2 W``.
    """
    return "> 500 W" if math.isnan(watts) else f"{watts:.1f} W"


def _spec_table(spec: PayloadSpec) -> list[str]:
    """Return markdown rows describing the spec.

    Args:
        spec: Payload spec.

    Returns:
        Markdown lines.
    """
    mli = "none" if spec.mli_e_star is None else f"e* = {spec.mli_e_star}"
    return [
        "| Input | Value |",
        "|---|---|",
        f"| Box (zenith x ram x normal) | {spec.size_zenith_m} x {spec.size_ram_m} x "
        f"{spec.size_normal_m} m |",
        f"| Electronics node | {spec.electronics_mass_kg} kg, "
        f"{spec.electronics_cp_j_kg_k} J/(kg K) |",
        f"| Shell node | {spec.shell_mass_kg} kg, {spec.shell_cp_j_kg_k} J/(kg K) |",
        f"| Coupling | G = {spec.g_cond_w_k} W/K, eps*A internal = {spec.a_rad_int_m2} m^2 |",
        f"| Hot power (sun / eclipse) | {spec.hot_power_sunlit_w} / {spec.hot_power_eclipse_w} W |",
        f"| Cold power (sun / eclipse) | {spec.cold_power_sunlit_w} / "
        f"{spec.cold_power_eclipse_w} W |",
        f"| Radiator | {spec.radiator_area_m2} m^2 {spec.radiator_coating.key} on "
        f"{spec.radiator_face} |",
        f"| Other surfaces | {spec.bare_coating.key}, MLI {mli} |",
        f"| Operating limits | {_c(spec.op_min_k)} to {_c(spec.op_max_k)} degC |",
        f"| Survival limits | {_c(spec.survival_min_k)} to {_c(spec.survival_max_k)} degC |",
        f"| Heater | {spec.heater_max_w} W, setpoint {_c(spec.heater_setpoint_k)} degC, "
        f"band {spec.heater_band_k} K |",
    ]


def write_all(spec: PayloadSpec = DEFAULT_SPEC) -> tuple[Path, list[Path]]:
    """Run every case and write RESULTS.md plus figures.

    Args:
        spec: Payload spec.

    Returns:
        (RESULTS.md path, figure paths).
    """
    hot = worst_hot(spec, dt_s=10.0)
    cold = worst_cold(spec, False, dt_s=10.0)
    heater_w = required_heater_w(spec)
    cooldown_s, cooldown_beta = worst_cooldown_s(spec)
    rad_face_area = face_area(spec, spec.radiator_face)
    trades = [radiator_trade(spec, c, rad_face_area) for c in RADIATOR_CANDIDATES]
    areas = np.linspace(0.02, 1.0, 13) * rad_face_area
    sweeps = [(c, *area_sweep(spec, c, areas)) for c in SWEEP_COATINGS]

    unpowered, x0 = cooldown_start(spec, cooldown_beta)
    horizon_s = 1.5 * cooldown_s if math.isfinite(cooldown_s) else 48.0 * 3600.0
    n_orbits = max(1, math.ceil(min(horizon_s, 96.0 * 3600.0) / period_s(unpowered.env)))
    t_cool, s_cool = march_orbits(build_model(spec), unpowered, x0, n_orbits)
    figs = [
        plot_worst_orbits(spec, hot, (cooldown_beta, t_cool, s_cool), OUT_DIR / "worst_orbits.png"),
        plot_radiator_sweep(spec, areas, sweeps, OUT_DIR / "radiator_sweep.png"),
    ]
    hot_ok = hot.orbit.te_max_k <= spec.op_max_k
    cold_ok = cold.orbit.te_min_k >= spec.survival_min_k
    lines = [
        "# ISS thermal extremes: results",
        "",
        "Generated by `uv run python -m analysis.studies.iss_thermal_extremes`.",
        "",
        "> PLACEHOLDER SPEC. Every payload input below is a placeholder until it is",
        "> replaced with the real spec in `assumptions.py`.",
        "",
        "## Inputs",
        "",
        *_spec_table(spec),
        "",
        f"Orbit: circular, {ISS_ALTITUDE_M / 1e3:.0f} km, LVLH-fixed attitude, beta searched "
        "over -75 to +75 deg.",
        f"Hot environment: {HOT_SOLAR_W_M2} W/m^2 solar, albedo {HOT_ALBEDO}, OLR {HOT_OLR_W_M2} "
        "W/m^2, EOL absorptance.",
        f"Cold environment: {COLD_SOLAR_W_M2} W/m^2 solar, albedo {COLD_ALBEDO}, OLR "
        f"{COLD_OLR_W_M2} W/m^2, BOL absorptance.",
        "",
        "## Worst cases",
        "",
        "| Case | Worst beta | Electronics min / max [degC] | Shell min / max [degC] | Limit "
        "| Pass |",
        "|---|---|---|---|---|---|",
        f"| Hot, powered | {math.degrees(hot.beta_rad):+.0f} deg | {_c(hot.orbit.te_min_k)} / "
        f"{_c(hot.orbit.te_max_k)} | {_c(float(hot.orbit.ts_k.min()))} / "
        f"{_c(float(hot.orbit.ts_k.max()))} | op max {_c(spec.op_max_k)} | "
        f"{'yes' if hot_ok else 'NO'} |",
        f"| Cold, unpowered | {math.degrees(cold.beta_rad):+.0f} deg | "
        f"{_c(cold.orbit.te_min_k)} / {_c(cold.orbit.te_max_k)} | "
        f"{_c(float(cold.orbit.ts_k.min()))} / {_c(float(cold.orbit.ts_k.max()))} | "
        f"survival min {_c(spec.survival_min_k)} | {'yes' if cold_ok else 'NO'} |",
        "",
        "An unpowered periodic orbit always settles at the environment sink temperature, so",
        "the cold row shows where the payload ends up, not how fast. Two cold metrics matter:",
        "",
        f"- Time to survival minimum after power loss (from the coldest powered orbit): "
        f"{_h(cooldown_s)} (worst beta {math.degrees(cooldown_beta):+.0f} deg).",
        "- Survival heater rating that holds the survival minimum with the cold power "
        f"schedule: {'none needed' if heater_w == 0.0 else _w(heater_w)}.",
        "",
        "![worst hot orbit and cooldown](outputs/worst_orbits.png)",
        "",
        "## Radiator coating trade",
        "",
        f"Radiator on {spec.radiator_face} (face area {rad_face_area:.4f} m^2). Each coating is "
        "sized to the smallest radiator that meets the hot operating maximum; cooldown and "
        "heater are then evaluated at that size. Smaller is better for the cold case.",
        "",
        "| Coating | alpha BOL / EOL | epsilon | Source | Radiator for hot [m^2] | "
        "Cooldown to survival min | Survival heater |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in trades:
        c = t.coating
        lines.append(
            f"| {c.name} | {c.alpha_bol:.2f} / {c.alpha_eol:.2f} | {c.epsilon:.2f} | {c.source} | "
            f"{_a(t.a_hot_min_m2)} | {_h(t.cooldown_s)} | "
            f"{'n/a' if math.isnan(t.a_hot_min_m2) else _w(t.heater_w)} |"
        )
    lines += [
        "",
        "![radiator sweep](outputs/radiator_sweep.png)",
        "",
        "## Model limits",
        "",
        "- Two lumped nodes. No gradients inside the electronics or across the shell.",
        "- No ISS structure blockage, reflection, or IR from nearby hardware.",
        "- No conduction to the ISS mounting interface (treated as adiabatic).",
        "- Cylindrical shadow, no penumbra. First-order albedo model.",
        "- Fixed LVLH attitude; no ISS attitude excursions.",
    ]
    path = STUDY_DIR / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, figs
