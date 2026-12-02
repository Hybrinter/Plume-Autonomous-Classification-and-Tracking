"""Scoping numbers for the internal conduction network (thermal coating study).

Standalone: numpy only, no repository imports. SI units. Prints a short summary.
Every input is tagged in the companion note research/conduction_network.md.
Run from the repository root: uv run python thermal_multi_node_sim/research/scoping/conduction_scoping.py
"""

import numpy as np

SIGMA = 5.670374e-8  # W/m^2/K^4
K_AL = 167.0  # 6061-T6, VERIFIED (INPUTS 8.4)
K_CU = 390.0  # OFHC copper, low end of VERIFIED range
RHO_AL = 2700.0  # ASSUMED handbook value
CP_AL, CP_CU = 896.0, 385.0  # VERIFIED (INPUTS 8.4)


def series(*g: float) -> float:
    """Series combination of conductances [W/K]."""
    return 1.0 / sum(1.0 / x for x in g)


def h_rad(eps: float, t_k: float) -> float:
    """Linearised radiation coefficient to a 0 K sink [W/m^2/K]."""
    return 4.0 * eps * SIGMA * t_k**3


def lee_spreading(a: float, b: float, t: float, k: float, h: float) -> float:
    """Song/Lee/Yovanovich average spreading resistance, circular source on disk [K/W]."""
    eps, tau, bi = a / b, t / b, h * b / k
    lam = np.pi + 1.0 / (np.sqrt(np.pi) * eps)
    phi = (np.tanh(lam * tau) + lam / bi) / (1.0 + lam / bi * np.tanh(lam * tau))
    psi = eps * tau / np.sqrt(np.pi) + (1.0 - eps) * phi / np.sqrt(np.pi)
    return float(psi / (np.sqrt(np.pi) * k * a))


print("== 1 gap pad conductance G = k A / t (bulk only) ==")
areas = {"vis": 0.050 * 0.030, "swir": 0.025 * 0.030}  # GIVEN
cases = {"low": (3.0, 2.0e-3), "nom": (6.0, 1.0e-3), "high": (12.0, 0.5e-3)}  # ASSUMED (k, t)
for name, area in areas.items():
    vals = [k * area / t for k, t in cases.values()]
    print(f"  pad {name}: A={area:.2e} m2  G low/nom/high = " + " / ".join(f"{v:.1f}" for v in vals))

print("== 3 strap end-to-end and required conductance ==")
a_strap = 0.2 * 0.125 / K_CU  # DERIVED from 0.2 W/K rating
print(f"  implied copper section for 0.2 W/K over 0.125 m: {a_strap*1e6:.0f} mm2")
g_end = {"low": 0.3, "nom": 0.8, "high": 3.0}  # ASSUMED per bolted end-fitting interface
g_core = {"low": 0.18, "nom": 0.20, "high": 0.20}  # ASSUMED rating spread
g_e2e = {c: series(g_core[c], g_end[c], g_end[c]) for c in g_end}
print("  end-to-end G low/nom/high = " + " / ".join(f"{g_e2e[c]:.3f}" for c in g_e2e))
for c in g_e2e:
    print(f"  {c}: 10 W rise via strap alone = {10.0 / g_e2e[c]:.0f} K")
dt_local = 2.0  # ASSUMED camera -> pad -> end fitting drop [K]
print("  required strap G [W/K] to hold vis camera < 45 C, 10 W, local drop 2 K")
print("  T_backstop [C] : strap only | with 0.15 W/K parallel (motor+radiation)")
for tb in (0.0, 10.0, 20.0, 30.0, 35.0, 40.0):
    g_tot = 10.0 / (45.0 - tb - dt_local)
    print(f"    {tb:5.0f} : {g_tot:5.2f} | {max(g_tot - 0.15, 0.0):5.2f}")

print("== 4 motor path rotor -> starboard kickplate ==")
d_sh, l_sh = 6.0e-3, 20.0e-3  # ASSUMED shaft
g_shaft = 16.0 * np.pi * d_sh**2 / 4.0 / l_sh  # stainless shaft
g_gap = h_rad(0.3, 293.0) * 2.0 * np.pi * 0.025 * 0.015  # ASSUMED rotor-stator radiative gap
print(f"  shaft {g_shaft:.3f} W/K, rotor-stator radiation {g_gap:.4f} W/K")
g_motor = {"low": 0.01, "nom": 0.04, "high": 0.15}  # ASSUMED bearings dominate
g_rad_img = {"low": 0.05, "nom": 0.10, "high": 0.20}  # ASSUMED imaging-assembly radiation
for gm in g_motor.values():
    dt = 10.0 / (g_e2e["nom"] + gm + g_rad_img["nom"])
    print(f"  G_motor={gm:.2f}: imaging rise above structure/sink at 10 W = {dt:.1f} K")

print("== 4b unpowered imaging assembly equilibrium (structure -60 C, sink -270 C) ==")
t_struct = 213.15
for g_c in (0.02, 0.05, 0.17, 0.5):
    for ea in (0.05 * 0.03, 0.85 * 0.03):  # eps*A [m2], low-e vs high-e imaging coating
        lo, hi = 3.0, 400.0
        for _ in range(60):
            t = 0.5 * (lo + hi)
            net = g_c * (t_struct - t) - ea * SIGMA * (t**4 - 3.0**4)
            lo, hi = (t, hi) if net > 0 else (lo, t)
        print(f"  G_c={g_c:.2f} epsA={ea:.4f}: T_img = {t - 273.15:6.1f} C")

print("== 5 lens front element ==")
a_fe = np.pi * 0.02**2  # ASSUMED 40 mm clear aperture
q_fe = 0.85 * SIGMA * a_fe * (253.15**4 - 3.0**4)
for g_fe in (0.01, 0.03, 0.1):
    print(f"  front element at -20 C to deep space loses {q_fe:.2f} W; drop {q_fe/g_fe:.1f} K at G={g_fe}")

print("== 6 Jetson ==")
a_src = np.sqrt(0.020 * 0.020 / np.pi)  # ASSUMED 20 mm x 20 mm effective source
b_pl = np.sqrt(0.200 * 0.150 / np.pi)  # GIVEN plate
r_sp = lee_spreading(a_src, b_pl, 0.0125, K_AL, 2.0 * h_rad(0.85, 300.0))
print(f"  spreading R into 12.5 mm plate = {r_sp:.3f} K/W -> {25*r_sp:.1f} K at 25 W")
for r_tim in (0.05, 0.2, 0.5):
    print(f"  TIM R={r_tim:.2f} K/W -> {25*r_tim:.1f} K at 25 W")

print("== 7 fin efficiency and kickplate coupling ==")
for name, t, half in (("kickplate", 0.0125, 0.10), ("backstop 3mm", 0.003, 0.055), ("backstop 6mm", 0.006, 0.055)):
    m = np.sqrt(2.0 * h_rad(0.9, 300.0) / (K_AL * t))
    print(f"  {name}: mL={m*half:.2f}, eta={np.tanh(m*half)/(m*half):.3f}")
g_bs = K_AL * 0.150 * 0.006 / 0.110  # ASSUMED 6 mm backstop
g_mp = K_AL * 0.200 * 0.006 / 0.150  # ASSUMED 6 mm effective mounting plate web
g_kk = series(0.8, g_bs, 0.8) + series(1.0, g_mp, 1.0) + g_e2e["nom"]
print(f"  backstop span {g_bs:.2f}, mounting plate span {g_mp:.2f}, port-stbd total {g_kk:.2f} W/K")

print("== 8 capacitances [J/K] ==")
cap = {
    "vis_cam": 0.065 * 800, "swir_cam": 0.035 * 800, "vis_lens": 0.260 * 700,
    "swir_lens": 0.109 * 700, "cam_mount": 0.200 * CP_AL, "end_fit_img": 0.100 * CP_CU,
    "img_rest(hood etc)": 0.231 * CP_AL,
    "kick_port": 0.2 * 0.15 * 0.0125 * RHO_AL * CP_AL, "kick_stbd": 0.2 * 0.15 * 0.0125 * RHO_AL * CP_AL,
    "backstop6mm": 0.11 * 0.15 * 0.006 * RHO_AL * CP_AL, "jetson": 0.400 * 800, "motor": 0.489 * 500,
    "eps": 0.30 * 800, "cover": 0.15 * CP_AL, "straps+fits": 0.14 * CP_CU + 0.15 * CP_CU,
    "fasteners+harness": 0.30 * 600, "mount_plate": 0.876 * CP_AL,
}
img = sum(v for k, v in cap.items() if k in ("vis_cam", "swir_cam", "vis_lens", "swir_lens", "cam_mount", "end_fit_img", "img_rest(hood etc)"))
tot = sum(cap.values())
print(f"  imaging {img:.0f}, structure {tot-img:.0f}, total {tot:.0f}")
for g in (0.15, 0.3):
    print(f"  imaging tau at G={g} W/K: {img/g/60:.0f} min")
for g in (0.45, 1.5, 5.0):
    print(f"  structure tau at G={g} W/K: {(tot-img)/g/60:.0f} min")
