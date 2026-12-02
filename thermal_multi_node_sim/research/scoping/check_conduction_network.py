"""Independent re-derivation of the headline numbers in research/conduction_network.md.

Standalone: standard library only, no repository imports. SI units. Inputs: INPUTS.md only,
plus ASSUMED values that are marked in the companion review
research/reviews/conduction_network_review.md. This script does not import the script it
checks; every formula is written again here.
Run from the repository root:
    uv run python thermal_multi_node_sim/research/scoping/check_conduction_network.py
"""

import math

SIGMA = 5.670374e-8  # W/m^2/K^4
K_AL = 167.0  # W/m/K, INPUTS 8.4
K_CU = 390.0  # W/m/K, INPUTS 8.4 (low end)
RHO_AL = 2700.0  # kg/m^3, ASSUMED
CP_AL = 896.0  # J/kg/K, INPUTS 8.4
CP_CU = 385.0  # J/kg/K, INPUTS 8.4


def ser(*g: float) -> float:
    """Series combination of conductances [W/K]. Inputs: floats [W/K]. Output: float [W/K]."""
    return 1.0 / sum(1.0 / x for x in g)


def h_lin(eps: float, t_k: float) -> float:
    """Linearised radiation coefficient 4 eps sigma T^3 [W/m^2/K]. Inputs: emittance, T [K]."""
    return 4.0 * eps * SIGMA * t_k**3


def lee_psi(a: float, b: float, t: float, k: float, h: float) -> tuple[float, float]:
    """Lee/Song/Au/Moran spreading resistance, circular source on a disk.

    Inputs: source radius a [m], plate radius b [m], thickness t [m], conductivity k [W/m/K],
    back-face coefficient h [W/m^2/K]. Output: (R_average, R_maximum) [K/W], both including
    the one-dimensional slab term t / (k pi b^2).
    Notes: average uses 0.5 (1 - eps)^1.5 phi; maximum uses (1 - eps) phi / sqrt(pi).
    """
    eps, tau, bi = a / b, t / b, h * b / k
    lam = math.pi + 1.0 / (math.sqrt(math.pi) * eps)
    th = math.tanh(lam * tau)
    phi = (th + lam / bi) / (1.0 + lam / bi * th)
    one_d = eps * tau / math.sqrt(math.pi)
    psi_avg = one_d + 0.5 * (1.0 - eps) ** 1.5 * phi
    psi_max = one_d + (1.0 - eps) * phi / math.sqrt(math.pi)
    den = math.sqrt(math.pi) * k * a
    return psi_avg / den, psi_max / den


def peak_fraction(tau_min: float, on_min: float, period_min: float) -> float:
    """Periodic-steady peak rise over steady rise for an on/off load on a single lump.

    Inputs: time constant, on-time per period, period [min]. Output: fraction [-].
    """
    return (1.0 - math.exp(-on_min / tau_min)) / (1.0 - math.exp(-period_min / tau_min))


def bisect_t(g_c: float, eps_a: float, f_struct: float, t_s: float) -> float:
    """Unpowered imaging-assembly equilibrium temperature [K].

    Inputs: conduction to structure g_c [W/K], eps*A [m^2], fraction of the radiative view
    that sees the structure f_struct [-] (the rest sees 3 K), structure temperature t_s [K].
    Output: temperature [K].
    """
    lo, hi = 3.0, 400.0
    for _ in range(80):
        t = 0.5 * (lo + hi)
        q_rad = eps_a * SIGMA * (f_struct * (t_s**4 - t**4) + (1.0 - f_struct) * (3.0**4 - t**4))
        net = g_c * (t_s - t) + q_rad
        lo, hi = (t, hi) if net > 0.0 else (lo, t)
    return 0.5 * (lo + hi)


print("== A strap ==")
print(f"  copper section for 0.2 W/K over 0.125 m: {0.2 * 0.125 / K_CU * 1e6:.1f} mm2")
e2e = {"low": ser(0.18, 0.3, 0.3), "nom": ser(0.20, 0.8, 0.8), "high": ser(0.20, 3.0, 3.0)}
for c, g in e2e.items():
    print(f"  {c}: end-to-end {g:.3f} W/K, 10 W rise {10.0 / g:.0f} K")
print(f"  cap on end-to-end G with an infinite strap, 0.8 W/K ends: {ser(0.8, 0.8):.2f} W/K")
print(f"  cap with filled ends 3 W/K: {ser(3.0, 3.0):.2f} W/K")
print("  backstop limit for vis camera 45 C, 10 W: T_b < 45 - dT_local - 10 / G_total")
for label, g_s, g_p, dt_loc in (
    ("ideal strap only", 0.20, 0.0, 2.0),
    ("nominal e2e only", e2e["nom"], 0.0, 2.0),
    ("ideal strap + 0.15 parallel", 0.20, 0.15, 2.0),
    ("nominal e2e + 0.15 parallel", e2e["nom"], 0.15, 2.0),
    ("nominal e2e + 0.15, local drop 12 K", e2e["nom"], 0.15, 12.0),
    ("all low (0.082 + 0.06)", e2e["low"], 0.06, 2.0),
    ("all high (0.176 + 0.35)", e2e["high"], 0.35, 2.0),
):
    print(f"    {label:38s}: T_b < {45.0 - dt_loc - 10.0 / (g_s + g_p):6.1f} C")
g_nom_tot = e2e["nom"] + 0.04 + 0.10
print(f"  nominal split of 10 W: strap {10 * e2e['nom'] / g_nom_tot:.1f} W, motor "
      f"{10 * 0.04 / g_nom_tot:.1f} W, radiation {10 * 0.10 / g_nom_tot:.1f} W, "
      f"rise {10 / g_nom_tot:.1f} K")

print("== B gap pads ==")
for name, area in (("vis", 0.050 * 0.030), ("swir", 0.025 * 0.030)):
    g = [k * area / t for k, t in ((3.0, 2e-3), (6.0, 1e-3), (12.0, 0.5e-3))]
    print(f"  {name}: {g[0]:.2f} / {g[1]:.2f} / {g[2]:.1f} W/K")

print("== C Jetson spreading ==")
a_src = math.sqrt(0.020 * 0.020 / math.pi)
b_pl = math.sqrt(0.200 * 0.150 / math.pi)
r_avg, r_max = lee_psi(a_src, b_pl, 0.0125, K_AL, 2.0 * h_lin(0.85, 300.0))
print(f"  Lee average {r_avg:.3f} K/W ({25 * r_avg:.1f} K), maximum {r_max:.3f} K/W "
      f"({25 * r_max:.1f} K at 25 W)")
print(f"  half-space checks: isothermal 1/(4ka) {1 / (4 * K_AL * a_src):.3f}, isoflux "
      f"8/(3 pi^2 k a) {8 / (3 * math.pi**2 * K_AL * a_src):.3f} K/W")
a_ttp = math.sqrt(0.063 * 0.040 / math.pi)
print(f"  with a 63 x 40 mm transfer plate: average "
      f"{lee_psi(a_ttp, b_pl, 0.0125, K_AL, 2.0 * h_lin(0.85, 300.0))[0]:.3f} K/W")

print("== D fin efficiency and in-plane drops ==")
h2 = 2.0 * h_lin(0.9, 300.0)
print(f"  two-face radiation coefficient {h2:.2f} W/m2/K")
for name, t, half in (("kickplate", 0.0125, 0.10), ("kickplate L=0.15", 0.0125, 0.15),
                      ("backstop 3 mm", 0.003, 0.055), ("backstop 6 mm", 0.006, 0.055)):
    ml = math.sqrt(h2 / (K_AL * t)) * half
    print(f"  {name}: mL {ml:.3f}, eta {math.tanh(ml) / ml:.3f}")
g_kp_half = K_AL * 0.150 * 0.0125 / 0.10
print(f"  kickplate in-plane, 0.10 m path: {g_kp_half:.2f} W/K -> {10 / g_kp_half:.1f} K at 10 W")
for t in (0.003, 0.006):
    r_2d = math.log(0.055 / 0.0113) / (2.0 * math.pi * K_AL * t)
    print(f"  backstop {t * 1e3:.0f} mm, radial spreading from a 4 cm2 strap footprint: "
          f"{r_2d:.2f} K/W -> {4.9 * r_2d:.1f} K at 4.9 W, {10 * r_2d:.1f} K at 10 W")
for span, width in ((0.110, 0.150), (0.125, 0.110)):
    g_bs = K_AL * width * 0.006 / span
    print(f"  backstop 6 mm span {span} m, width {width} m: {g_bs:.2f} W/K, joint chain "
          f"{ser(0.8, g_bs, 0.8):.3f} W/K")
g_mp = K_AL * 0.200 * 0.006 / 0.150
print(f"  port-starboard total nominal: "
      f"{ser(0.8, K_AL * 0.150 * 0.006 / 0.110, 0.8) + ser(1.0, g_mp, 1.0) + e2e['nom']:.2f} W/K")

print("== E strap 2 share of Jetson heat (two-plate network, radiation g_r each) ==")
for label, g_struct, g_s2 in (("nominal", 0.674, e2e["nom"]),
                              ("low joints, low strap", ser(0.3, 1.37, 0.3) + ser(0.4, 1.34, 0.4),
                               e2e["low"]),
                              ("low joints, high strap", ser(0.3, 1.37, 0.3) + ser(0.4, 1.34, 0.4),
                               e2e["high"])):
    for g_r in (0.17, 0.33):
        d_t = 25.0 / (g_r + 2.0 * (g_struct + g_s2))
        print(f"  {label:24s} g_r {g_r:.2f}: dT {d_t:5.1f} K, strap {g_s2 * d_t:.2f} W "
              f"({100 * g_s2 * d_t / 25:.1f} percent; {100 * g_s2 * (d_t + 5.0) / 25:.1f} "
              f"with 5 K footprint excess)")

print("== F capacitances ==")
mass = {
    "vis_cam": (0.065, 800.0), "swir_cam": (0.035, 800.0), "vis_lens": (0.260, 700.0),
    "swir_lens": (0.109, 700.0), "cam_mount": (0.200, CP_AL), "end_fit": (0.100, CP_CU),
    "img_rest": (0.231, CP_AL),
    "kick_port": (0.2 * 0.15 * 0.0125 * RHO_AL, CP_AL),
    "kick_stbd": (0.2 * 0.15 * 0.0125 * RHO_AL, CP_AL),
    "backstop": (0.11 * 0.15 * 0.006 * RHO_AL, CP_AL), "jetson": (0.400, 800.0),
    "motor": (0.489, 500.0), "eps": (0.30, 800.0), "cover": (0.15, CP_AL),
    "straps_fits": (0.29, CP_CU), "fasteners": (0.30, 600.0), "mount_plate": (0.876, CP_AL),
}
img_keys = ("vis_cam", "swir_cam", "vis_lens", "swir_lens", "cam_mount", "end_fit", "img_rest")
m_tot = sum(m for m, _ in mass.values())
c_tot = sum(m * c for m, c in mass.values())
c_img = sum(mass[k][0] * mass[k][1] for k in img_keys)
m_img = sum(mass[k][0] for k in img_keys)
print(f"  mass total {m_tot:.3f} kg (imaging {m_img:.3f}); C imaging {c_img:.0f}, structure "
      f"{c_tot - c_img:.0f}, total {c_tot:.0f} J/K; 5490 / total = {5490 / c_tot:.3f}")
print(f"  motor cut-out mass if through: {0.07 * 0.07 * 0.0125 * RHO_AL:.3f} kg")
for g in (0.15, 0.30):
    print(f"  imaging tau at {g} W/K: {c_img / g / 60:.1f} min")
g_lo, g_hi = e2e["low"] + 0.01 + 0.05, e2e["high"] + 0.15 + 0.20
print(f"  full G range {g_lo:.2f} to {g_hi:.2f} W/K -> tau {c_img / g_hi / 60:.0f} to "
      f"{c_img / g_lo / 60:.0f} min; nominal {c_img / g_nom_tot / 60:.0f} min")
for g in (0.45, 1.5, 5.0):
    print(f"  structure tau at {g} W/K: {(c_tot - c_img) / g / 60:.0f} min")
g_cold = 0.0626 * h_lin(0.9, 213.0)
print(f"  structure radiation-only at 213 K, 0.0626 m2: {g_cold:.3f} W/K -> tau "
      f"{(c_tot - c_img) / g_cold / 3600:.1f} h")
for tau in (42.0, 64.0, 85.0):
    print(f"  duty cycle, tau {tau:.0f} min: peak/steady = {peak_fraction(tau, 56.6, 92.8):.2f} "
          f"(on all sunlit arc), {peak_fraction(tau, 46.4, 92.8):.2f} (50 percent), "
          f"{peak_fraction(tau, 23.2, 92.8):.2f} (25 percent)")

print("== G motor path ==")
g_shaft = 14.4 * math.pi * 0.006**2 / 4.0 / 0.020
print(f"  shaft at k 14.4: {g_shaft:.4f} W/K; rotor-stator radiation, eps 0.3 both sides: "
      f"{h_lin(1 / (2 / 0.3 - 1), 293.0) * 2 * math.pi * 0.025 * 0.015:.4f} W/K")
for g_b in (0.005, 0.03, 0.1):
    print(f"  bearings {g_b}: shaft in series {ser(g_shaft, g_b):.4f} W/K (+ harness 0.005 "
          f"+ radiation 0.002 = {ser(g_shaft, g_b) + 0.007:.4f})")
for gm in (0.01, 0.04, 0.15):
    print(f"  G_motor {gm}: 10 W rise {10 / (e2e['nom'] + gm + 0.10):.1f} K")
for g_j in (3.0, 1.0, 0.3):
    print(f"  stator above kickplate at 10 W, joint {g_j}: {10 / g_j:.1f} K")

print("== H lens front element ==")
a_fe = math.pi * 0.020**2
q_space = 0.85 * SIGMA * a_fe * 253.15**4
print(f"  loss to deep space at -20 C: {q_space:.3f} W; drops "
      + " / ".join(f"{q_space / g:.1f}" for g in (0.01, 0.03, 0.1)) + " K")
f_earth = (6371.0 / 6791.0) ** 2
q_earth = 0.85 * a_fe * (SIGMA * 253.15**4 - f_earth * 241.0)
print(f"  nadir view, Earth IR 241 W/m2, F {f_earth:.3f}: net loss at -20 C {q_earth:.3f} W")
g_glass = 8.0 * math.pi * 1.1 * 0.005
print(f"  glass disk mean-to-edge 8 pi k t (k 1.1, t 5 mm): {g_glass:.3f} W/K")
for h_c in (200.0, 1000.0):
    g_seat = 2.0 * h_c * math.pi * 0.040 * 0.001
    print(f"  seat + retainer, 1 mm annulus each, h {h_c:.0f}: {g_seat:.3f} W/K; with glass "
          f"{ser(g_glass, g_seat):.3f} W/K -> {q_space / ser(g_glass, g_seat):.1f} K")

print("== I unpowered imaging assembly, structure -60 C ==")
for g_c in (0.02, 0.17):
    for eps_a in (0.0015, 0.0255):
        row = " / ".join(f"{bisect_t(g_c, eps_a, f, 213.15) - 273.15:6.1f}" for f in (0.0, 0.7, 0.9))
        print(f"  G_c {g_c:.2f} epsA {eps_a:.4f}: T_img [C] for structure view 0 / 0.7 / 0.9 = {row}")
print(f"  radiative coupling epsA 0.0015 / 0.0255 at 213 K: {h_lin(1.0, 213.0) * 0.0015:.4f} / "
      f"{h_lin(1.0, 213.0) * 0.0255:.4f} W/K; at 300 K: {h_lin(1.0, 300.0) * 0.0015:.4f} / "
      f"{h_lin(1.0, 300.0) * 0.0255:.4f} W/K")
print(f"  4 Wh heater, 12 mW into 0.2 W/K: {0.012 / 0.2:.2f} K")

print("== J imaging-assembly radiation to the cavity (305 K mean) ==")
for area in (0.03, 0.06):
    for eps in (0.1, 0.85):
        print(f"  area {area} m2, eps {eps}: {h_lin(eps, 305.0) * area:.3f} W/K")
