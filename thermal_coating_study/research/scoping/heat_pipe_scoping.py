"""Heat pipe scoping numbers for research/heat_pipes.md (numpy only, standalone).

Sections:
1. Saturation pressure of candidate fluids at 55, 100, 125 C (Antoine fits, ASSUMED
   coefficients from the NIST WebBook form log10(P/bar) = A - B / (T/K + C); ranges noted).
2. Stored energy per NASA-STD-5019A basis (adiabatic expansion of a perfect gas),
   E = P V / (k - 1) * (1 - (Pa / P)**((k - 1) / k)), for typical pipe vapor volumes.
3. Frozen copper-water pipe: wall + wick conduction ("off" conductance).
4. End-to-end conductance of a heat pipe link including clamp/saddle interfaces.
5. Benefit estimates against the strap and plain aluminum paths of conduction_network.md.
6. Radiator-on-a-switch: added heat loss of a radiator panel, hard-bolted vs frozen pipes.
"""

import numpy as np

SIGMA = 5.670374e-8
T_C = np.array([55.0, 100.0, 125.0])

# (A, B, C, valid_K_lo, valid_K_hi)
ANTOINE = {
    "water (255-373 K)": (4.6543, 1435.264, -64.848, 255.9, 373.0),
    "water (379-573 K)": (3.55959, 643.748, -198.043, 379.0, 573.0),
    "ammonia": (4.86886, 1113.928, -10.409, 239.6, 371.5),
    "methanol": (5.20409, 1581.341, -33.50, 288.1, 356.8),
    "acetone": (4.42448, 1312.253, -32.445, 259.2, 507.6),
}


def p_sat_kpa(name: str, t_c: np.ndarray) -> np.ndarray:
    """Saturation pressure in kPa from an Antoine fit (bar -> kPa)."""
    a, b, c, _, _ = ANTOINE[name]
    t_k = t_c + 273.15
    return 100.0 * 10.0 ** (a - b / (t_k + c))


print("1. Saturation pressure, kPa, at 55 / 100 / 125 C (x = outside fit range)")
for name, (_, _, _, lo, hi) in ANTOINE.items():
    p = p_sat_kpa(name, T_C)
    flags = ["" if lo <= t + 273.15 <= hi else "x" for t in T_C]
    cells = " / ".join(f"{v:8.1f}{f}" for v, f in zip(p, flags))
    print(f"   {name:20s} {cells}")
print("   check: water at 100 C =", round(float(p_sat_kpa("water (255-373 K)",
                                                         np.array([100.0]))[0]), 1), "kPa")

print("\n2. Stored energy (J), E = P V / (k-1) * (1 - (Pa/P)^((k-1)/k)), Pa = 101.3 kPa")


def stored_energy(p_kpa: float, v_m3: float, k: float = 1.3, pa_kpa: float = 101.325) -> float:
    """Adiabatic-expansion stored energy in J; zero if P <= Pa."""
    p = p_kpa * 1e3
    pa = pa_kpa * 1e3
    if p <= pa:
        return 0.0
    return p * v_m3 / (k - 1.0) * (1.0 - (pa / p) ** ((k - 1.0) / k))


volumes = {
    "6 mm pipe, 0.30 m, 3.5 mm core": np.pi / 4 * 0.0035**2 * 0.30,
    "8 mm pipe, 0.30 m, 5.0 mm core": np.pi / 4 * 0.0050**2 * 0.30,
    "vapor chamber 90x70x1.5 mm void": 0.090 * 0.070 * 0.0015,
}
cases = [("water 125 C", 232.0), ("methanol 125 C", 740.0), ("ammonia 55 C", 2310.0),
         ("ammonia 100 C", 6280.0), ("ammonia 125 C", 9900.0)]
for vname, v in volumes.items():
    row = ", ".join(f"{c} {stored_energy(p, v):.2f}" for c, p in cases)
    print(f"   {vname} (V = {v*1e6:.2f} cm^3): {row}")
print("   threshold NASA-STD-5019A: 19307 J")

print("\n3. Frozen copper-water pipe conduction (off state), per pipe")
k_cu, k_wick, k_ice = 390.0, 60.0, 2.5  # W/m/K; wick = sintered Cu ~50 % porosity, ASSUMED
for od, wall, wick, length in [(0.006, 0.0004, 0.0006, 0.2), (0.008, 0.0005, 0.0008, 0.2),
                               (0.006, 0.0004, 0.0006, 0.3)]:
    r_o = od / 2
    r_w = r_o - wall
    r_v = r_w - wick
    a_wall = np.pi * (r_o**2 - r_w**2)
    a_wick = np.pi * (r_w**2 - r_v**2)
    g_off = (k_cu * a_wall + k_wick * a_wick) / length
    print(f"   OD {od*1e3:.0f} mm, L {length:.1f} m: G_off = {g_off:.4f} W/K "
          f"(wall {k_cu*a_wall/length:.4f}, wick+ice {k_wick*a_wick/length:.4f})")

print("\n4. Heat pipe link end to end (pipe + two interfaces), W/K")
for label, r_pipe, r_if in [("good: soldered blocks", 0.10, 0.05), ("nominal: clamped saddles",
                            0.20, 0.25), ("poor: bolted saddles, bends", 0.40, 0.60)]:
    g = 1.0 / (r_pipe + 2 * r_if)
    print(f"   {label:30s} R_pipe {r_pipe:.2f} K/W, R_if {r_if:.2f} K/W each -> G {g:.2f} W/K")

print("\n5. Benefit against conduction_network.md values")
g_strap = 0.133  # strap end to end nominal, DERIVED in conduction_network.md
g_hp = np.array([0.8, 1.4, 4.0])  # poor / nominal / good from section 4 (rounded)
print(f"   heat pipe / strap ratio: {np.round(g_hp / g_strap, 1)}")
g_struct = 0.68  # port-starboard via backstop + mounting plate (0.31 + 0.37), DERIVED
q_ps = 12.0  # W moved port -> starboard, ASSUMED typical
for g_new in (g_strap, *g_hp):
    dt = q_ps / (g_struct + g_new)
    print(f"   port-starboard link {g_struct:.2f} + {g_new:.2f} W/K: dT for {q_ps:.0f} W = "
          f"{dt:.1f} K")
# Jetson spreading
for r_spread, lbl in [(0.164, "Al plate avg (review)"), (0.196, "Al plate max"),
                      (0.05, "vapor chamber, ASSUMED"), (0.03, "VC best, ASSUMED")]:
    print(f"   Jetson spreading {lbl:24s} {r_spread:.3f} K/W -> {25*r_spread:.1f} K at 25 W")

print("\n6. Radiator panel on a switch (off-facility, cold)")
t = 213.15  # -60 C
for area in (0.03, 0.06, 0.10):
    g_rad = 4 * SIGMA * 0.9 * t**3 * area
    for g_link, lbl in [(1.0, "bolted 1 W/K"), (0.03, "2 frozen pipes + isolators")]:
        g_eff = 1 / (1 / g_rad + 1 / g_link)
        print(f"   A {area:.2f} m^2: G_rad {g_rad:.3f} W/K, {lbl:28s} -> G_eff {g_eff:.3f} W/K")

print("\n7. Powered freeze-thaw cycle count if the radiator end freezes every eclipse")
orbits = 180 * 24 * 60 / 92.8
print(f"   orbits in 180 d: {orbits:.0f}")
