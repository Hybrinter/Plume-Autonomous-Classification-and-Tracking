"""Independent check of research/heat_pipes.md and heat_pipe_scoping.py (standard library only).

Does not import the checked script. Every block prints the checked value next to the
reviewer value. Results are quoted in research/reviews/heat_pipes_review.md.

Non-obvious content:
- Water saturation pressure uses the IAPWS (Wagner and Pruss) auxiliary equation, not an
  Antoine fit. Ammonia uses a Wagner-type ancillary form with coefficients quoted from memory
  (ASSUMED); it is anchored at the critical point (405.40 K, 11.339 MPa).
- Stored energy is given for expansion to 101.325 kPa (the checked script) and to vacuum
  (the external ISS condition), and a flashing-liquid bound is added.
- The fluid inventory is derived from the wick pore volume of the checked script's own
  geometry instead of being assumed.
- Sections 7 to 10 are reviewer additions: radiator latch states, vapor-limited transport
  between 0 and 20 C, ice migration by sublimation in a long cold soak, and tube strength.

Run: uv run python thermal_multi_node_sim/research/scoping/check_heat_pipes.py
Units: SI. Temperatures in deg C unless a name ends in _k.
"""

import math

SIGMA = 5.670374e-8  # W/m^2/K^4
R_GAS = 8.314462  # J/mol/K
M_H2O = 0.0180153  # kg/mol
ATM = 101.325  # kPa


def p_sat_water_kpa(t_c: float) -> float:
    """Saturation pressure of water over liquid.

    Inputs: t_c (float), temperature in deg C, valid 0 to 373.9.
    Output: float, pressure in kPa.
    Notes: IAPWS auxiliary saturation equation (Wagner and Pruss form).
    """
    t_crit = 647.096
    p_crit = 22064.0
    t_k = t_c + 273.15
    tau = 1.0 - t_k / t_crit
    poly = (-7.85951783 * tau + 1.84408259 * tau**1.5 - 11.7866497 * tau**3
            + 22.6807411 * tau**3.5 - 15.9618719 * tau**4 + 1.80122502 * tau**7.5)
    return p_crit * math.exp(t_crit / t_k * poly)


def p_sat_ammonia_kpa(t_c: float) -> float:
    """Saturation pressure of ammonia.

    Inputs: t_c (float), temperature in deg C, valid -77 to 132.
    Output: float, pressure in kPa.
    Notes: Wagner-type ancillary form; coefficients from reviewer memory (ASSUMED).
    """
    t_crit = 405.40
    p_crit = 11339.0
    t_k = t_c + 273.15
    th = 1.0 - t_k / t_crit
    poly = -7.296510 * th + 1.618053 * th**1.5 - 1.956546 * th**2.5 - 2.114118 * th**5
    return p_crit * math.exp(t_crit / t_k * poly)


def p_ice_pa(t_c: float) -> float:
    """Vapor pressure over ice.

    Inputs: t_c (float), temperature in deg C, valid -160 to 0.
    Output: float, pressure in Pa.
    Notes: Murphy and Koop (2005) form, quoted from memory (ASSUMED); 611.7 Pa at 0.01 C.
    """
    t_k = t_c + 273.15
    return math.exp(9.550426 - 5723.265 / t_k + 3.53068 * math.log(t_k) - 0.00728332 * t_k)


def t_sat_water_c(p_kpa: float) -> float:
    """Saturation temperature of water by bisection.

    Inputs: p_kpa (float), pressure in kPa.
    Output: float, temperature in deg C.
    """
    lo, hi = 1.0, 370.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p_sat_water_kpa(mid) < p_kpa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def stored_energy_j(p_kpa: float, v_m3: float, pa_kpa: float, k: float = 1.3) -> float:
    """Adiabatic perfect-gas expansion energy.

    Inputs: p_kpa (float) absolute pressure; v_m3 (float) gas volume; pa_kpa (float) final
    pressure (0 for vacuum); k (float) ratio of specific heats.
    Output: float, energy in J (0 if p_kpa <= pa_kpa).
    """
    if p_kpa <= pa_kpa:
        return 0.0
    ratio = (pa_kpa / p_kpa) ** ((k - 1.0) / k) if pa_kpa > 0.0 else 0.0
    return p_kpa * 1e3 * v_m3 / (k - 1.0) * (1.0 - ratio)


def radiator_temp_k(q_w: float, area: float, eps: float, t_sink_k: float) -> float:
    """Temperature of a radiator that rejects q_w to a radiative sink.

    Inputs: q_w (float) W; area (float) m^2; eps (float); t_sink_k (float) K.
    Output: float, temperature in K.
    """
    return (t_sink_k**4 + q_w / (eps * SIGMA * area)) ** 0.25


def linked_radiator_temp_k(g_link: float, t_body_k: float, area: float, eps: float,
                           t_sink_k: float) -> float:
    """Radiator temperature when fed only through a fixed conductance (bisection).

    Inputs: g_link (float) W/K; t_body_k (float) K; area (float) m^2; eps (float);
    t_sink_k (float) K.
    Output: float, temperature in K.
    """
    lo, hi = t_sink_k, t_body_k
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        net = g_link * (t_body_k - mid) - eps * SIGMA * area * (mid**4 - t_sink_k**4)
        if net > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    """Print all check blocks. Inputs: none. Output: None (prints to stdout)."""
    print("1. Saturation pressure (kPa): notes value -> reviewer value")
    for t_c, noted in ((55.0, "16"), (100.0, "100 (99.8 fit)"), (125.0, "220 to 232")):
        print(f"   water {t_c:5.1f} C: {noted:>15s} -> {p_sat_water_kpa(t_c):8.2f}")
    for t_c, noted in ((55.0, "2310"), (125.0, "9900")):
        print(f"   ammonia {t_c:5.1f} C: {noted:>13s} -> {p_sat_ammonia_kpa(t_c):8.0f}")
    for p_lim, label in ((103.0, "15 psia"), (152.0, "1.5 atm"), (304.0, "3 atm"),
                         (690.0, "100 psia")):
        print(f"   water reaches {p_lim:5.0f} kPa ({label}) at {t_sat_water_c(p_lim):6.1f} C")
    print("   water at hot bounds found in the other notes:")
    for t_c, label in ((70.0, "black anodize E4 hottest"), (102.0, "low-e a 0.10 E5 hottest"),
                       (124.0, "low-e a 0.10 E4 hottest"), (150.0, "vendor practical limit"),
                       (212.0, "low-e a 0.30 E5 hottest"), (242.0, "low-e a 0.30 E4 hottest")):
        p = p_sat_water_kpa(t_c)
        print(f"     {t_c:5.0f} C ({label:26s}): {p:7.0f} kPa = {p / ATM:5.2f} atm")

    print("\n2. Stored energy (J) at 125 C water, k = 1.3")
    p125 = p_sat_water_kpa(125.0)
    cores = (("6 mm OD, 3.5 mm core", 0.0035), ("8 mm OD, 5.0 mm core", 0.0050),
             ("6 mm OD, no wick, 5.2 mm bore", 0.0052), ("8 mm OD, no wick, 7.0 mm bore", 0.0070))
    for label, d_v in cores:
        for length in (0.1, 0.3):
            vol = math.pi / 4.0 * d_v**2 * length
            e_atm = stored_energy_j(p125, vol, ATM)
            e_vac = stored_energy_j(p125, vol, 0.0)
            print(f"   {label:30s} L {length:.1f} m: V {vol * 1e6:5.2f} cm^3, "
                  f"to 1 atm {e_atm:5.2f}, to vacuum {e_vac:5.2f}")
    vol_vc = 0.090 * 0.070 * 0.0015
    print(f"   vapor chamber 9.45 cm^3: to 1 atm {stored_energy_j(p125, vol_vc, ATM):5.2f}, "
          f"to vacuum {stored_energy_j(p125, vol_vc, 0.0):5.2f}")
    print(f"   water at 100 C to vacuum, 6 mm x 0.3 m: "
          f"{stored_energy_j(p_sat_water_kpa(100.0), math.pi / 4 * 0.0035**2 * 0.3, 0.0):5.2f}"
          " (checked script returns 0)")
    cp_l = 4200.0
    for t0_c, label in ((100.0, "to 1 atm"), (0.01, "to vacuum (triple point)")):
        t1, t0 = 398.15, t0_c + 273.15
        w = cp_l * ((t1 - t0) - t0 * math.log(t1 / t0))
        print(f"   flashing liquid bound from 125 C {label:24s}: {w / 1e3:6.1f} J per gram")

    print("\n3. Fluid inventory from wick pore volume (porosity 0.5, checked geometry)")
    geoms = ((0.006, 0.0004, 0.0006), (0.008, 0.0005, 0.0008))
    for od, wall, wick in geoms:
        r_w = od / 2.0 - wall
        r_v = r_w - wick
        a_wick = math.pi * (r_w**2 - r_v**2)
        for length in (0.1, 0.2, 0.3):
            grams = a_wick * length * 0.5 * 1e6
            print(f"   OD {od * 1e3:.0f} mm, L {length:.1f} m: {grams:5.2f} g")
    print(f"   vapor chamber 90 x 70 mm, 0.5 mm wick: {0.09 * 0.07 * 0.0005 * 0.5 * 1e6:5.2f} g")

    print("\n4. Frozen (off) conductance per pipe, W/K: wall only and wall + wick")
    for k_cu, k_label in ((390.0, "OFHC 390"), (340.0, "phosphorus-deoxidized 340")):
        for od, wall, wick, length in ((0.006, 0.0004, 0.0006, 0.2), (0.008, 0.0005, 0.0008, 0.2),
                                       (0.006, 0.0004, 0.0006, 0.3), (0.006, 0.0003, 0.0006, 0.3),
                                       (0.008, 0.0005, 0.0008, 0.1)):
            r_o = od / 2.0
            r_w = r_o - wall
            r_v = r_w - wick
            g_wall = k_cu * math.pi * (r_o**2 - r_w**2) / length
            g_wick = 60.0 * math.pi * (r_w**2 - r_v**2) / length
            print(f"   {k_label:26s} OD {od * 1e3:.0f} wall {wall * 1e3:.1f} mm L {length:.1f} m: "
                  f"{g_wall:.4f} / {g_wall + g_wick:.4f}")

    print("\n5. On conductance, W/K")
    for label, r_pipe, r_if in (("notes good", 0.10, 0.05), ("notes nominal", 0.20, 0.25),
                                ("notes poor", 0.40, 0.60)):
        print(f"   {label:34s}: {1.0 / (r_pipe + 2.0 * r_if):5.2f}")
    for label, r_pipe, g_end in (("strap-type bolted ends, high (3.0)", 0.10, 3.0),
                                 ("strap-type bolted ends, nom (0.8)", 0.20, 0.8),
                                 ("strap-type bolted ends, low (0.3)", 0.40, 0.3)):
        print(f"   {label:34s}: {1.0 / (r_pipe + 2.0 / g_end):5.2f}")
    print("   row B with the notes' own section 4 values (script section 5 used 0.8/1.4/4.0):")
    for g_hp in (0.625, 1.429, 5.0):
        print(f"     G {g_hp:5.2f}: ratio to strap {g_hp / 0.133:5.1f}, "
              f"dT for 12 W {12.0 / (0.68 + g_hp):4.1f} K")
    print("   row B with strap-type ends:")
    for g_hp in (0.142, 0.370, 1.304):
        print(f"     G {g_hp:5.2f}: ratio to strap {g_hp / 0.133:5.1f}, "
              f"dT for 12 W {12.0 / (0.68 + g_hp):4.1f} K")

    print("\n6. Radiator on a switch at -60 C, eps 0.9")
    t_k = 213.15
    for area in (0.03, 0.06, 0.10):
        g_rad = 4.0 * SIGMA * 0.9 * t_k**3 * area
        g_bolt = 1.0 / (1.0 / g_rad + 1.0)
        row = f"   A {area:.2f} m^2: G_rad {g_rad:.3f}, bolted {g_bolt:.3f};"
        for g_link in (0.03, 0.07, 0.15):
            g_eff = 1.0 / (1.0 / g_rad + 1.0 / g_link)
            row += f" link {g_link:.2f}: {g_eff:.3f} (x{g_bolt / g_eff:.1f});"
        print(row)
    print("   link examples: 2 x 0.011 = 0.022; 2 x 0.016 = 0.033; 4 x 0.028 = 0.110 W/K;")
    print("   add isolators (4 Ti M4 standoffs 0.04 to 0.08; 4 G10 about 0.01) and gap radiation")
    for e1 in (0.05, 0.10, 0.80):
        e_eff = 1.0 / (2.0 / e1 - 1.0)
        print(f"     gap radiation, both faces eps {e1:.2f}, 0.06 m^2: "
              f"{4.0 * SIGMA * e_eff * t_k**3 * 0.06:.4f} W/K")
    g_body = 0.207
    for g_eff, label in ((0.106, "bolted"), (0.024, "frozen pipes")):
        t_b = (g_body * -78.0 + g_eff * -100.0) / (g_body + g_eff)
        print(f"   unpowered body, own sink -78 C, radiator sink -100 C, {label:12s}: {t_b:6.1f} C")
    for t_b in (-20.0, -10.0, 0.0):
        print(f"   heated body at {t_b:5.1f} C, radiator sink -80 C: leak saved "
              f"{(0.106 - 0.024) * (t_b + 80.0):4.1f} W")

    print("\n7. Latch check: white radiator 0.06 m^2 (eps 0.91), body at +40 C")
    area, eps = 0.06, 0.91
    for t_sink in (-90.0, -60.0, -20.0):
        ts_k = t_sink + 273.15
        t_off = linked_radiator_temp_k(0.03, 313.15, area, eps, ts_k) - 273.15
        t_on = radiator_temp_k(20.0, area, eps, ts_k) - 273.15
        q0 = eps * SIGMA * area * (273.15**4 - ts_k**4)
        q20 = eps * SIGMA * area * (293.15**4 - ts_k**4)
        print(f"   sink {t_sink:5.0f} C: off state (0.03 W/K) {t_off:6.1f} C; on state with 20 W "
              f"{t_on:5.1f} C; power to hold 0 C {q0:4.1f} W, +20 C {q20:4.1f} W")
    c_rad = 0.06 * 0.002 * 2700.0 * 896.0
    print(f"   radiator 2 mm Al: {c_rad:.0f} J/K; warm-up -40 to 0 C needs "
          f"{c_rad * 40 / 1e3:.1f} kJ; latent supply of 2 pipes x 0.87 g: "
          f"{2 * 0.87e-3 * 2.83e6 / 1e3:.1f} kJ")

    print("\n8. Vapor-limited transport of a 6 mm pipe (3.5 mm core, L_eff 0.15 m), W")
    r_v = 0.00175
    a_v = math.pi * r_v**2
    for t_c in (0.5, 5.0, 10.0, 20.0, 50.0):
        t_kk = t_c + 273.15
        p_v = p_sat_water_kpa(t_c) * 1e3
        rho_v = p_v * M_H2O / (R_GAS * t_kk)
        h_fg = 2.501e6 - 2.36e3 * t_c
        mu_v = 9.0e-6 + 0.035e-6 * t_c
        q_sonic = 0.474 * a_v * h_fg * math.sqrt(rho_v * p_v)
        q_visc = a_v * r_v**2 * h_fg * rho_v * p_v / (16.0 * mu_v * 0.15)
        mu_l = 2.414e-5 * 10.0 ** (247.8 / (t_kk - 140.0))
        sigma_l = 0.0757 - 1.65e-4 * t_c
        merit = 1000.0 * sigma_l * h_fg / mu_l
        print(f"   {t_c:4.1f} C: p_v {p_v:7.0f} Pa, sonic {q_sonic:6.0f}, viscous {q_visc:6.0f}, "
              f"liquid merit number {merit / 1e11:4.2f}e11 W/m^2")

    print("\n9. Ice migration by sublimation along a frozen pipe (free-molecular, 3.5 mm core)")
    for t_hot, t_cold, length in ((-50.0, -60.0, 0.2), (-70.0, -80.0, 0.2), (-10.0, -20.0, 0.2)):
        t_mean_k = 0.5 * (t_hot + t_cold) + 273.15
        v_bar = math.sqrt(8.0 * R_GAS * t_mean_k / (math.pi * M_H2O))
        cond = math.pi / 12.0 * v_bar * 0.0035**3 / length
        dp = p_ice_pa(t_hot) - p_ice_pa(t_cold)
        m_dot = cond * dp * M_H2O / (R_GAS * t_mean_k)
        print(f"   {t_hot:5.0f} to {t_cold:5.0f} C: dp {dp:8.3f} Pa, "
              f"{m_dot * 86400 * 14 * 1e3:9.3f} g in 14 days (lower bound; viscous flow adds)")

    print("\n10. Tube strength and vapor chamber load")
    for od, wall in ((0.006, 0.0004), (0.008, 0.0005)):
        p_burst = 2.0 * 210e6 * wall / (od - wall)
        p_yield = 2.0 * 60e6 * wall / (od - wall)
        print(f"   OD {od * 1e3:.0f} mm wall {wall * 1e3:.1f} mm annealed Cu (ASSUMED 60/210 MPa): "
              f"yield {p_yield / 1e6:4.1f} MPa, burst {p_burst / 1e6:4.1f} MPa, "
              f"burst / MDP(125 C) = {p_burst / (p125 * 1e3):4.0f}")
    for t_c in (55.0, 100.0, 125.0):
        print(f"   vapor chamber 90 x 70 mm in vacuum at {t_c:5.1f} C: separating force "
              f"{p_sat_water_kpa(t_c) * 1e3 * 0.09 * 0.07:6.0f} N")

    print("\n11. Cycle count")
    for days, period in ((180.0, 92.8), (182.6, 92.8), (180.0, 92.56)):
        print(f"   {days:5.1f} d at {period:5.2f} min: {days * 1440.0 / period:6.0f} orbits")
    print("   published powered cycles (TFAWS 2023): acceptance > 10 + qualification > 450")


if __name__ == "__main__":
    main()
