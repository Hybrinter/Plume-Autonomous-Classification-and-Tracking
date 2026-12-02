"""Independent check of the orbital heating scoping notes (numpy only, throwaway).

Run from the repository root:
    uv run python thermal_multi_node_sim/research/scoping/check_orbital_heating.py

Deliberately uses a different formulation from orbital_heating_scoping.py:
- View factors and albedo are integrated over SOLID ANGLE at the plate (rays from the plate
  to the Earth disc), not over a surface-cap grid.
- The orbit is built in an inertial frame (orbit in the x-y plane, orbit normal +z, Sun at
  elevation beta above the plane). ISS body axes are built from r and v
  (+X = v_hat, +Z = -r_hat, +Y = Z x X) and the faces are named from the body axes
  (starboard = +Y, port = -Y), so the port/starboard sign is not taken from the notes.
All SI. Fluxes W/m^2. Temperatures printed in deg C.
"""

import numpy as np

SIGMA = 5.670374419e-8
MU = 3.986004418e14
R_E = 6378.14e3
R_TOA = R_E + 30.0e3
K0 = 273.15


def disc_rays(r_sat, r_src, n_eta=500, n_psi=720):
    """Rays from the satellite into the Earth disc, local basis (zenith, ram, orbit normal).

    Returns unit directions d (N, 3), solid angles dw (N,), and the unit surface normal of
    the sphere point each ray hits (N, 3), also in the local basis.
    """
    rho = np.arcsin(r_src / r_sat)
    eta = (np.arange(n_eta) + 0.5) * rho / n_eta
    psi = (np.arange(n_psi) + 0.5) * 2.0 * np.pi / n_psi
    e, p = np.meshgrid(eta, psi, indexing="ij")
    e, p = e.ravel(), p.ravel()
    d = np.stack([-np.cos(e), np.sin(e) * np.cos(p), np.sin(e) * np.sin(p)], axis=1)
    dw = np.sin(e) * (rho / n_eta) * (2.0 * np.pi / n_psi)
    t = r_sat * np.cos(e) - np.sqrt(np.clip(r_src**2 - (r_sat * np.sin(e)) ** 2, 0.0, None))
    pt = np.array([r_sat, 0.0, 0.0]) + t[:, None] * d
    return d, dw, pt / r_src


def inertial_orbit(beta_deg, h, n_u=1440):
    """Orbit samples: local-basis Sun vector, lit flag, body axes check terms."""
    b = np.radians(beta_deg)
    u = (np.arange(n_u) + 0.5) * 2.0 * np.pi / n_u  # angle from orbit noon
    s = np.array([np.cos(b), 0.0, np.sin(b)])  # inertial Sun; beta > 0 = toward +h
    r_hat = np.stack([np.cos(u), np.sin(u), np.zeros_like(u)], axis=1)
    v_hat = np.stack([-np.sin(u), np.cos(u), np.zeros_like(u)], axis=1)
    h_hat = np.cross(r_hat, v_hat)  # r x v
    x_b, z_b = v_hat, -r_hat  # ISS body +X forward, +Z nadir (+XVV)
    y_b = np.cross(z_b, x_b)  # +Y starboard
    faces = {"ram": x_b, "wake": -x_b, "stbd": y_b, "port": -y_b, "nadir": z_b,
             "zenith": -z_b}
    along = r_hat @ s
    perp = (R_E + h) * np.sqrt(np.clip(1.0 - along**2, 0.0, None))
    lit = ~((along < 0.0) & (perp < R_E))
    s_loc = np.stack([r_hat @ s, v_hat @ s, h_hat @ s], axis=1)
    cos_face = {f: np.einsum("ij,j->i", n, s) for f, n in faces.items()}
    return u, s_loc, lit, cos_face, float((y_b @ s).mean())


LOCAL = {"ram": np.array([0.0, 1.0, 0.0]), "wake": np.array([0.0, -1.0, 0.0]),
         "port": np.array([0.0, 0.0, 1.0]), "stbd": np.array([0.0, 0.0, -1.0]),
         "nadir": np.array([-1.0, 0.0, 0.0]), "zenith": np.array([1.0, 0.0, 0.0])}


def sza_corr(z):
    z = np.clip(z, 0.0, 90.0)
    return 4.9115e-9 * z**4 + 6.0372e-8 * z**3 - 2.1793e-5 * z**2 + 1.3798e-3 * z


def t_c(q_abs, eps):
    return (q_abs / (eps * SIGMA)) ** 0.25 - K0


def main():
    h = 410.0e3
    r_sat = R_E + h

    print("== 1. View factors (solid-angle integration vs my closed form) ==")
    for label, r_src in (("R_E+30km", R_TOA), ("R_E", R_E)):
        d, dw, _ = disc_rays(r_sat, r_src)
        hh = r_sat / r_src
        x = np.sqrt(hh**2 - 1.0)
        f_nad_cf = 1.0 / hh**2
        f_side_cf = (np.arctan(1.0 / x) - x / hh**2) / np.pi
        num = {f: float((np.clip(d @ n, 0.0, None) * dw).sum() / np.pi)
               for f, n in LOCAL.items()}
        print(f"  {label}: nadir num {num['nadir']:.4f} cf {f_nad_cf:.4f} | side num "
              f"{num['port']:.4f} (ram {num['ram']:.4f}) cf {f_side_cf:.4f} | zenith "
              f"{num['zenith']:.4f} | rho {np.degrees(np.arcsin(1/hh)):.2f} deg")

    print("== 2. Eclipse (cylindrical umbra, R_E), sampled orbit vs closed form ==")
    for hk in (400.0e3, 410.0e3, 420.0e3):
        rr = R_E + hk
        per = 2.0 * np.pi * np.sqrt(rr**3 / MU)
        row = []
        for b in (0, 30, 60, 70, 75):
            _, _, lit, _, _ = inertial_orbit(b, hk, n_u=200000)
            arg = np.sqrt(hk * (hk + 2 * R_E)) / (rr * np.cos(np.radians(b)))
            f_cf = np.arccos(arg) / np.pi if arg < 1 else 0.0
            row.append(f"b{b}: {(1 - lit.mean()) * per / 60:.2f} ({f_cf * per / 60:.2f})")
        print(f"  h {hk/1e3:.0f} km, P {per/60:.2f} min, full sun above "
              f"{np.degrees(np.arcsin(R_E / rr)):.2f} deg | min: " + "  ".join(row))

    print("== 3/4. Direct solar orbit average per unit S, faces named from BODY axes ==")
    for b in (0, 30, 60, 75, -75):
        _, _, lit, cf, ys = inertial_orbit(b, h)
        row = "  ".join(f"{f} {(np.clip(c, 0, None) * lit).mean():.4f}" for f, c in cf.items())
        print(f"  beta {b:+d}: {row} | mean(s . +Y_starboard) = {ys:+.4f}")

    print("== 5. Albedo, unit S and unit albedo: exact (solid angle) vs F*cos(SZA_subsat) ==")
    d, dw, npt = disc_rays(r_sat, R_TOA, n_eta=240, n_psi=360)
    fvf = {f: float((np.clip(d @ n, 0.0, None) * dw).sum() / np.pi) for f, n in LOCAL.items()}
    exact_avg = {}
    for b in (0, 60, 75):
        u, s_loc, lit, _, _ = inertial_orbit(b, h, n_u=720)
        lam = np.clip(npt.astype(np.float32) @ s_loc.T.astype(np.float32), 0.0, None)
        cos_sza = s_loc[:, 0]
        sza = np.degrees(np.arccos(np.clip(cos_sza, -1, 1)))
        for f in ("nadir", "ram", "wake", "port", "stbd"):
            w = (np.clip(d @ LOCAL[f], 0.0, None) * dw / np.pi).astype(np.float32)
            ex = w @ lam
            ap = fvf[f] * np.clip(cos_sza, 0.0, None)
            exact_avg[(f, b)] = ex.mean()
            tail = ex[sza > 90.0].sum() / ex.sum()
            k = int(np.argmax(np.abs(ex - ap)))
            i90 = int(np.argmin(np.abs(sza - 90.0)))
            print(f"  b{b:2d} {f:5s}: avg exact {ex.mean():.4f} rule {ap.mean():.4f} "
                  f"({100*(ap.mean()/ex.mean()-1):+.1f}%) | noon ratio exact/rule "
                  f"{ex[np.argmin(sza)]/max(ap[np.argmin(sza)],1e-9):.3f} | max abs err "
                  f"{np.abs(ex-ap).max():.4f} at SZA {sza[k]:.0f} | exact at SZA 90 "
                  f"{ex[i90]:.4f} | share of energy at SZA>90 {100*tail:.1f}%")
    print(f"  side/nadir orbit-average ratio at beta 0: "
          f"{exact_avg[('port', 0)]/exact_avg[('nadir', 0)]:.3f} (F ratio "
          f"{fvf['port']/fvf['nadir']:.3f})")

    print("== 6. SZA-correction polynomial vs quoted Table 4.2.1-1 (cos-weighted mean) ==")
    row = []
    for b in range(0, 91, 10):
        uu = np.linspace(-np.pi / 2, np.pi / 2, 20001)
        cz = np.cos(np.radians(b)) * np.cos(uu)
        z = np.degrees(np.arccos(np.clip(cz, 0, 1)))
        wgt = np.clip(cz, 1e-12, None)
        row.append(f"{b}:{(sza_corr(z) * wgt).sum() / wgt.sum():.3f}")
    print("  " + "  ".join(row))

    print("== 7. Hand recomputation with my own fluxes (h 410 km, +XVV) ==")
    cold = [("minAlb", 0.16, 239.0), ("comb", 0.19, 218.0), ("minOLR", 0.30, 200.0)]
    hot = [("maxAlb", 0.31, 204.0), ("comb", 0.26, 257.0), ("maxOLR", 0.22, 274.0)]
    areas = {"ram": 0.0225, "wake": 0.0225, "port": 0.030, "stbd": 0.030, "nadir": 0.030,
             "zenith": 0.030}

    def face_avgs(b):
        u, s_loc, lit, cf, _ = inertial_orbit(b, h, n_u=720)
        lam = np.clip(npt.astype(np.float32) @ s_loc.T.astype(np.float32), 0.0, None)
        c = sza_corr(np.degrees(np.arccos(np.clip(s_loc[:, 0], -1, 1))))
        res = {}
        for f in LOCAL:
            w = (np.clip(d @ LOCAL[f], 0.0, None) * dw / np.pi).astype(np.float32)
            ex = w @ lam
            res[f] = ((np.clip(cf[f], 0, None) * lit).mean(), ex.mean(), (ex * c).mean(),
                      fvf[f])
        return res

    def q_abs(v, al, ep, s_const, a0, olr):
        return al * s_const * (v[0] + a0 * v[1] + v[2]) + ep * olr * v[3]

    fa0, fa75m = face_avgs(0), face_avgs(-75)
    for name, al, ep in (("AZ-93", 0.15, 0.91), ("AgFEP", 0.085, 0.80)):
        for f, b, fa in (("port", 0, fa0), ("ram", 0, fa0), ("nadir", 0, fa0),
                         ("zenith", -75, fa75m), ("stbd", -75, fa75m)):
            qc = min(q_abs(fa[f], al, ep, 1322.0, a, o) for _, a, o in cold)
            qh = max(q_abs(fa[f], al, ep, 1414.0, a, o) for _, a, o in hot)
            print(f"  {name} {f:6s} beta {b:+3d}: sink hot {t_c(qh, ep):6.1f} cold "
                  f"{t_c(qc, ep):6.1f} C [abs {qh:.0f}/{qc:.0f}]")
        # single node, on-facility attitude, tray (nadir) face adiabatic
        e5 = ["ram", "wake", "port", "stbd", "zenith"]
        t5 = min(t_c(sum(areas[f] * q_abs(fa0[f], al, ep, 1322.0, a, o) for f in e5)
                     / sum(areas[f] for f in e5), ep) for _, a, o in cold)
        e4 = ["ram", "wake", "port", "zenith"]  # sunlit starboard face blocked at beta -75
        t4 = min(t_c(sum(areas[f] * q_abs(fa75m[f], al, ep, 1322.0, a, o) for f in e4)
                     / sum(areas[f] for f in e4), ep) for _, a, o in cold)
        print(f"  {name} single node: E5 (+XVV, beta 0) {t5:.1f} C; E4 (+XVV, beta -75, "
              f"stbd blocked) {t4:.1f} C")

    print("== 7b. Sensitivity of the AZ-93 E5 cold bound (-78 C) to left-out couplings ==")
    al, ep = 0.15, 0.91
    e5 = ["ram", "wake", "port", "stbd", "zenith"]
    a_e5 = sum(areas[f] for f in e5)
    q5 = sum(areas[f] * q_abs(fa0[f], al, ep, 1322.0, 0.30, 200.0) for f in e5)

    def solve(extra_g, t_ext_c, extra_area=0.0, t_surr_c=-273.15, vf_surr=0.0):
        """Single node with a linear link to t_ext and a grey view to surroundings."""
        lo, hi = 50.0, 400.0
        for _ in range(80):
            t = 0.5 * (lo + hi)
            net = (q5 + extra_g * (t_ext_c + K0 - t)
                   + ep * SIGMA * a_e5 * vf_surr * ((t_surr_c + K0) ** 4)
                   - ep * SIGMA * a_e5 * t**4)
            lo, hi = (t, hi) if net > 0 else (lo, t)
        return t - K0

    print(f"  baseline {solve(0.0, 0.0):.1f} C; radiative conductance 4 eps sigma T^3 A = "
          f"{4*ep*SIGMA*195.0**3*a_e5:.3f} W/K")
    for g in (0.05, 0.2, 1.0):
        print(f"  link {g:.2f} W/K to tray at -40 C: {solve(g, -40.0):.1f} C; at 0 C: "
              f"{solve(g, 0.0):.1f} C; at -100 C: {solve(g, -100.0):.1f} C")
    for vf in (0.1, 0.3):
        print(f"  {int(vf*100)} percent of the sky replaced by -40 C black structure (added "
              f"IR only, Sun/Earth loads kept): {solve(0.0, 0.0, vf_surr=vf, t_surr_c=-40.0):.1f}"
              f" C; by 0 C structure: {solve(0.0, 0.0, vf_surr=vf, t_surr_c=0.0):.1f} C")
    a2, e2 = 0.13, 0.93
    q5b = sum(areas[f] * q_abs(fa0[f], a2, e2, 1322.0, 0.30, 200.0) for f in e5)
    print(f"  AZ-93 at tolerance corner alpha 0.13 / eps 0.93: {t_c(q5b / a_e5, e2):.1f} C")
    roll = np.radians(5.0)
    extra = 1322.0 * np.sin(roll) / np.pi  # orbit-avg direct Sun on a side face rolled 5 deg
    print(f"  5 deg roll at beta 0 adds about {extra:.0f} W/m^2 orbit-average direct Sun to "
          f"one kickplate (before eclipse cut)")


if __name__ == "__main__":
    main()
