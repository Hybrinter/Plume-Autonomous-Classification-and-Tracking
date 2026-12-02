"""Scoping calculation: environmental heat load on the faces of an LVLH box at ISS altitude.

Standalone throwaway script (numpy only). Run from the repository root:
    uv run python thermal_multi_node_sim/research/scoping/orbital_heating_scoping.py

What it does (all SI, fluxes in W/m^2, temperatures printed in deg C):
1. Builds the Earth cap seen from a circular orbit as a grid of surface points on the
   "top of atmosphere" sphere (R_E + 30 km, per NASA/TM-2001-211221 section 3.4.1).
2. For each face normal, computes the differential view factor of every grid point, so the
   Earth IR incident flux = OLR * F and the albedo incident flux is the Lambertian sum of
   a * S * cos(local solar zenith) over the sunlit part of the visible cap.
3. Checks the numeric plate-to-Earth view factor against the closed form (tilted plate to
   sphere).
4. Direct solar flux = S * max(0, n.s) outside the cylindrical umbra.
5. Albedo SZA correction (TM-2001-211221 section 4.2.1): a(SZA) = a0 + c(SZA), applied with
   the sub-satellite SZA, c held at c(90 deg) beyond 90 deg (ASSUMED).
6. Orbit averages per face and beta; sink temperatures per coating; envelope over the
   TM-2001-211221 medium-inclination 90-minute albedo/OLR pairs.
7. Off-facility single-node bounding of the unpowered box over sampled attitudes.

Writes full tables to orbital_heating_tables.txt next to this script; prints a short summary.
"""

import itertools
import os

import numpy as np

SIGMA = 5.670374419e-8  # W/m^2/K^4
MU = 3.986004418e14  # m^3/s^2
R_E = 6378.14e3  # m, equatorial (TM-2001-211221)
R_SRC = R_E + 30.0e3  # m, top-of-atmosphere source sphere for albedo and OLR
H_NOM = 410.0e3  # m, mid of 400 to 420 km
K0 = 273.15

# TM-2001-211221 Table 4.2.3-2, medium inclination (30 to 60 deg), albedo at SZA = 0.
# (averaging time) -> list of (name, albedo, OLR) for cold and hot.
PAIRS = {
    "90min": {
        "cold": [("minAlb", 0.16, 239.0), ("comb", 0.19, 218.0), ("minOLR", 0.30, 200.0)],
        "hot": [("maxAlb", 0.31, 204.0), ("comb", 0.26, 257.0), ("maxOLR", 0.22, 274.0)],
    },
    "6hr": {
        "cold": [("minAlb", 0.18, 238.0), ("comb", 0.19, 221.0), ("minOLR", 0.31, 207.0)],
        "hot": [("maxAlb", 0.31, 212.0), ("comb", 0.24, 248.0), ("maxOLR", 0.21, 249.0)],
    },
}
S_HOT, S_COLD = 1414.0, 1322.0

COATINGS = [  # name, alpha, eps, tag
    ("AZ-93", 0.15, 0.91, "SNIPPET nominal"),
    ("AgFEP", 0.085, 0.80, "alpha VERIFIED-abstract, eps ASSUMED mid of 0.75-0.85"),
    ("ClearAnod", 0.35, 0.80, "ASSUMED placeholder"),
    ("BlackAnod", 0.88, 0.85, "ASSUMED placeholder"),
    ("LowE_a0.10", 0.10, 0.05, "ASSUMED low-e finish"),
    ("LowE_a0.30", 0.30, 0.05, "ASSUMED low-e finish"),
]

BETAS = [-75, -60, -30, 0, 30, 60, 75]

# LVLH rotating basis used here: e_r = zenith, e_v = velocity (ram), e_h = orbit normal.
# +XVV: payload port face -> +h, starboard -> -h (ISS +Y = starboard = -h).
FACES = {
    "ram": np.array([0.0, 1.0, 0.0]),
    "wake": np.array([0.0, -1.0, 0.0]),
    "port": np.array([0.0, 0.0, 1.0]),
    "stbd": np.array([0.0, 0.0, -1.0]),
    "nadir": np.array([-1.0, 0.0, 0.0]),
    "zenith": np.array([1.0, 0.0, 0.0]),
}
# Face areas (m^2) from the 0.200 (ram-wake) x 0.150 (port-stbd) x 0.150 (nadir-zenith) envelope.
AREAS = {"ram": 0.0225, "wake": 0.0225, "port": 0.030, "stbd": 0.030, "nadir": 0.030,
         "zenith": 0.030}

N_U = 360  # orbit samples


def earth_grid(h, n_phi=200, n_psi=240):
    """Return surface points (unit normals), satellite-to-point vectors and areas."""
    r_sat = R_E + h
    phi_max = np.arccos(R_SRC / r_sat)
    phi = (np.arange(n_phi) + 0.5) * phi_max / n_phi
    psi = (np.arange(n_psi) + 0.5) * 2 * np.pi / n_psi
    P, S = np.meshgrid(phi, psi, indexing="ij")
    P, S = P.ravel(), S.ravel()
    n_pt = np.stack([np.cos(P), np.sin(P) * np.cos(S), np.sin(P) * np.sin(S)], axis=1)
    d = R_SRC * n_pt - np.array([r_sat, 0.0, 0.0])
    dist = np.linalg.norm(d, axis=1)
    dA = R_SRC**2 * np.sin(P) * (phi_max / n_phi) * (2 * np.pi / n_psi)
    cos_src = np.einsum("ij,ij->i", n_pt, -d) / dist
    return n_pt, d / dist[:, None], dist, dA, np.clip(cos_src, 0.0, None)


def weights(normal, grid):
    """Differential view factor of each Earth grid point to a plate with this normal."""
    n_pt, dhat, dist, dA, cos_src = grid
    cos_pl = np.clip(dhat @ normal, 0.0, None)
    return cos_src * cos_pl * dA / (np.pi * dist**2)


def vf_closed_form(gamma, h):
    """Plate-to-sphere view factor; gamma = angle between plate normal and nadir (rad)."""
    H = (R_E + h) / R_SRC
    rho = np.arcsin(1.0 / H)
    if gamma <= np.pi / 2 - rho:
        return np.cos(gamma) / H**2
    if gamma >= np.pi / 2 + rho:
        return 0.0
    x = np.sqrt(H**2 - 1.0)
    return (0.5 - np.arcsin(x / (H * np.sin(gamma))) / np.pi
            + (np.cos(gamma) * np.arccos(-x / np.tan(gamma))
               - x * np.sqrt(1.0 - H**2 * np.cos(gamma) ** 2)) / (np.pi * H**2))


def sun_vec(u, beta):
    """Sun unit vector in (zenith, ram, orbit-normal); u = orbit angle from orbit noon."""
    cb, sb = np.cos(beta), np.sin(beta)
    return np.stack([cb * np.cos(u), -cb * np.sin(u), sb * np.ones_like(u)], axis=-1)


def sunlit(u, beta, h):
    """True where the satellite is outside the cylindrical umbra of the solid Earth."""
    c = np.cos(beta) * np.cos(u)
    perp = (R_E + h) * np.sqrt(np.clip(1.0 - c**2, 0.0, None))
    return ~((c < 0.0) & (perp < R_E))


def sza_corr(sza_deg):
    """TM-2001-211221 albedo SZA correction term; held constant beyond 90 deg."""
    z = np.clip(sza_deg, 0.0, 90.0)
    return 4.9115e-9 * z**4 + 6.0372e-8 * z**3 - 2.1793e-5 * z**2 + 1.3798e-3 * z


def orbit_geometry(beta_deg, h, grid, wdict=None):
    """Per-orbit-sample sun vector, sunlit flag, SZA correction, and albedo terms.

    lam(pt, u) = cos of the local solar zenith angle (0 on the night side). If wdict is
    given, returns per-face series sum_pt w * lam (unit albedo flux); else the orbit mean of
    lam and of lam * c(u) per point (for the linear orbit-average shortcut).
    """
    b = np.radians(beta_deg)
    u = (np.arange(N_U) + 0.5) * 2 * np.pi / N_U
    s = sun_vec(u, b)
    lit = sunlit(u, b, h)
    sza = np.degrees(np.arccos(np.clip(s[:, 0], -1, 1)))
    c = sza_corr(sza)
    lam = np.clip(grid[0].astype(np.float32) @ s.T.astype(np.float32), 0.0, None)
    if wdict is None:
        return u, s, lit, c, (lam.mean(axis=1), (lam * c[None, :]).mean(axis=1))
    return u, s, lit, c, {f: w.astype(np.float32) @ lam for f, w in wdict.items()}


def face_fluxes(normal, w, geo, S, a0, olr, corr=True, face=None):
    """Time series of incident solar, albedo and IR flux on one face (W/m^2)."""
    u, s, lit, c, alb_unit = geo
    sol = S * np.clip(s @ normal, 0.0, None) * lit
    a_u = a0 + (c if corr else 0.0)
    alb = S * a_u * alb_unit[face]
    ir = olr * w.sum() * np.ones_like(u)
    return sol, alb, ir


def t_c(q_abs, eps):
    return (q_abs / (eps * SIGMA)) ** 0.25 - K0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = open(os.path.join(here, "orbital_heating_tables.txt"), "w", encoding="ascii")

    def emit(line=""):
        out.write(line + "\n")

    grid = earth_grid(H_NOM)
    W = {f: weights(n, grid) for f, n in FACES.items()}

    # 1. View factor check
    emit("## View factors plate-to-Earth (source sphere R_E+30 km)")
    emit("| h km | gamma deg | numeric | closed form |")
    for h in (400e3, 420e3):
        g = earth_grid(h)
        for gam in (0, 45, 60, 90, 100, 110):
            n = np.array([-np.cos(np.radians(gam)), np.sin(np.radians(gam)), 0.0])
            emit(f"| {h/1e3:.0f} | {gam} | {weights(n, g).sum():.4f} | "
                 f"{vf_closed_form(np.radians(gam), h):.4f} |")
    F_side = W["port"].sum()
    print(f"VF nadir {W['nadir'].sum():.4f} side {F_side:.4f} zenith {W['zenith'].sum():.4f}"
          f" (closed form {vf_closed_form(0, H_NOM):.4f} / {vf_closed_form(np.pi/2, H_NOM):.4f})")

    # 2. Eclipse
    r = R_E + H_NOM
    period = 2 * np.pi * np.sqrt(r**3 / MU)
    emit("\n## Eclipse (cylindrical umbra, R_E = 6378.14 km)")
    emit(f"period at {H_NOM/1e3:.0f} km = {period:.0f} s = {period/60:.2f} min")
    emit("| beta deg | ecl frac 400 km | ecl min 400 km | ecl frac 420 km | ecl min 420 km |")
    for b in [0, 15, 30, 45, 60, 65, 70, 75]:
        row = [f"| {b}"]
        for h in (400e3, 420e3):
            rr = R_E + h
            p = 2 * np.pi * np.sqrt(rr**3 / MU)
            arg = np.sqrt(h * (h + 2 * R_E)) / (rr * np.cos(np.radians(b)))
            f = np.arccos(arg) / np.pi if arg < 1 else 0.0
            row.append(f"{f:.3f} | {f*p/60:.1f}")
        emit(" | ".join(row) + " |")

    # 3. Incident orbit-average flux tables (envelope parameters, each component separate)
    env_sets = {
        "HOT envelope (S=1414, a0=0.31+SZA corr, OLR=274; 90-min max-albedo and max-OLR)":
            (S_HOT, 0.31, 274.0),
        "COLD envelope (S=1322, a0=0.16+SZA corr, OLR=200; 90-min min-albedo and min-OLR)":
            (S_COLD, 0.16, 200.0),
        "UNIT (S=1, a0=1 no SZA corr, OLR=1): geometric factors": (1.0, 1.0, 1.0),
    }
    geos = {b: orbit_geometry(b, H_NOM, grid, W) for b in BETAS}
    for label, (S, a0, olr) in env_sets.items():
        corr = not label.startswith("UNIT")
        emit(f"\n## Orbit-average incident flux, {label}")
        emit("cells: solar / albedo / IR (W/m^2 unless UNIT); +XVV face names")
        emit("| face | " + " | ".join(f"b={b}" for b in BETAS) + " |")
        for f, n in FACES.items():
            cells = []
            for b in BETAS:
                sol, alb, ir = face_fluxes(n, W[f], geos[b], S, a0, olr, corr, face=f)
                fmt = "{:.3f}/{:.3f}/{:.3f}" if not corr else "{:.0f}/{:.0f}/{:.0f}"
                cells.append(fmt.format(sol.mean(), alb.mean(), ir.mean()))
            emit(f"| {f} | " + " | ".join(cells) + " |")

    # 4. Side-face albedo approximation check: a*S*F*max(0, c.s) with c = view centroid.
    emit("\n## Albedo approximation check (unit S, a0=1, no corr): exact vs F*max(0,c.s)*lit")
    emit("| face | beta | exact avg | approx avg | Earth central angle of view centroid deg |")
    for f in ("nadir", "ram", "port", "stbd"):
        w = W[f]
        c = (w[:, None] * grid[0]).sum(axis=0)
        c /= np.linalg.norm(c)
        for b in (0, 60):
            u, s, lit, cc, au = geos[b]
            exact = au[f].mean()
            lam_c = np.clip(s @ c, 0, None)
            approx = (w.sum() * lam_c).mean()
            emit(f"| {f} | {b} | {exact:.4f} | {approx:.4f} | "
                 f"{np.degrees(np.arccos(np.clip(c[0], -1, 1))):.1f} |")

    # 5. Sink temperatures per coating (envelope over the 90-min pairs; also 6-hr)
    for avg in ("90min", "6hr"):
        emit(f"\n## Orbit-average sink temperature (deg C), {avg} pairs, worst pair per cell")
        emit("cells: hot / cold, absorbed W/m^2 in brackets (hot/cold)")
        for name, al, ep, tag in COATINGS:
            emit(f"\n### {name} alpha={al} eps={ep} ({tag})")
            emit("| face | " + " | ".join(f"b={b}" for b in BETAS) + " |")
            for f, n in FACES.items():
                cells = []
                for b in BETAS:
                    res = {}
                    for case, S in (("hot", S_HOT), ("cold", S_COLD)):
                        qs = []
                        for _, a0, olr in PAIRS[avg][case]:
                            sol, alb, ir = face_fluxes(n, W[f], geos[b], S, a0, olr, face=f)
                            qs.append(al * (sol.mean() + alb.mean()) + ep * ir.mean())
                        res[case] = max(qs) if case == "hot" else min(qs)
                    cells.append(f"{t_c(res['hot'], ep):.0f}/{t_c(res['cold'], ep):.0f} "
                                 f"[{res['hot']:.0f}/{res['cold']:.0f}]")
                emit(f"| {f} | " + " | ".join(cells) + " |")

    # 6. Off-facility single-node bounding over attitudes (unpowered box, uniform coating)
    rng = np.random.default_rng(1)
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for i, j in enumerate(perm):
                m[j, i] = signs[i]
            if np.linalg.det(m) > 0:
                rots.append(m)
    n_axis = len(rots)
    for _ in range(1000):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        a, b_, c_, d_ = q
        rots.append(np.array([
            [a*a+b_*b_-c_*c_-d_*d_, 2*(b_*c_-a*d_), 2*(b_*d_+a*c_)],
            [2*(b_*c_+a*d_), a*a-b_*b_+c_*c_-d_*d_, 2*(c_*d_-a*b_)],
            [2*(b_*d_-a*c_), 2*(c_*d_+a*b_), a*a-b_*b_-c_*c_+d_*d_]]))
    g2 = earth_grid(H_NOM, n_phi=80, n_psi=120)
    names = list(FACES)
    bset = [-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75]
    # Per-normal orbit-average geometric terms: solar_avg, alb_avg (per unit a0 and with corr),
    # F. Albedo orbit average is linear in the per-point term g(pt) = mean_u a(u) lam(pt,u).
    pre = {}
    for b in bset:
        u, s, lit, c, (lm, lcm) = orbit_geometry(b, H_NOM, g2)
        pre[b] = (s, lit, lm, lcm)
    emit("\n## Off-facility single-node bounding (unpowered, uniform coating, orbit average)")
    emit("Tray face = body nadir face (adiabatic). Case E5: 5 faces exposed. Case E4: one more")
    emit("face blocked (adiabatic), chosen worst. Attitudes: 24 axis-aligned + 1000 random.")
    emit("Cold: S=1322, worst of 90-min cold pairs; hot: S=1414, worst of hot pairs.")
    emit("NOSUN: direct solar removed (structure shadow), Earth IR and albedo kept, cold pairs.")
    summary = []
    for name, al, ep, tag in COATINGS:
        stats = {"E5": [np.inf, -np.inf], "E4": [np.inf, -np.inf], "NOSUN": [np.inf, -np.inf]}
        worst = {}
        for ri, R in enumerate(rots):
            normals = {f: R @ FACES[f] for f in names}
            ws = {f: weights(normals[f], g2) for f in names if f != "nadir"}
            for b in bset:
                s, lit, lam_m, lamc_m = pre[b]
                per = {}
                for f in ws:
                    n = normals[f]
                    sol = (np.clip(s @ n, 0, None) * lit).mean()
                    alb_unit = ws[f] @ lam_m
                    alb_corr = ws[f] @ lamc_m
                    F = ws[f].sum()
                    per[f] = (sol, alb_unit, alb_corr, F)
                for case, S, pairs in (("cold", S_COLD, PAIRS["90min"]["cold"]),
                                       ("hot", S_HOT, PAIRS["90min"]["hot"])):
                    for _, a0, olr in pairs:
                        q = {f: AREAS[f] * (al * (S * v[0] + S * (a0 * v[1] + v[2]))
                                            + ep * olr * v[3]) for f, v in per.items()}
                        qn = {f: AREAS[f] * (al * S * (a0 * v[1] + v[2]) + ep * olr * v[3])
                              for f, v in per.items()}
                        exp5 = list(q)
                        sets = {"E5": [exp5]}
                        sets["E4"] = [[f for f in exp5 if f != x] for x in exp5]
                        for key, groups in sets.items():
                            for grp in groups:
                                A = sum(AREAS[f] for f in grp)
                                T = t_c(sum(q[f] for f in grp) / A, ep)
                                lo, hi = stats[key]
                                if case == "cold" and T < lo:
                                    stats[key][0] = T
                                    worst[(key, "cold")] = (ri, b, grp)
                                if case == "hot" and T > hi:
                                    stats[key][1] = T
                                    worst[(key, "hot")] = (ri, b, grp)
                        if case == "cold":
                            A = sum(AREAS[f] for f in exp5)
                            T = t_c(sum(qn[f] for f in exp5) / A, ep)
                            stats["NOSUN"][0] = min(stats["NOSUN"][0], T)
                            stats["NOSUN"][1] = max(stats["NOSUN"][1], T)
        emit(f"\n### {name} alpha={al} eps={ep}")
        for key, (lo, hi) in stats.items():
            emit(f"{key}: coldest {lo:.0f} C, hottest {hi:.0f} C")
        for k, (ri, b, grp) in worst.items():
            kind = "axis" if ri < n_axis else "random"
            Rm = rots[ri]
            dirs = {f: np.round(Rm @ FACES[f], 2).tolist() for f in grp}
            emit(f"  worst {k}: beta {b}, {kind} attitude, exposed {grp}, "
                 f"normals (zen,ram,orbnorm) {dirs}")
        summary.append(f"{name:11s} E5 {stats['E5'][0]:5.0f}..{stats['E5'][1]:4.0f} C  "
                       f"E4 {stats['E4'][0]:5.0f}..{stats['E4'][1]:4.0f} C  "
                       f"NOSUN {stats['NOSUN'][0]:5.0f} C")

    # 7. Orbit swing for one representative cold attitude (axis-aligned, beta 0), C = 5.5 kJ/K.
    emit("\n## Orbit swing, single node C = 5.5 kJ/K, E5 attitude = on-facility (+XVV), beta 0")
    for name, al, ep, tag in COATINGS[:4]:
        geo = orbit_geometry(0, H_NOM, grid, W)
        _, a0, olr = PAIRS["90min"]["cold"][1]
        qt = np.zeros(N_U)
        for f in names:
            if f == "nadir":
                continue
            sol, alb, ir = face_fluxes(FACES[f], W[f], geo, S_COLD, a0, olr, face=f)
            qt += AREAS[f] * (al * (sol + alb) + ep * ir)
        A = sum(AREAS[f] for f in names if f != "nadir")
        T = (qt.mean() / (A * ep * SIGMA)) ** 0.25
        dt = period / N_U
        Ts = []
        for _ in range(40):
            for k in range(N_U):
                T += dt * (qt[k] - A * ep * SIGMA * T**4) / 5.5e3
                Ts.append(T)
        Ts = np.array(Ts[-N_U:]) - K0
        emit(f"{name}: orbit mean {Ts.mean():.1f} C, min {Ts.min():.1f}, max {Ts.max():.1f}")
    out.close()
    print("Off-facility single-node bounds (orbit-average, deg C):")
    for line in summary:
        print("  " + line)
    print("Full tables: thermal_multi_node_sim/research/scoping/orbital_heating_tables.txt")


if __name__ == "__main__":
    main()
