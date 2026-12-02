"""Independent re-derivation of numbers in research/coatings_and_passive_options.md.

Reviewer script. Standard library only. It does not import any other study script.
Inputs are INPUTS.md values and the orbit-average COLD envelope fluxes printed in
research/orbital_heating.md section 4 (S = 1322 W/m^2, albedo 0.16 + c, OLR 200 W/m^2).

Non-obvious points:
- `sphere_temp` reproduces the checked note's own formula sigma T^4 = r q_s + q_ir.
- `box_temp` is a 5-face isothermal box in the on-facility attitude with the mounting
  face adiabatic (case E5 of orbital_heating.md). Each face is split into a radiator part
  (AZ-93) and an "other" part so that mixed finishes can be weighted by area per face.
- The per-face split of the 0.0724 m^2 "other" area is the reviewer's reading of INPUTS
  3.2 and 3.3: Jetson and motor footprints on the kickplates, the backstop covering
  0.0165 m^2 of the 0.0225 m^2 wake face, the whole ram face, and the whole zenith face.

Run: uv run python thermal_multi_node_sim/research/scoping/check_coatings_passive.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SIGMA = 5.670374e-8  # W/m^2/K^4


@dataclass(slots=True, frozen=True)
class Finish:
    """Surface finish. Inputs: name (str), a (float, solar absorptance), e (float, emittance)."""

    name: str
    a: float
    e: float


@dataclass(slots=True, frozen=True)
class FaceFlux:
    """Orbit-average incident flux on one face in W/m^2: solar plus albedo (qs), Earth IR (qir)."""

    qs: float
    qir: float


AZ93 = Finish("AZ-93", 0.16, 0.91)
VDA = Finish("VDA tape", 0.12, 0.03)
GOLD = Finish("gold", 0.22, 0.03)
BLACK = Finish("black anodize 0.88", 0.88, 0.86)
BLACK_6061 = Finish("black anodize 0.70 (MISSE-7B 6061)", 0.70, 0.86)

# (radiator area, other area) per face in m^2. Sum radiator 0.0626, other 0.0724.
FACE_AREAS: dict[str, tuple[float, float]] = {
    "port": (0.0300 - 0.0090, 0.0090),
    "stbd": (0.0300 - 0.0049, 0.0049),
    "wake": (0.0165, 0.0225 - 0.0165),
    "ram": (0.0, 0.0225),
    "zenith": (0.0, 0.0300),
}

# orbital_heating.md section 4, COLD envelope, +XVV: (solar, albedo, IR) per beta.
RAM_WAKE = {0: (282, 25, 59), 30: (253, 23, 59), 60: (177, 17, 59), 75: (109, 12, 59)}
ZENITH = {0: (421, 0, 0), 30: (364, 0, 0), 60: (210, 0, 0), 75: (109, 0, 0)}
SIDE_SUN = {0: (0, 25, 59), 30: (415, 25, 59), 60: (846, 22, 59), 75: (1277, 18, 59)}
SIDE_SHADE = {0: (0, 25, 59), 30: (0, 21, 59), 60: (0, 13, 59), 75: (0, 7, 59)}


def celsius(t4_term: float) -> float:
    """Return temperature in deg C for a given sigma*T^4 value in W/m^2 (float -> float)."""
    return (t4_term / SIGMA) ** 0.25 - 273.15


def ratio(rad: Finish, other: Finish) -> float:
    """Area-weighted a/e ratio for 0.0626 m^2 of `rad` and 0.0724 m^2 of `other` (-> float)."""
    return (0.0626 * rad.a + 0.0724 * other.a) / (0.0626 * rad.e + 0.0724 * other.e)


def sphere_temp(r: float, qs: float, qir: float) -> float:
    """Checked note's formula. Inputs r (-), qs and qir (W/m^2). Output deg C (float)."""
    return celsius(r * qs + qir)


def fluxes(beta: int, port_sunlit: bool, sun: bool) -> dict[str, FaceFlux]:
    """Per-face cold-envelope flux for |beta| in deg (int).

    Inputs: beta (int, one of 0/30/60/75), port_sunlit (bool, sign of beta), sun (bool; False
    removes direct solar and keeps albedo and IR, the NOSUN case). Output: dict face -> FaceFlux.
    """

    def mk(row: tuple[int, int, int]) -> FaceFlux:
        return FaceFlux((row[0] if sun else 0.0) + row[1], float(row[2]))

    lit, shade = mk(SIDE_SUN[beta]), mk(SIDE_SHADE[beta])
    return {
        "port": lit if port_sunlit else shade,
        "stbd": shade if port_sunlit else lit,
        "ram": mk(RAM_WAKE[beta]),
        "wake": mk(RAM_WAKE[beta]),
        "zenith": mk(ZENITH[beta]),
    }


def box_temp(rad: Finish, other: Finish, flux: dict[str, FaceFlux]) -> float:
    """Isothermal 5-face box equilibrium in deg C (float). Mounting face adiabatic, no power."""
    absorbed = 0.0
    emit = 0.0
    for face, (a_rad, a_oth) in FACE_AREAS.items():
        f = flux[face]
        absorbed += a_rad * (rad.a * f.qs + rad.e * f.qir)
        absorbed += a_oth * (other.a * f.qs + other.e * f.qir)
        emit += a_rad * rad.e + a_oth * other.e
    return celsius(absorbed / emit)


def series(*g: float) -> float:
    """Series combination of conductances in W/K (floats -> float)."""
    return 1.0 / sum(1.0 / x for x in g)


def annulus_g(k: float, od_mm: float, id_mm: float, length_mm: float) -> float:
    """Axial conductance k A / L of an annulus. k in W/m/K, sizes in mm. Output W/K."""
    area = math.pi / 4.0 * (od_mm**2 - id_mm**2) * 1e-6
    return k * area / (length_mm * 1e-3)


def main() -> None:
    """Print all re-derived numbers (no inputs, no return value)."""
    print("1. Sphere-average formula of the checked note (qs 250, qir 80 W/m^2)")
    for other in (AZ93, VDA, GOLD, BLACK, BLACK_6061):
        r = ratio(AZ93, other)
        print(f"   other = {other.name:36s} r = {r:.3f}  T = {sphere_temp(r, 250, 80):6.1f} C")
    r0 = ratio(AZ93, AZ93)
    print(f"   all AZ-93, cold sphere set (qs 229, qir 66): {sphere_temp(r0, 229, 66):6.1f} C")

    print("2. 5-face box, cold envelope fluxes of orbital_heating.md, mounting face adiabatic")
    print("   case                     AZ-93 all  AZ+VDA  AZ+gold  AZ+black0.88  AZ+black0.70")
    cases: list[tuple[str, dict[str, FaceFlux]]] = [
        ("beta 0", fluxes(0, True, True)),
        ("beta +30 (port lit)", fluxes(30, True, True)),
        ("beta -30 (stbd lit)", fluxes(30, False, True)),
        ("beta +75 (port lit)", fluxes(75, True, True)),
        ("beta -75 (stbd lit)", fluxes(75, False, True)),
        ("beta 0, no direct sun", fluxes(0, True, False)),
        ("beta 75, no direct sun", fluxes(75, True, False)),
    ]
    for name, flux in cases:
        row = [box_temp(AZ93, o, flux) for o in (AZ93, VDA, GOLD, BLACK, BLACK_6061)]
        print(f"   {name:24s}" + "".join(f"{t:9.0f}" for t in row))

    print("3. Radiative time constant, 0.135 m^2, 5.5 kJ/K")
    mixes = (("e 0.90 all", 0.9 * 0.135), ("AZ-93 + VDA", 0.0626 * 0.91 + 0.0724 * 0.03))
    for mix_label, ae in mixes:
        for t_c in (-20.0, -60.0):
            g = 4.0 * SIGMA * (t_c + 273.15) ** 3 * ae
            tau_h = 5500 / g / 3600
            print(f"   {mix_label:12s} at {t_c:5.0f} C: G = {g:.3f} W/K, tau = {tau_h:5.1f} h")

    print("4. Atomic oxygen erosion depth (um) = yield * fluence")
    fluences = (
        ("0.17e21 (MISSE-FF era, 6 mo)", 0.17e21),
        ("0.7e21", 0.7e21),
        ("1.4e21", 1.4e21),
        ("2.5e21", 2.5e21),
    )
    for label, fl in fluences:
        kapton_um = 3.0e-24 * fl * 1e4
        fep_um = 2.0e-25 * fl * 1e4
        print(f"   fluence {label:28s} Kapton {kapton_um:5.1f}  FEP {fep_um:4.2f}")

    print("5. Fastener isolation, bulk only (W/K)")
    shank = {
        "M3": annulus_g(14.4, 0.85 * 3, 0.0, 10.0),
        "M4": annulus_g(14.4, 0.85 * 4, 0.0, 10.0),
    }
    washer = {"M3": (7.0, 3.2), "M4": (9.0, 4.3)}
    for size in ("M3", "M4"):
        for mat, k in (("G10", 0.56), ("Ultem", 0.22)):
            w = annulus_g(k, washer[size][0], washer[size][1], 1.0)
            joint = w + series(w, shank[size])
            print(f"   {size} {mat:5s} washer {w:.4f}  shank {shank[size]:.4f}  joint {joint:.4f}")
    print(f"   M3 shank with carbon steel k 45: {annulus_g(45.0, 2.55, 0.0, 10.0):.4f}")

    print("6. Heater battery, 4 Wh = 14.4 kJ: hold time (h) = 4 / (G dT)")
    for g in (0.2, 0.06, 0.02):
        cells = "  ".join(f"dT {dt:2d} K {4.0 / (g * dt):5.1f} h" for dt in (10, 40, 60))
        print(f"   G {g:.2f} W/K: {cells}")

    print("7. Switch in series with the strap (W/K)")
    for strap in (0.2, 0.133):
        vals = [series(strap, s) for s in (1.2, 0.6, 0.018)]
        print(
            f"   strap {strap:.3f}: closed 1.2 -> {vals[0]:.3f}, "
            f"closed 0.6 -> {vals[1]:.3f}, open -> {vals[2]:.4f}"
        )

    gross = 0.0724 * SIGMA * 313.15**4
    print(
        "8. Gross emission of 0.0724 m^2 at 40 C: "
        f"e 0.86 -> {0.86 * gross:.1f} W, e 0.03 -> {0.03 * gross:.1f} W"
    )


if __name__ == "__main__":
    main()
