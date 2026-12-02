# Orbital heating per face against beta angle and orbit position

Topic owner: research agent "orbital heating". Scope: environmental incident and absorbed
flux on the six faces of an Earth-oriented box at ISS altitude, hot and cold parameter sets,
sink temperatures per candidate coating, and an off-facility bounding approach. This is
scoping work. It is not the thermal model.

Inputs: only `thermal_multi_node_sim/INPUTS.md` and the sources listed in section 9.
Script: `thermal_multi_node_sim/research/scoping/orbital_heating_scoping.py` (numpy only).
Full numeric output: `thermal_multi_node_sim/research/scoping/orbital_heating_tables.txt`.
Run with `uv run python thermal_multi_node_sim/research/scoping/orbital_heating_scoping.py`
from the repository root (about 10 s).

Status tags follow INPUTS.md section 0. "VERIFIED" here means read in a source that was
actually opened (text layer of the PDF extracted locally from the saved WebFetch file).

---

## 1. Geometry and conventions

### 1.1 Frames

- Orbit: circular, h = 400 to 420 km (GIVEN), i = 51.6 deg (GIVEN). Nominal for tables:
  h = 410 km (ASSUMED mid value). Period 5566 s = 92.77 min at 410 km (DERIVED,
  mu = 3.986004e14 m^3/s^2, R_E = 6378.14 km).
- LVLH frame of the ISS: +X along the velocity vector, +Z toward nadir, +Y completes the
  right-handed set (SNIPPET, several search results; consistent with standard ISS usage).
  Then +Y = Z x X = (-r) x v = -(r x v) = -h_hat, the NEGATIVE orbit normal (DERIVED).
- ISS body axes in the +XVV attitude: +X forward (ram), +Y starboard, +Z nadir (standard
  ISS analysis frame; SNIPPET, not opened in a primary ISS document).
- Hence in +XVV: starboard points along -h_hat, port points along +h_hat (DERIVED).

Basis used in all calculations: e_r (zenith), e_v (ram), e_h (orbit normal = r x v).

| Payload face (on-facility name) | Normal in +XVV |
|---|---|
| ram | +e_v |
| wake | -e_v |
| port (Jetson kickplate) | +e_h |
| starboard (motor kickplate) | -e_h |
| nadir (mounting plate) | -e_r |
| zenith | +e_r |

### 1.2 Beta angle sign and which kickplate is sunlit

- Definition: beta is the angle between the Sun vector and its projection on the orbit
  plane; beta = asin(s . h_hat). "Beta angles where the sun is north of the orbit plane are
  considered positive" (VERIFIED: Rickman, TFAWS 2014 short course, slide 97). For a
  prograde orbit (i < 90 deg) the orbit normal r x v has a positive north component, so
  "north of the orbit plane" = toward +h_hat. The AGI/STK definition is the same: positive
  when the Sun is along the orbit normal r x v (SNIPPET).
- Result: for POSITIVE beta in +XVV the Sun is on the PORT side; the port kickplate is
  sunlit and the starboard kickplate is shaded the whole orbit (DERIVED). For negative beta
  the reverse holds.
- Independent check: the AMS-02 collaboration thermal page states that at large positive
  beta the port side of AMS is hot and the starboard side cold, and the reverse at large
  negative beta (VERIFIED, ams02.space "Thermal Operation"; AMS sits on the ISS truss in
  the nominal +XVV attitude).
- Confidence: HIGH (definition + frame algebra + an ISS flight observation agree). The
  remaining risk is a program document that uses the opposite sign; none was found.

### 1.3 Sun vector against orbit position

Let u be the orbit angle measured from orbit noon (the point closest to the Sun), positive
in the direction of motion. In the (zenith, ram, orbit normal) basis:

    s(u, beta) = ( cos(beta) cos(u),  -cos(beta) sin(u),  sin(beta) )

- Before noon (u < 0) the Sun is ahead (ram side); after noon it is behind (wake side).
- Sub-satellite solar zenith angle: cos(SZA) = cos(beta) cos(u).
- Umbra (cylindrical shadow of the solid Earth): in shadow when cos(beta) cos(u) < 0 and
  (R_E + h) sqrt(1 - cos^2(beta) cos^2(u)) < R_E. Eclipse half-angle u_e about midnight:
  cos(u_e) = sqrt(h (2 R_E + h)) / ((R_E + h) cos(beta)) (same as INPUTS 8.1).

### 1.4 Other attitudes (face permutation)

All tables below are for +XVV. Nadir and zenith never change (all these attitudes keep +Z
on nadir). For another attitude, read the table row of the LVLH direction the face points to:

| Payload face | +XVV | -XVV (yaw 180 deg) | +YVV (ISS +Y on velocity) | -YVV (ISS -Y on velocity) |
|---|---|---|---|---|
| ram | ram | wake | +h (port row) | -h (stbd row) |
| wake | wake | ram | -h (stbd row) | +h (port row) |
| port | +h (port row) | -h (stbd row) | wake | ram |
| starboard | -h (stbd row) | +h (port row) | ram | wake |

(DERIVED from body-axis algebra.) Note: -XVV is equivalent to flipping the sign of beta
for the port and starboard rows and swapping ram and wake. In YVV the kickplates sit on the
ram/wake rows, so they get the cyclic in-plane Sun at high |beta| instead of the continuous
orbit-normal Sun; the small ram/wake faces take the orbit-normal Sun. Which of +YVV and
-YVV the ISS flies at a given beta sign: OPEN. ISS also flies small yaw/pitch/roll offsets
from these ideal attitudes (torque equilibrium attitude); those are ignored here (ASSUMED).

---

## 2. Flux expressions per face

Notation: S solar constant, a albedo, q_IR Earth outgoing longwave radiation (OLR), n face
unit normal, lit(u) = 1 outside umbra, else 0.

### 2.1 Direct solar

    q_sol(u) = S * max(0, n . s(u, beta)) * lit(u)

Per face (+XVV):
- zenith: S cos(beta) max(0, cos u) * lit. Orbit average = S cos(beta) / pi (no eclipse
  overlap; eclipse is always on the night side).
- nadir: S cos(beta) max(0, -cos u) * lit. Non-zero only in the sunlit part of the night
  half; zero at low beta (all of it is in eclipse), up to S cos(beta)/pi when fully sunlit.
- ram: S cos(beta) max(0, -sin u) * lit (morning half). wake: S cos(beta) max(0, sin u)
  * lit (afternoon half). Orbit average = S cos(beta) (1 + sin(u_e_offset)) / (2 pi), with
  the eclipse cut; numeric values in the tables.
- port: S max(0, sin beta), constant through the sunlit part of the orbit (all of it above
  about |beta| = 70 deg). starboard: S max(0, -sin beta).

### 2.2 Earth infrared and the plate-to-Earth view factor

The Earth (with atmosphere) is treated as a diffuse gray sphere of radius
R_s = R_E + 30 km, the "top of atmosphere" level to which the albedo and OLR data are
referenced (VERIFIED, TM-2001-211221 section 3.4.1: assume the source at Re + 30 km). Let
H = (R_E + h) / R_s and gamma = angle between the plate normal and nadir. Earth angular
radius rho = asin(1/H).

    q_IR = q_OLR * F(gamma)

Closed form for a differential plate facing a sphere (classic configuration factor; e.g.
Howell catalog of configuration factors and Gilmore, Spacecraft Thermal Control Handbook,
Vol. 1, ch. 2; those books were not opened here, so the formula is tagged DERIVED and was
checked by direct numeric integration):

- Full view, gamma <= pi/2 - rho:  F = cos(gamma) / H^2
- Partial view, |gamma - pi/2| < rho:
      F = 1/2 - (1/pi) asin( sqrt(H^2 - 1) / (H sin gamma) )
          + (1/(pi H^2)) [ cos(gamma) acos( -sqrt(H^2 - 1) cot(gamma) )
                           - sqrt(H^2 - 1) sqrt(1 - H^2 cos^2(gamma)) ]
- No view, gamma >= pi/2 + rho:  F = 0

Derivation sketch: integrate dF = cos(theta_plate) cos(theta_earth) dA / (pi d^2) over the
spherical cap visible from the satellite, clipped by the plate's horizon plane. The script
does exactly this on a 200 x 240 grid and matches the closed form to 1e-4.

| h (km) | nadir F (gamma 0) | 45 deg | 60 deg | side F (90 deg) | 100 deg | 110 deg | zenith F |
|---|---|---|---|---|---|---|---|
| 400 | 0.894 | 0.669 | 0.546 | 0.296 | 0.222 | 0.155 | 0 |
| 410 | 0.891 | - | - | 0.294 | - | - | 0 |
| 420 | 0.889 | 0.664 | 0.540 | 0.292 | 0.217 | 0.152 | 0 |

(DERIVED, numerically verified.) Key point: a SIDE face (ram, wake, port, starboard) sees
the Earth with F = 0.29, about one third of a nadir plate. Rho = 70.8 deg at 410 km
(against the R_E + 30 km sphere), so a plate tilted up to about 19 deg above the horizontal
(gamma up to about 109 deg) still sees Earth.

### 2.3 Albedo

Exact (Lambertian Earth, used in the script):

    q_alb(u) = S * a(u) * SUM over visible cap [ dF_i * max(0, n_i . s(u)) ]

where n_i is the local Earth surface normal (so n_i . s is the cosine of the local solar
zenith angle) and dF_i is the same differential view factor as for Earth IR. The night part
of the cap contributes nothing; near the terminator part of the cap is lit.

Simple, defensible approximation for every face including the side faces:

    q_alb(u) ~ S * a * F(gamma) * max(0, cos(zeta_c))

where zeta_c is the solar zenith angle at the view-factor-weighted centroid of the Earth
patch the face sees. For nadir the centroid is the sub-satellite point (zeta_c = SZA); for
a side face it is only 4.5 deg of Earth central angle from the sub-satellite point toward
the face direction (DERIVED), so zeta_c is close to the sub-satellite SZA. The orbit
average of this approximation matches the exact integral within 0.5 percent for nadir, ram,
port and starboard at beta 0 and 60 (DERIVED, script section 4). It is less accurate in
short time windows near the terminator, where the exact form gives a tail of albedo after
the sub-satellite point goes dark.

Consequence: the side faces receive about one third of the nadir albedo (unit S and a:
orbit average 0.093 on a side face against 0.283 on nadir at beta 0). The earlier claim
that ram, wake and zenith get no albedo is wrong for ram and wake; it is right only for
zenith (F = 0).

Albedo dependence on solar zenith angle (VERIFIED, TM-2001-211221 section 4.2.1): the
tabulated design albedos are SZA = 0 values. Apply

    a(SZA) = a(SZA = 0) + c(SZA),
    c = 4.9115e-9 Z^4 + 6.0372e-8 Z^3 - 2.1793e-5 Z^2 + 1.3798e-3 Z,   Z = SZA in deg

Orbit-average correction <c> against beta (VERIFIED, TM Table 4.2.1-1): 0.04 (beta 0),
0.04 (10), 0.05 (20), 0.06 (30), 0.07 (40), 0.09 (50), 0.12 (60), 0.16 (70), 0.22 (80),
0.31 (90). The script applies c with the sub-satellite SZA at each orbit step and holds c
at c(90 deg) = 0.31 on the night side (ASSUMED; that part carries almost no albedo energy).

---

## 3. Natural environment parameter sets

### 3.1 Solar constant (VERIFIED, TM-2001-211221 section 3.1)

- Hot 1414 W/m^2, median 1367 W/m^2, cold 1322 W/m^2 (Earth-Sun distance variation).
- An extra +/- 5 W/m^2 may be added for measurement uncertainty and solar cycle; not
  included in those values. This explains the INPUTS SNIPPET ranges 1414 to 1422 and
  1315 to 1322.

### 3.2 Albedo and OLR pairs, medium inclination 30 to 60 deg (ISS 51.6 deg)

VERIFIED from NASA/TM-2001-211221 Table 4.2.3-2 (text layer of the scanned PDF; OCR quality
was good for this table, but re-check digits against a clean copy before final use).
Albedo at SZA = 0 (add the SZA correction); values referenced to R_E + 30 km.

COLD cases (albedo / OLR W/m^2):

| Averaging time | Minimum albedo | Combined minimum | Minimum OLR |
|---|---|---|---|
| 16 s | 0.06 / 273 | 0.15 / 213 | 0.40 / 151 |
| 128 s | 0.06 / 273 | 0.15 / 213 | 0.38 / 155 |
| 896 s | 0.08 / 262 | 0.17 / 217 | 0.34 / 163 |
| 30 min | 0.12 / 246 | 0.18 / 217 | 0.27 / 176 |
| 90 min | 0.16 / 239 | 0.19 / 218 | 0.30 / 200 |
| 6 hr | 0.18 / 238 | 0.19 / 221 | 0.31 / 207 |
| 24 hr | 0.19 / 233 | 0.20 / 223 | 0.25 / 210 |

HOT cases:

| Averaging time | Maximum albedo | Combined maximum | Maximum OLR |
|---|---|---|---|
| 16 s | 0.48 / 180 | 0.31 / 267 | 0.21 / 332 |
| 128 s | 0.47 / 180 | 0.30 / 265 | 0.22 / 331 |
| 896 s | 0.36 / 192 | 0.28 / 258 | 0.22 / 297 |
| 30 min | 0.34 / 205 | 0.28 / 261 | 0.21 / 282 |
| 90 min | 0.31 / 204 | 0.26 / 257 | 0.22 / 274 |
| 6 hr | 0.31 / 212 | 0.24 / 248 | 0.21 / 249 |
| 24 hr | 0.28 / 224 | 0.24 / 247 | 0.21 / 245 |

Mean albedo 0.22, mean OLR 234 W/m^2 (VERIFIED, same table). The pairs are 0.04 / 99.96
percentile "engineering worst case" values (VERIFIED, TM section 4.2.3).

Notes:
- The INPUTS SNIPPET set (albedo 0.25 / 0.30 / 0.35, OLR about 241) comes from a different
  convention. Do not mix it with the TM pairs. Prefer the TM pairs, which are paired and
  tied to the averaging time.
- ISS-specific SSP 30425 values: OPEN (document not opened). TM-2001-211221 says the ISS
  environment was derived from the same ERBE data set.
- Which pair is worst depends on alpha/eps. For low alpha/eps coatings (all three
  candidates) the OLR-extreme pairs drive the result on most faces; for black finishes the
  albedo-extreme pairs can win. The script takes the worst of the three pairs per cell.

### 3.3 Recommended sets for this payload

Thermal time constant of the whole unpowered box: about 7 h (DERIVED: C = 5.5 kJ/K over
4 eps sigma T^3 A = 0.21 W/K at T = 196 K, eps 0.91, A = 0.135 m^2). Powered on-facility it
is shorter (higher T, conduction to the mounting plate), so a few hours.

(a) Steady-state ("indefinite") bounding:
- Hot: S = 1414, worst of the 90-min hot pairs (0.31/204, 0.26/257, 0.22/274), albedo plus
  the orbit-average <c>(beta). Using 90-min values for an indefinite case is conservative
  against a 7 h time constant; the 6-hr pairs are the less conservative alternative.
- Cold: S = 1322, worst of the 90-min cold pairs (0.16/239, 0.19/218, 0.30/200) plus
  <c>(beta).
- The 90-min and 6-hr results differ by only 1 to 8 K in sink temperature for these
  coatings (DERIVED, tables file), so the choice is not a key driver.

(b) Orbit transients:
- Initialize at the 90-min pair, then run cyclic orbits with a(u) = a0 + c(SZA(u)).
- For low-mass parts with short time constants (lenses, cameras, motor housing, which may
  have tau below one hour), add the TM "Space Station approach": a short pulse (896 s or
  30 min pair) centred on orbit noon for hot and on orbit midnight for cold (VERIFIED,
  TM section 5.3 describes this method).

---

## 4. Orbit-average incident flux per face (+XVV, h = 410 km)

Cells: solar / albedo / Earth IR, W/m^2. These are "envelope" sets (each component at its
own extreme, so not a physically paired set; use the pairs of 3.2 for absorbed flux).
- HOT: S = 1414, a0 = 0.31 + c(SZA), OLR = 274 (DERIVED).
- COLD: S = 1322, a0 = 0.16 + c(SZA), OLR = 200 (DERIVED).
Unobstructed view: no ISS structure blockage or reflection (ASSUMED; on-facility the
real view is blocked, see section 8).

HOT envelope:

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram | 116/18/81 | 189/28/81 | 271/42/81 | 302/47/81 | 271/42/81 | 189/28/81 | 116/18/81 |
| wake | 116/18/81 | 189/28/81 | 271/42/81 | 302/47/81 | 271/42/81 | 189/28/81 | 116/18/81 |
| port | 0/10/81 | 0/22/81 | 0/39/81 | 0/46/81 | 444/45/81 | 905/35/81 | 1366/27/81 |
| stbd | 1366/27/81 | 905/35/81 | 444/45/81 | 0/46/81 | 0/39/81 | 0/22/81 | 0/10/81 |
| nadir | 116/53/244 | 60/86/244 | 31/128/244 | 27/141/244 | 31/128/244 | 60/86/244 | 116/53/244 |
| zenith | 116/0/0 | 225/0/0 | 390/0/0 | 450/0/0 | 390/0/0 | 225/0/0 | 116/0/0 |

COLD envelope:

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram | 109/12/59 | 177/17/59 | 253/23/59 | 282/25/59 | 253/23/59 | 177/17/59 | 109/12/59 |
| wake | 109/12/59 | 177/17/59 | 253/23/59 | 282/25/59 | 253/23/59 | 177/17/59 | 109/12/59 |
| port | 0/7/59 | 0/13/59 | 0/21/59 | 0/25/59 | 415/25/59 | 846/22/59 | 1277/18/59 |
| stbd | 1277/18/59 | 846/22/59 | 415/25/59 | 0/25/59 | 0/21/59 | 0/13/59 | 0/7/59 |
| nadir | 109/35/178 | 57/52/178 | 29/71/178 | 25/76/178 | 29/71/178 | 57/52/178 | 109/35/178 |
| zenith | 109/0/0 | 210/0/0 | 364/0/0 | 421/0/0 | 364/0/0 | 210/0/0 | 109/0/0 |

Geometric factors (S = 1, a = 1 without SZA correction, OLR = 1) are in the tables file, so
any other parameter set can be applied by multiplication (albedo then needs <c> added to
a). (All DERIVED.)

Observations:
- Port and starboard albedo differ at the same |beta|: the face toward the Sun sees the
  brighter side of the cap (for example 0.087 against 0.075 unit albedo at |beta| = 30).
- The nadir face gets direct Sun at high beta (orbit average S cos(beta)/pi when no
  eclipse), and its IR load (OLR x 0.89) dominates its balance.

Eclipse duration (cylindrical umbra; DERIVED):

| beta (deg) | 0 | 15 | 30 | 45 | 60 | 65 | 70 | 75 |
|---|---|---|---|---|---|---|---|---|
| fraction, 400 km | 0.390 | 0.386 | 0.372 | 0.341 | 0.263 | 0.204 | 0.046 | 0 |
| minutes, 400 km | 36.1 | 35.7 | 34.5 | 31.6 | 24.4 | 18.9 | 4.3 | 0 |
| fraction, 420 km | 0.388 | 0.383 | 0.369 | 0.337 | 0.257 | 0.195 | 0 | 0 |
| minutes, 420 km | 36.0 | 35.6 | 34.3 | 31.4 | 23.9 | 18.1 | 0 | 0 |

Full sun begins at |beta| = 70.2 deg (400 km) and 69.7 deg (420 km) (DERIVED). Penumbra
(of the order of 10 s each side) is ignored (ASSUMED).

---

## 5. Absorbed flux and sink temperature per face and coating

Sink temperature of a face (orbit average, unobstructed, no conduction, no internal power):

    T_sink = [ (alpha (q_sol + q_alb) + eps q_IR) / (eps sigma) ]^(1/4)

Each cell takes the worst of the three 90-min pairs (max absorbed for hot with S = 1414,
min absorbed for cold with S = 1322), with the SZA correction. Cells: T_sink hot / cold in
deg C [absorbed hot / cold in W/m^2]. +XVV. (All DERIVED.)

Coating values used (nominal):
- AZ-93: alpha 0.15, eps 0.91 (SNIPPET, INPUTS 8.3).
- Silver Teflon (AgFEP): alpha 0.085 (VERIFIED abstract per INPUTS), eps 0.80 (ASSUMED
  middle of 0.75 to 0.85).
- Clear anodize: alpha 0.35, eps 0.80 (ASSUMED placeholder; INPUTS says OPEN).
- Black anodize: alpha 0.88, eps 0.85 (ASSUMED placeholder; INPUTS says OPEN).
- Low-e finish: eps 0.05 with alpha 0.10 and 0.30 (ASSUMED bracket for bare, polished or
  conversion-coated aluminum; INPUTS gives only eps < 0.10 for Alodine).

### AZ-93 (0.15 / 0.91)

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram | -67/-80 [93/72] | -61/-72 [105/84] | -54/-65 [119/97] | -52/-62 [124/102] | -54/-65 [119/97] | -61/-72 [105/84] | -67/-80 [93/72] |
| wake | same as ram | | | | | | |
| port | -78/-93 [75/55] | -77/-91 [76/57] | -76/-89 [78/59] | -76/-89 [78/60] | -43/-53 [145/122] | -20/-28 [213/185] | -1/-10 [281/249] |
| stbd | -1/-10 [281/249] | -20/-28 [213/185] | -43/-53 [145/122] | -76/-89 [78/60] | -76/-89 [78/59] | -77/-91 [76/57] | -78/-93 [75/55] |
| nadir | -10/-28 [246/186] | -12/-29 [241/182] | -12/-29 [241/184] | -11/-28 [242/185] | -12/-29 [241/184] | -12/-29 [241/182] | -10/-28 [246/186] |
| zenith | -137/-140 [17/16] | -113/-116 [34/32] | -90/-93 [58/55] | -83/-86 [68/63] | -90/-93 [58/55] | -113/-116 [34/32] | -137/-140 [17/16] |

### Silver Teflon (0.085 / 0.80)

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram, wake | -71/-84 [76/58] | -67/-79 [82/64] | -62/-74 [90/72] | -60/-72 [93/75] | -62/-74 [90/72] | -67/-79 [82/64] | -71/-84 [76/58] |
| port | -78/-93 [65/48] | -78/-92 [66/49] | -77/-91 [67/50] | -77/-90 [67/51] | -54/-65 [105/86] | -36/-46 [144/122] | -21/-30 [182/158] |
| stbd | mirror of port (beta -> -beta) | | | | | | |
| nadir | -13/-31 [209/156] | -13/-32 [206/154] | -13/-31 [206/155] | -13/-31 [207/156] | -13/-31 [206/155] | -13/-32 [206/154] | -13/-31 [209/156] |
| zenith | -152/-154 [10/9] | -130/-132 [19/18] | -109/-111 [33/31] | -103/-106 [38/36] | -109/-111 [33/31] | -130/-132 [19/18] | -152/-154 [10/9] |

### Clear anodize, placeholder (0.35 / 0.80)

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram, wake | -51/-62 [110/91] | -38/-47 [139/118] | -26/-34 [170/149] | -21/-29 [182/160] | -26/-34 [170/149] | -38/-47 [139/118] | -51/-62 [110/91] |
| port | -77/-91 [67/50] | -75/-87 [71/54] | -72/-83 [75/59] | -70/-81 [77/61] | -6/-13 [232/207] | 32/24 [391/354] | 59/51 [550/503] |
| stbd | mirror of port | | | | | | |
| nadir | 0/-16 [252/198] | -3/-19 [240/190] | -3/-18 [240/193] | -3/-17 [242/195] | -3/-18 [240/193] | -3/-19 [240/190] | 0/-16 [252/198] |
| zenith | -100/-103 [41/38] | -69/-72 [79/74] | -39/-43 [136/128] | -30/-34 [158/147] | -39/-43 [136/128] | -69/-72 [79/74] | -100/-103 [41/38] |

### Black anodize, placeholder (0.88 / 0.85)

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram, wake | -25/-33 [184/160] | -4/-11 [255/227] | 16/8 [335/301] | 22/14 [365/328] | 16/8 [335/301] | -4/-11 [255/227] | -25/-33 [184/160] |
| port | -74/-87 [76/58] | -69/-80 [84/67] | -63/-74 [94/76] | -60/-72 [99/80] | 44/37 [489/445] | 95/88 [889/820] | 131/124 [1290/1195] |
| stbd | mirror of port | | | | | | |
| nadir | 19/5 [349/290] | 12/-1 [321/266] | 12/-2 [320/261] | 13/-1 [325/264] | 12/-2 [320/261] | 12/-1 [321/266] | 19/5 [349/290] |
| zenith | -58/-62 [103/96] | -20/-24 [198/185] | 17/12 [343/321] | 28/23 [396/370] | 17/12 [343/321] | -20/-24 [198/185] | -58/-62 [103/96] |

### Low-e finish, eps 0.05, alpha 0.10

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram, wake | 6/-2 [17/15] | 34/26 [25/23] | 59/51 [35/31] | 67/58 [38/34] | 59/51 [35/31] | 34/26 [25/23] | 6/-2 [17/15] |
| port | -70/-81 [5/4] | -61/-72 [6/5] | -49/-62 [7/6] | -44/-59 [8/6] | 95/87 [52/48] | 157/149 [97/90] | 201/192 [143/133] |
| stbd | mirror of port | | | | | | |
| nadir | 43/31 [28/24] | 34/21 [25/21] | 35/19 [26/21] | 37/19 [26/21] | 35/19 [26/21] | 34/21 [25/21] | 43/31 [28/24] |
| zenith | -20/-24 [12/11] | 25/20 [23/21] | 69/64 [39/36] | 82/76 [45/42] | 69/64 [39/36] | 25/20 [23/21] | -20/-24 [12/11] |

### Low-e finish, eps 0.05, alpha 0.30

| face | b=-75 | b=-60 | b=-30 | b=0 | b=+30 | b=+60 | b=+75 |
|---|---|---|---|---|---|---|---|
| ram, wake | 79/71 [44/40] | 121/111 [68/62] | 157/145 [97/87] | 168/156 [108/96] | 157/145 [97/87] | 121/111 [68/62] | 79/71 [44/40] |
| port | -54/-65 [7/5] | -32/-46 [10/8] | -5/-30 [15/10] | 5/-24 [17/11] | 206/194 [150/136] | 290/279 [285/264] | 348/337 [421/392] |
| stbd | mirror of port | | | | | | |
| nadir | 110/98 [61/54] | 97/78 [53/43] | 103/73 [57/41] | 108/74 [60/41] | 103/73 [57/41] | 97/78 [53/43] | 110/98 [61/54] |
| zenith | 60/54 [35/33] | 120/113 [68/63] | 178/170 [117/109] | 194/186 [135/126] | 178/170 [117/109] | 120/113 [68/63] | 60/54 [35/33] |

How to read the sink temperature: it is the temperature an isolated face would reach. A
face that must reject internal power runs above its sink; the margin between them sets the
radiator capacity, about eps sigma (T^4 - T_sink^4) per m^2. Low-e sink temperatures are
high but carry little meaning for a radiator, because a low-e face exchanges almost no
heat with anything. The 6-hr pair versions are in the tables file.

---

## 6. Off-facility bounding (unpowered, unknown attitude on the transfer tray)

### 6.1 Approach

The attitude on the tray is OPEN, so bound it, do not assume it:
1. The ISS flies an LVLH attitude and the arm is static for long periods, so the box is
   fixed in LVLH (ASSUMED). Beta is held constant (conservative; ISS beta drifts by up to
   several deg per day, so over 1 to 2 weeks it may sweep a large part of its range).
2. The mounting-plate face (on-facility nadir) is on the tray and is adiabatic (ASSUMED:
   no radiation or conduction exchange with the tray).
3. Case E5: the other 5 faces see the unobstructed environment. Case E4: one more face is
   also blocked (adiabatic), chosen to give the worst result; this matches the owner's
   "4 faces see deep space" picture.
4. Case NOSUN: as E5 but with direct Sun removed (box in the shadow of ISS structure for
   the whole orbit), Earth IR and albedo kept. This is the floor for a box that still
   sees Earth.
5. Attitudes sampled: the 24 axis-aligned orientations plus 1000 random rotations, at
   beta from -75 to +75 deg in 15 deg steps.
6. Single node, uniform coating on all exposed faces, no internal power, 4 Wh battery not
   used, orbit-average radiative equilibrium:
       T = [ SUM_i A_i (alpha (q_sol,i + q_alb,i) + eps q_IR,i) / (eps sigma SUM_i A_i) ]^(1/4)
   Face areas (GIVEN envelope 0.200 x 0.150 x 0.150 m): port and starboard 0.030 m^2, ram
   and wake 0.0225 m^2, nadir and zenith 0.030 m^2. Inner cavity faces and the open
   aperture are not modeled (the box is treated as closed).
7. Cold: S = 1322 and the worst 90-min cold pair. Hot: S = 1414 and the worst 90-min hot
   pair.

### 6.2 Results (orbit-average single-node temperature, deg C; DERIVED)

| Coating | E5 coldest | E5 hottest | E4 coldest | E4 hottest | NOSUN coldest |
|---|---|---|---|---|---|
| AZ-93 | -78 | -31 | -96 | -21 | -103 |
| Silver Teflon | -86 | -40 | -100 | -32 | -103 |
| Clear anodize (placeholder) | -62 | 4 | -82 | 17 | -100 |
| Black anodize (placeholder) | -38 | 52 | -63 | 70 | -94 |
| Low-e, alpha 0.10 | -10 | 102 | -40 | 124 | -86 |
| Low-e, alpha 0.30 | 56 | 212 | 15 | 242 | -64 |

Worst-case orientations found:
- Cold, E5, white coatings: the on-facility attitude itself at beta 0 (kickplates along
  the orbit normal so they never see the Sun, maximum eclipse). For E4 the worst case is
  |beta| = 75 with the Sun-facing side face blocked by the tray or a neighbour.
- Cold, black or low-e: |beta| = 75 with the box rolled so that a small face, not a large
  one, takes the orbit-normal Sun.
- Hot, all coatings: |beta| = 75 (no eclipse) with the box tilted so that two or three
  faces share the near-continuous orbit-normal Sun and the zenith-side Sun.

Orbit swing about the average: only +/- 1 K (white) to +/- 5 K (black) for C = 5.5 kJ/K
at beta 0 (DERIVED, script section 7). The off-facility phase is therefore a quasi steady
problem: orbit-average equilibrium is a good bound for the bulk, but a 2-week phase is
long enough to reach it (tau about 7 h).

### 6.3 Range and interpretation

- Single-node range for the candidate kickplate coatings (white/silver/clear anodize on
  all exposed faces): about -100 C to +17 C, with the cold end at -78 to -100 C for AZ-93
  and silver Teflon. All far below the -20 C lens survival limit (GIVEN).
- Only a low-e exterior (alpha/eps of 2 or more) keeps the unpowered bulk above -20 C in
  most attitudes, and even then the E4 cold attitude reaches -40 C and the hot attitude
  goes far above +60 C. So no single uniform exterior finish closes both ends for an
  unknown attitude. With 12 to 24 mW of battery heat available (INPUTS 2.1), the heater
  adds less than 0.1 K.
- Real payload faces are mixed: only the kickplates carry the candidate coating; the other
  faces (backstop, mounting plate edges, hood, inner cavity) have their own finishes. The
  real result lies between the rows of the table according to the area-weighted alpha
  and eps.
- Tray and ISS effects not in these numbers: the tray and nearby structure block part of
  the deep-space view (warmer) and can shadow the Sun (colder, NOSUN row); a tray or
  structure at its own temperature exchanges heat with the blocked faces. These effects
  belong to the ISS-environment topic and can move the result by tens of K.

---

## 7. Modeling choices: what matters and what can be simplified

Matter most:
1. Which faces see deep space versus ISS structure (on-facility) and the tray (off-
   facility). The unobstructed sinks in section 5 are -60 to -150 C for most white faces;
   any blockage raises them strongly. This is the largest uncertainty.
2. Sign of beta and the attitude (+XVV, -XVV, YVV). The kickplate that faces the orbit
   normal gets 0.97 S continuously at |beta| = 75 and nothing at the other sign. Run both
   signs of beta (or equivalently both XVV directions) for the kickplates.
3. Side-face Earth view factor F = 0.29 and side-face albedo (about one third of nadir).
   For low alpha/eps coatings the Earth IR on the side faces is the main load in the cold
   case; leaving it out would bias the kickplates cold by tens of K.
4. Choice of the OLR-extreme pairs (not the albedo-extreme pairs) for the low alpha/eps
   coatings, and the SZA albedo correction (adds 0.04 at beta 0 up to 0.16 at beta 70).
5. Coating alpha and eps, including end-of-life alpha growth, and the anodize values,
   which are still placeholders.

Can be simplified:
1. Earth as a sphere of radius R_E + 30 km; oblateness and altitude 400 versus 420 km
   (view factors change by less than 1 percent).
2. Cylindrical umbra; penumbra ignored.
3. Albedo with the closed-form F(gamma) times cos of the sub-satellite SZA for all faces
   (orbit average within 0.5 percent of the exact Lambertian integral).
4. OLR uniform over the visible cap and constant over the orbit (TM says diurnal effects
   are not significant below 60 deg inclination, VERIFIED section 3.3).
5. Solar constant: a single hot and a single cold value; 90-min against 6-hr pairs (1 to
   8 K difference).
6. Orbit-average treatment for the off-facility bulk (orbit swing a few K); transient
   orbit cases are needed on-facility for the power cycle and for low-mass parts.

---

## 8. Open and unverified items

- ISS program frame definitions (SSP 30219) and SSP 30425 ISS thermal environment values:
  not opened (OPEN). Port = +orbit normal in +XVV rests on standard axis definitions
  (SNIPPET) plus the AMS observation (VERIFIED).
- Which YVV sign the ISS flies at which beta sign: OPEN.
- Closed-form view-factor expression: from memory of the classic catalog form; textbooks
  not opened. It is numerically verified, so its use is safe.
- TM-2001-211221 table digits come from an OCR text layer; spot checks are consistent
  (for example the 128 s and 16 s minimum albedo rows match the high-inclination table on
  the TFAWS slides), but a clean copy should be checked.
- Anodize and low-e alpha/eps: placeholders (ASSUMED).
- ISS and tray view blockage, reflected sunlight from ISS structure, and the temperature
  of nearby structure: not included (see the ISS-environment topic).

---

## 9. Sources

- Anderson, B.J., Justus, C.G., Batts, G.W., "Guidelines for the Selection of Near-Earth
  Thermal Environment Parameters for Spacecraft Design", NASA/TM-2001-211221, Oct 2001.
  NTRS 20020004360. OPENED (text layer of the saved PDF). Used: sections 3.1, 3.3, 3.4.1,
  4.2.1 (SZA correction, Table 4.2.1-1), 4.2.3 (Table 4.2.3-2), 5.3, Table A-2.
- Rickman, S.L., "Introduction to On-Orbit Thermal Environments", TFAWS 2014 short course
  (tfaws.nasa.gov). OPENED (text layer). Used: beta sign convention (slide 97), high-
  inclination pair table (cross-check only).
- AMS-02 collaboration, "Thermal Operation" page (ams02.space). OPENED. Used: port side hot
  at large positive beta.
- AGI STK documentation, beta angle data provider (help.agi.com). SNIPPET. Beta positive
  along the orbit normal r x v.
- Gilmore, D.G. (ed.), Spacecraft Thermal Control Handbook, Vol. 1, 2002, ch. 2 and Howell,
  J.R., A Catalog of Radiation Heat Transfer Configuration Factors: NOT OPENED; cited only
  as the usual home of the plate-to-sphere formula, which was verified numerically here.
