# Review of the orbital heating scoping notes

Reviewed files:
- `thermal_multi_node_sim/research/orbital_heating.md`
- `thermal_multi_node_sim/research/scoping/orbital_heating_scoping.py`
- `thermal_multi_node_sim/research/scoping/orbital_heating_tables.txt`

Role: independent checker. Inputs used: `thermal_multi_node_sim/INPUTS.md`, the three files
above, and NASA/TM-2001-211221 (text layer of the NTRS PDF, see item 6). Nothing else in the
repository was read. The reviewed files were not edited.

Check script (my own, different method): `thermal_multi_node_sim/research/scoping/check_orbital_heating.py`.
Run: `uv run python thermal_multi_node_sim/research/scoping/check_orbital_heating.py`.
It integrates over solid angle at the plate (rays into the Earth disc) instead of over a
surface-cap grid, and it builds the orbit and the ISS body axes in an inertial frame.

Verdict words: CONFIRMED (re-derived and equal), CORRECTED (old and new value given),
UNRESOLVED (cannot be settled from the allowed inputs).

---

## Summary

| Item | Verdict |
|---|---|
| 1. Earth view factors | CONFIRMED (one text error CORRECTED) |
| 2. Eclipse durations and full-sun threshold | CONFIRMED |
| 3. Direct solar per face | CONFIRMED (one formula typo CORRECTED) |
| 4. Beta sign and port sunlit at positive beta | CONFIRMED |
| 5. Albedo treatment | Side = one third of nadir CONFIRMED at beta 0 only; sub-satellite rule CORRECTED |
| 6. TM-2001-211221 parameter sets | CONFIRMED against the OCR text layer; clean-copy check still UNRESOLVED |
| 7. Sink temperatures and single-node range | Arithmetic CONFIRMED; meaning for hardware UNRESOLVED (most likely too cold) |
| 8. Script re-run | CONFIRMED (tables file reproduced byte for byte) |

No numeric table value in the notes was found wrong. The corrections below are to text
statements and to one simplification rule.

---

## 1. Earth view factors at 410 km -- CONFIRMED

My closed form, with H = (R_E + h) / R_s and x = sqrt(H^2 - 1):
- Nadir plate: F = 1 / H^2.
- Side plate (normal perpendicular to nadir): F = (1/pi) [ atan(1/x) - x / H^2 ].
  This follows from the projected-solid-angle integral of a disc of angular radius
  rho = asin(1/H) cut in half by the plate horizon. It is identical to the notes' formula
  at gamma = 90 deg, because 1/2 - asin(x/H)/pi = atan(1/x)/pi.

Hand values for R_s = R_E + 30 km = 6408.14 km, R_E + h = 6788.14 km: H = 1.05930,
H^2 = 1.12212, x = 0.34945, atan(1/x) = 1.2347 rad, x/H^2 = 0.3114. Side
F = (1.2347 - 0.3114)/pi = 0.2939. Nadir F = 0.8912.

Numeric (solid-angle grid 500 x 720):

| Source sphere | nadir | side (port) | side (ram) | zenith | rho (deg) |
|---|---|---|---|---|---|
| R_E + 30 km | 0.8912 | 0.2939 | 0.2939 | 0 | 70.74 |
| R_E only | 0.8829 | 0.2864 | 0.2864 | 0 | 69.98 |

The reported 0.891 / 0.294 / 0 are confirmed. The choice of R_E + 30 km is the one the TM
asks for (section 3.4.1, read). It is worth about 1 percent on nadir and 2.6 percent on a
side face against a bare R_E sphere.

CORRECTED (text only, notes section 2.2): "a plate tilted up to about 19 deg above the
horizontal (gamma up to about 109 deg) still sees Earth".
- Old: Earth view ends at gamma about 109 deg.
- New: Earth view ends at gamma = 90 + rho = 160.7 deg, that is, only when the plate
  normal is within 19.3 deg of zenith. My numeric F at gamma = 110 / 120 / 135 / 150 /
  160 deg is 0.153 / 0.098 / 0.036 / 0.005 / 0.000.
- The notes' own formula ("no view for gamma >= pi/2 + rho") and own table (F = 0.155 at
  110 deg, 400 km) already contradict the sentence. The script is not affected. The model
  builder must not zero the Earth view of faces tilted between 109 and 161 deg.

Small rounding: the notes give rho = 70.8 deg; I get 70.74 deg.

## 2. Eclipse -- CONFIRMED

Sampled inertial orbit (200000 points, cylindrical umbra of radius R_E) against the closed
form. Both agree to 0.01 min.

| h (km) | period (min) | beta 0 | beta 30 | beta 60 | beta 70 | beta 75 | full sun above (deg) |
|---|---|---|---|---|---|---|---|
| 400 | 92.56 | 36.11 | 34.45 | 24.37 | 4.26 | 0 | 70.22 |
| 410 | 92.77 | 36.07 | 34.39 | 24.12 | 0 | 0 | 69.98 |
| 420 | 92.97 | 36.03 | 34.32 | 23.86 | 0 | 0 | 69.75 |

The reported 36.1 / 34.5 / 24.4 / 0 min are the 400 km row. The threshold "about 70 deg"
is confirmed. Note: at 410 km the threshold is 69.98 deg, so beta = 70 deg flips between
4.3 min of eclipse (400 km) and none (410 km). Do not use beta = 70 deg as a test point.

## 3. Direct solar per face -- CONFIRMED

Orbit-average incident direct solar per unit S, +XVV, 410 km, my values (faces named from
body axes, see item 4):

| beta (deg) | ram | wake | port | stbd | nadir | zenith |
|---|---|---|---|---|---|---|
| 0 | 0.2136 | 0.2136 | 0 | 0 | 0.0192 | 0.3183 |
| +30 | 0.1922 | 0.1922 | 0.3146 | 0 | 0.0224 | 0.2757 |
| +60 | 0.1341 | 0.1341 | 0.6411 | 0 | 0.0432 | 0.1592 |
| +75 | 0.0824 | 0.0824 | 0.9659 | 0 | 0.0824 | 0.0824 |
| -75 | 0.0824 | 0.0824 | 0 | 0.9659 | 0.0824 | 0.0824 |

These equal the UNIT table in the tables file to the printed digits (the script prints
0.640 at beta 60, I get 0.641; grid effect). With S = 1414 / 1322 W/m^2 they give the HOT
and COLD rows of notes section 4 (for example ram at beta 0: 302 / 282; port at +75:
1366 / 1277; zenith at beta 0: 450 / 421).

Hand checks: zenith = cos(beta)/pi. Ram = cos(beta) (1 + cos(u_e)) / (2 pi); at beta 0,
cos(u_e) = 0.3423, so 0.2136. Nadir = cos(beta) (1 - sin(u_e)) / pi = 0.0192 at beta 0.
Port = sin(beta) (1 - f_ecl) = sin(75 deg) = 0.9659 at +75 (no eclipse).

The claim "the kickplate facing the orbit normal sees about 0.97 S at |beta| = 75 and the
other sees none" is confirmed for an ideal LVLH attitude with no blockage.

CORRECTED (formula typo, notes section 2.1): ram and wake orbit average.
- Old: S cos(beta) (1 + sin(u_e_offset)) / (2 pi).
- New: S cos(beta) (1 + cos(u_e)) / (2 pi), u_e = eclipse half-angle about orbit midnight.
- The tabulated numbers already follow the new form.

Caveat (not an error): the ISS does not fly an ideal LVLH attitude. A roll or yaw offset
of 5 deg at beta 0 puts about S sin(5 deg)/pi = 37 W/m^2 orbit-average direct Sun on one
kickplate (0 in the tables). With alpha = 0.15 that is about 6 W/m^2 absorbed against
60 W/m^2, about +4 K on the cold sink. The notes list this as ignored (ASSUMED). The
actual offset values are not in the allowed inputs.

## 4. Sign convention -- CONFIRMED (I agree)

Reasoning from body axes and orbit geometry, independent of the notes:
1. +XVV: +X_body = v_hat (forward), +Z_body = -r_hat (nadir).
2. Right-handed body frame: +Y_body = Z x X = (-r_hat) x v_hat = -(r_hat x v_hat) = -h_hat.
3. +Y_body is starboard. So starboard = -h_hat and port = +h_hat.
4. Sanity check with a picture: an observer who flies east with the head toward zenith
   has north on the left hand. Left is port. For a prograde orbit h_hat = r x v points to
   the northern side of the orbit plane. So port = +h_hat. Same result.
5. Beta positive is defined as the Sun on the +h_hat side of the orbit plane
   (beta = asin(s . h_hat)). So positive beta puts the Sun on the port side.

Numeric check in my script: the inertial Sun is placed at elevation +beta toward r x v and
the faces are built from the body axes. Result: mean(s . +Y_starboard) = -0.966 at beta
+75 and +0.966 at beta -75; the port face gets 0.966 S at +75 and the starboard face gets
0. The notes' basis vectors (port = +e_h) are therefore right.

The other-attitude table (notes 1.4) was also re-derived and is correct:
- -XVV: +Y_body = (-r) x (-v) = +h, so starboard goes to +h and ram and wake swap.
- +YVV (+Y on velocity): +X_body = Y x Z = v x (-r) = +h. Ram face goes to +h, wake to
  -h, starboard to ram, port to wake.
- -YVV: +X_body = -h. Ram face goes to -h, port to ram, starboard to wake.

What remains outside this check:
- The definition "positive beta = Sun toward r x v" and "ISS +Y = starboard" are standard,
  but no ISS program document (SSP 30219) was opened by me or by the author. Residual
  risk is low.
- Consequence for the payload, given the owner's belief that the starboard view is
  blocked: at positive beta the open-view port kickplate (Jetson, the larger heat source)
  takes up to 0.97 S continuously. At negative beta the Sun is on the starboard side, and
  whether the starboard kickplate is lit or shaded then depends on the ISS structure, not
  on these tables. The stbd rows at negative beta are an upper bound on direct Sun, not a
  prediction. Both signs of beta must be run and the two kickplates are not
  interchangeable.

## 5. Albedo -- partly CONFIRMED, one rule CORRECTED

Own integration (solid angle, Lambertian sphere at R_E + 30 km, unit S and unit albedo,
no SZA correction, 410 km). "Sub-sat rule" = F x max(0, cos(sub-satellite SZA)).
"Centroid rule" = F x max(0, cos(SZA at the view centroid)), centroid 4.52 deg of Earth
central angle from the sub-satellite point toward the face normal (I confirm the 4.5 deg).

| beta | face | exact orbit avg | sub-sat rule | error | centroid rule | error |
|---|---|---|---|---|---|---|
| 0 | nadir | 0.2831 | 0.2837 | +0.2 % | 0.2837 | +0.2 % |
| 0 | ram | 0.0933 | 0.0935 | +0.2 % | 0.0935 | +0.2 % |
| 0 | port | 0.0931 | 0.0935 | +0.5 % | 0.0932 | +0.1 % |
| 30 | port | 0.0865 | 0.0810 | -6.4 % | 0.0866 | +0.1 % |
| 30 | stbd | 0.0750 | 0.0810 | +8.0 % | 0.0750 | +0.1 % |
| 60 | nadir | 0.1424 | 0.1418 | -0.4 % | 0.1418 | -0.4 % |
| 60 | ram | 0.0470 | 0.0468 | -0.5 % | 0.0468 | -0.5 % |
| 60 | port | 0.0572 | 0.0468 | -18.2 % | 0.0571 | -0.2 % |
| 60 | stbd | 0.0372 | 0.0468 | +25.7 % | 0.0370 | -0.5 % |
| 75 | nadir | 0.0752 | 0.0734 | -2.4 % | 0.0734 | -2.4 % |
| 75 | ram | 0.0250 | 0.0242 | -3.0 % | 0.0242 | -3.0 % |
| 75 | port | 0.0369 | 0.0242 | -34.3 % | 0.0364 | -1.3 % |
| 75 | stbd | 0.0146 | 0.0242 | +66.1 % | 0.0140 | -3.9 % |

Findings:
- CONFIRMED: the exact values in the tables file (nadir 0.283, side 0.093 at beta 0; port
  and stbd 0.087 / 0.075 at |beta| 30, 0.057 / 0.037 at 60, 0.037 / 0.015 at 75; nadir
  0.075 at 75) equal mine.
- CONFIRMED: side-face albedo is about one third of nadir at beta 0 (ratio 0.329; the
  view-factor ratio is 0.330). At other beta this holds for ram and wake only. For the
  face toward the Sun the ratio rises to 0.40 (beta 60) and 0.49 (beta 75); for the face
  away from the Sun it falls to 0.26 and 0.19.
- CONFIRMED: the centroid rule (notes section 2.3) is within 0.5 percent of the exact
  orbit average up to beta 60. At beta 75 it is 1 to 4 percent low (not stated in the
  notes; unimportant).
- CORRECTED: notes section 7, "can be simplified" item 3, says the closed-form F times the
  cosine of the SUB-SATELLITE SZA is within 0.5 percent for all faces.
  - Old: within 0.5 percent for all faces.
  - New: within 0.5 percent only at beta 0, and for nadir, ram and wake up to beta 60
    (3 percent at beta 75). For port and starboard it is wrong by -6 / +8 percent at
    |beta| 30, -18 / +26 percent at 60 and -34 / +66 percent at 75 (Sun-side face /
    anti-Sun face). Use the centroid rule or the exact sum for the kickplates. The script
    itself uses the exact sum, so no table number changes.
  - Size of the effect: at beta 75 hot (S 1414, a about 0.31 + 0.19) the port albedo is
    about 27 W/m^2 exact against about 18 W/m^2 by the sub-sat rule. That is 1.4 W/m^2
    absorbed at alpha 0.15 and 8 W/m^2 at alpha 0.88. Small for the white candidates.

Accuracy near the terminator (time-resolved, unit S and albedo):
- Well inside the day side the exact value is 0.4 to 0.7 percent below the rule (nadir
  0.996, side 0.993 of the rule at orbit noon), because the mean of the cap normals has
  length 0.996.
- The rule goes to zero at sub-satellite SZA = 90 deg. The exact value does not: a nadir
  plate still receives 0.018 at SZA 90 (2 percent of its noon value 0.888) and reaches
  zero only at SZA = 90 + 19.3 = 109.3 deg. A side face that looks toward the lit side
  receives 0.022 at SZA 90 (7 percent of its noon value); a side face that looks toward
  the dark side reaches 0 at SZA 90 and is far below the rule for several deg before it. So ram and wake are not
  mirror images in time at sunrise and sunset, although their orbit averages are equal.
- Largest instantaneous error of the rule: 0.018 (nadir) and 0.023 (ram, wake) in unit
  albedo flux, both within about 5 deg of SZA 90. With the TM correction (a rises to
  a0 + 0.31 at SZA 90) this is about 15 to 19 W/m^2 incident in the hot case, for a few
  minutes. Absorbed: about 3 W/m^2 at alpha 0.15.
- Energy at SZA above 90 deg: 0.1 to 0.2 percent of the orbit albedo at beta 0, up to
  1.3 percent at beta 60, up to 4.6 percent at beta 75 (Sun-side kickplate).
- Judgment: the rule is adequate for orbit averages and for the 5.5 kJ/K bulk. For
  transients of low-mass parts it mistimes the albedo by a few minutes at each
  terminator, which is negligible for the white candidates and noticeable only for black
  or high-alpha surfaces. The model should use the exact cap sum where it is cheap.

SZA correction: I recomputed the cosine-weighted day-side mean of the quoted polynomial:
0.042, 0.045, 0.050, 0.057, 0.069, 0.087, 0.116, 0.160, 0.224, 0.314 for beta 0 to 90 deg
in 10 deg steps. This reproduces the quoted TM table (0.04 ... 0.31) to its two decimals,
so the four polynomial coefficients and the table are mutually consistent. The script
applies the correction with the sub-satellite SZA for every cap point. That is the same
level of approximation as the sub-sat rule and has no visible effect on the white
coatings.

## 6. Environment parameter sets (NASA/TM-2001-211221) -- CONFIRMED against the text layer

I opened the NTRS PDF (20020004360). It is a scanned document; I read its embedded OCR
text layer. The page images could not be rendered here, so this is the SAME text layer
the author used, not an independent clean copy.

Read in the text layer and equal to the notes:
- Solar constant: hot 1414, median 1367, cold 1322 W/m^2; "an additional +/- 5 W/m^2 could
  be added ... but is not included" (section 3.1).
- Source sphere R_E + 30 km, R_E = 6378.140 km (section 3.4.1).
- SZA correction coefficients C4 = +4.9115e-9, C3 = +6.0372e-8, C2 = -2.1793e-5,
  C1 = +1.3798e-3 and the <c> table 0.04 to 0.31 for beta 0 to 90 deg (my recomputation
  of the last row gives 0.314).
- Table 4.2.3-2, medium inclination: all 21 cold pairs and all 21 hot pairs as quoted in
  notes section 3.2; mean albedo 0.22, mean OLR 234 W/m^2.

Plausibility against my own knowledge of the document: the 1322 / 1367 / 1414 set, the
0.22 / 234 means (0.18 / 246 low and 0.23 / 211 high inclination also appear in the
text), the 16 s extremes near 0.06 / 273 and 0.40 / 151, and the maximum-OLR values near
332 W/m^2 are what I expect. I cannot recall every pair from memory.

Digits I would not trust until a clean copy (or the same table in Gilmore, Spacecraft
Thermal Control Handbook) is checked:
- The albedo values of the cold "minimum OLR" column: 0.34 (896 s), 0.27 (30 min),
  0.30 (90 min), 0.31 (6 hr), 0.25 (24 hr). The sequence is not monotonic, unlike the
  same column of the low-inclination table (0.33, 0.30, 0.25, 0.19, 0.18). In a scanned
  table 0.27, 0.30 and 0.31 are easy to confuse with 0.21, 0.20 and 0.21 or 0.37. The
  90 min pair 0.30 / 200 is the pair that sets every cold result in the notes.
- The row assignment of the HOT table. In the text layer the three columns are shifted
  against the row labels; the notes assigned values by order. The count is 7 values per
  column for 7 rows, so the order assignment is very likely right, but it is an inference.
- OLR third digits in general (for example 239 against 238, 204 against 205).

Sensitivity, so the open digits can be ranked: for AZ-93 in the E5 cold case the albedo
of the minimum-OLR pair carries about 7 percent of the absorbed heat. Changing it from
0.30 to 0.20 moves the single-node result by about -1 K. A 5 W/m^2 change in OLR moves it
by about 0.7 K. The solar constant choice (1322 against 1315) moves it by less than 0.5 K.
None of the doubtful digits can change a conclusion.

Other remarks:
- The pairs are 0.04 / 99.96 percentile extremes. Using a 90 min extreme as an indefinite
  boundary for a body with a 7 h time constant is conservative on both sides, as the
  notes say. The 24 hr pairs (cold 0.25 / 210, 0.20 / 223, 0.19 / 233) would be the
  defensible less-conservative set for a 2 week soak.
- The notes are right not to mix the INPUTS SNIPPET values (0.25 / 0.30 / 0.35, 241) with
  the TM pairs.
- SSP 30425 (the ISS program environment) was not opened by anyone. UNRESOLVED.

## 7. Sink temperatures and single-node range

### 7.1 Arithmetic -- CONFIRMED

Recomputed with my own fluxes (410 km, +XVV, sigma = 5.6704e-8 W/m^2/K^4).

(a) AZ-93 port face, beta 0, cold. Worst pair is minimum OLR (0.30 / 200):
- IR absorbed: 0.91 x 200 x 0.2939 = 53.5 W/m^2.
- Albedo incident: 1322 x (0.30 x 0.0933 + 0.0040) = 42.2 W/m^2 (0.0040 is the
  orbit mean of the SZA-correction part). Absorbed: 0.15 x 42.2 = 6.3 W/m^2.
- Total 59.8 W/m^2. T = (59.8 / (0.91 x 5.6704e-8))^(1/4) = 184.5 K = -88.6 C.
- Notes: -89 C [60]. Confirmed.

(b) AZ-93 single node, case E5, on-facility attitude, beta 0, cold, same pair:
- Incident Sun plus albedo: ram and wake 282.4 + 42.2 = 324.6; port and stbd 42.2;
  zenith 420.8 W/m^2.
- Area weighted over 0.135 m^2: (2 x 0.0225 x 324.6 + 2 x 0.030 x 42.2 + 0.030 x 420.8)
  / 0.135 = 220.4 W/m^2. Times alpha/eps = 0.1648: 36.3 W/m^2.
- IR: 200 x 0.2939 x 0.105 / 0.135 = 45.7 W/m^2 (four side faces see Earth, zenith does
  not).
- T = ((36.3 + 45.7) / 5.6704e-8)^(1/4) = 195.0 K = -78.1 C. Notes: -78 C. Confirmed.

(c) Silver Teflon (0.085 / 0.80), same case: 220.4 x 0.10625 = 23.4; plus 45.7 = 69.1;
T = 186.8 K = -86.3 C. Notes: -86 C. Confirmed.

(d) Case E4, on-facility attitude, beta -75, sunlit starboard face blocked: AZ-93
-95.6 C, silver Teflon -99.7 C (my script). Notes: -96 C and -100 C. Confirmed (the
notes' silver Teflon minimum is a random attitude 7 deg away from this one).

(e) Other spot values from my script against the notes: AZ-93 ram beta 0 -51.8 / -62.2 C
(notes -52 / -62); AZ-93 nadir beta 0 -11.4 / -28.4 C (-11 / -28); AZ-93 zenith beta 75
-137.5 / -139.8 C (-137 / -140); AZ-93 Sun-side kickplate at |beta| 75 -1.4 / -9.7 C
(-1 / -10); silver Teflon port beta 0 -76.9 / -90.4 C (-77 / -90); silver Teflon Sun-side
kickplate at |beta| 75 -21.3 / -30.4 C (-21 / -30). All confirmed.

(f) The NOSUN floor of -103 C: four side faces with Earth IR only give
(200 x 0.2939 x 0.105 / 0.135 / 5.6704e-8)^(1/4) = 168.5 K = -104.7 C; the small albedo
term brings it to about -103 C. Confirmed.

Minor corrections to the surrounding text:
- CORRECTED (notes 6.3): heater effect.
  - Old: "the heater adds less than 0.1 K".
  - New: 12 mW / 0.207 W/K = 0.06 K over 14 days; 24 mW / 0.207 W/K = 0.12 K over 7 days.
  The conclusion (the 4 Wh battery is useless as a bulk heater) stands.
- The time constant "about 7 h" is confirmed: 5.5 kJ/K / 0.207 W/K = 7.4 h.
- The cold numbers use nominal coating values. At the cold tolerance corner of AZ-93
  (alpha 0.13, eps 0.93) the E5 result is -81.5 C, 3.4 K colder than -78.1 C. A cold
  bound should use minimum alpha and maximum eps.

### 7.2 Is the cold bound too pessimistic or too optimistic for the real hardware -- UNRESOLVED

Short answer: the -78 to -100 C range is the answer to the question "isolated, closed,
uniformly coated box in free space above the Earth". It is most likely TOO COLD for the
real hardware by 10 to 40 K, but it is not a guaranteed lower bound, and it should not be
used to rank the kickplate coatings.

Assumptions that make the result too cold (pessimistic):
1. Blocked faces are adiabatic and the rest of the sky is at 0 K. Near the ISS a face
   that does not see space sees structure, and structure radiates. Sensitivity from my
   script, AZ-93 E5 baseline -78.1 C, with Sun and Earth loads unchanged: 10 percent of
   the sky replaced by black structure at -40 C gives -68.8 C; at 0 C gives -61.6 C;
   30 percent gives -53.4 C and -36.9 C. The E4 and NOSUN cases are worse in this
   respect: they remove the Sun (a neighbour or the tray shades the box) and give nothing
   back, although the shading body is itself a warm infrared source.
2. No conduction to the tray. The box radiative conductance is only 0.207 W/K, so any
   real joint competes with it. A link of 0.05 / 0.2 / 1.0 W/K to a tray at -40 C moves
   -78.1 C to -71.0 / -60.6 / -47.9 C; to a tray at 0 C it gives -64.2 / -44.6 /
   -19.0 C. A bolted plate-to-tray interface is likely to be well above 0.2 W/K.
3. Extreme environment held forever: 0.04 percentile 90 min minimum-OLR pair, cold solar
   constant, constant worst beta. Worth a few K.
4. Ideal attitude with exactly zero Sun on both kickplates at beta 0 (item 3 caveat).
   Worth about 4 K.

Assumptions that can make the result too warm (optimistic), so it is not a true bound:
1. The tray is treated as neither a heat sink nor a view blocker toward the Earth. If the
   tray or the mounting plate is itself a large, high-emittance surface that looks at
   zenith, it is colder than the box (white zenith sink -86 to -140 C in notes section 5)
   and pulls the box down: the same 0.05 / 0.2 / 1.0 W/K link to a tray at -100 C gives
   -82.5 / -89.3 / -96.7 C. A tray that lies between the box and the Earth also removes
   the Earth IR on the side faces, which is 56 percent of the absorbed heat in the AZ-93
   E5 case (45.7 of 82.0 W/m^2). The NOSUN case keeps full Earth IR on all five faces, so
   -103 C is not a floor.
2. Nominal coating values (3 K, see 7.1).
3. During the transfer on the arm the tray is not attached to the station. Then
   "structure warms the box" is weaker than at the worksite.

Assumptions that distort the result in an unknown direction:
1. Mounting plate. If the SNIPPET size (0.45 m x 0.24 m) is right, the plate has
   0.108 m^2 per side. Its exposed top, about 0.078 m^2 after the 0.030 m^2 footprint, is
   comparable to the whole exposed box (0.105 to 0.135 m^2), and it is conductively tied
   to the kickplates. In the unpowered equilibrium the temperature is the area-weighted
   mix of the face sinks, so the plate finish (OPEN in INPUTS) counts about as much as
   the kickplate coating. A bare or conversion-coated plate (alpha/eps above 1) warms the
   assembly in sunlit attitudes; a white plate cools it. The plate mass also lengthens
   the 7 h time constant.
2. Open cavity. The aperture behaves as a surface with effective emittance and effective
   solar absorptance both well above the wall values. In shadow it adds a strong radiator
   (colder); when the Sun enters it adds a strong absorber (warmer). It also exposes the
   lenses and cameras, which have little mass, directly to the environment, so their
   orbit swing is larger than the +/- 1 K of the bulk. The notes say the cavity is not
   modeled; INPUTS section 3.3 says it must be.
3. Uniform coating. Only the kickplates carry the candidate coating: 0.060 m^2 of 0.135
   m^2, less after the blocked areas. The coating effect in the table rows is overstated
   by a factor of 2 or more; the notes say this in words in section 6.3.
4. Isothermal node. Acceptable when unpowered. The lenses are tied to the backstop by the
   strap and follow the bulk.

What can be stated safely:
- Any credible correction that keeps the box unpowered and mostly viewing space leaves
  the bulk far below the -20 C lens limit. The statement "the off-facility cold case does
  not close with kickplate coating alone" is robust.
- The numbers that decide the off-facility case are the tray temperature, the
  plate-to-tray conductance, and the view to structure, not the kickplate coating. With a
  tray at 0 C the box needs about 1 W/K or more to stay near -20 C.
- Present the -78 to -100 C values as "free-space reference", not as "cold bound".

## 8. Script re-run -- CONFIRMED

`uv run python thermal_multi_node_sim/research/scoping/orbital_heating_scoping.py` ran in
about 18 s. Console output: VF nadir 0.8912, side 0.2939, zenith 0.0000; bounds AZ-93 E5
-78..-31, E4 -96..-21, NOSUN -103; AgFEP E5 -86..-40, E4 -100..-32, NOSUN -103; and the
other four rows as in notes section 6.2. I saved a copy of the tables file before the run
and compared after: no difference (byte for byte, fixed random seed). The numbers in
`orbital_heating.md` sections 2.2, 4, 5 and 6.2 that I compared equal the tables file.

Code remarks (no numeric effect found):
- `face_fluxes` and `orbit_geometry` are correct. Albedo is computed while the satellite
  is in umbra too, but the visible cap is fully dark there (umbra entry at 110 deg from
  noon, cap half-angle 19.3 deg), so nothing is added.
- The label of the approximation check says "F*max(0,c.s)*lit" but no `lit` factor is
  applied. For the same reason this is harmless.
- The approximation check uses the view CENTROID, while notes section 7 describes the
  SUB-SATELLITE rule. This mismatch is the source of the item 5 correction.
- Single-node cases use one albedo/OLR pair for all faces (physically paired), while the
  per-face sink tables use the worst pair per cell. Both are stated in the notes.

---

## Additional observations (outside the eight items)

1. Face naming on-facility. The notes label the nadir face "mounting plate" (normal
   -e_r) and treat zenith as a free face. INPUTS says "mounting plate normal: nadir",
   "the lenses see the Earth the whole time", and "only port, ram and wake see deep
   space" (zenith is not listed). These three statements fit better with a payload that
   hangs from a nadir-facing carrier surface, with the plate on its zenith side and the
   open aperture toward nadir. The flux tables are per LVLH direction and stay valid, but
   which payload face owns the "nadir" and "zenith" rows must be confirmed with the
   owner. UNRESOLVED.
2. The port view. The notes take the port kickplate view as unobstructed. Whether
   outboard truss elements and solar arrays block or reflect into the port view at ELC-3
   is not in the allowed inputs. It belongs to the ISS-environment topic. UNRESOLVED.
3. Test point beta = 70 deg sits on the full-sun threshold (item 2). Prefer 65 and 75.

## List of corrected values

| Where | Old | New |
|---|---|---|
| Notes 2.2, Earth-view limit of a tilted plate | gamma up to about 109 deg | gamma up to 160.7 deg (90 + rho) |
| Notes 2.2, rho at 410 km | 70.8 deg | 70.74 deg |
| Notes 2.1, ram/wake orbit average | S cos(beta) (1 + sin(u_e_offset)) / (2 pi) | S cos(beta) (1 + cos(u_e)) / (2 pi) |
| Notes 7, sub-satellite albedo rule accuracy | within 0.5 percent, all faces | 0.5 percent at beta 0 only; port/stbd -6/+8 percent at 30, -18/+26 percent at 60, -34/+66 percent at 75 deg; use the centroid rule |
| Notes 6.3, battery heater effect | less than 0.1 K | 0.06 K (14 days) to 0.12 K (7 days) |
| Notes 6.2 and 6.3, name of the -78 to -100 C range | cold bound | free-space reference; not a bound in either direction |
