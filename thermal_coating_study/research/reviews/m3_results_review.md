# M3 results review

Scope: `RESULTS.md`, `results/tables/`, `results/summary.json`, `results/figures/`,
`tcs/design_search.py` (S6), `tcs/duty_cycle.py` (S7). Reviewer scripts and their outputs
are in `research/scoping/m3_checks/` (list in section 6). No file other than this one and
the reviewer scripts was written. Nothing under `results/` was changed. Tests: 207 passed
(one run).

## 1. Verdict

REVISE BEFORE RELEASE. The model, the solver and the tables are sound: every number I
recomputed from the `tcs` API reproduces the tables (S6 margins to 1e-4 K for 113 designs,
S7 sustainable duty to 0.0003, energy balance closed to 0.03 percent, time step converged
to 0.007 K). The kickplate answer (AZ-93, thermal tie with silver Teflon) and the
off-facility answer stand. The text of `RESULTS.md` does not yet match the tables in three
places that change a recommendation or a headline number (3 blockers), and about a dozen
quoted numbers are wrong or mislabeled (should-fix). The main conclusions that survive:

- Kickplate finish is not a thermal lever (confirmed, less than 1 K).
- Strap and plate area close the hot case at nominal (confirmed).
- Off-facility unpowered: no finish keeps the lenses above -20 C (confirmed, inside the
  anchors).

The conclusions that do not survive as written:

- "25 W in eclipse brings the camera to -5 C" (true for the baseline only).
- "Best strap-as-built design: 38 percent, 0.06 m^2" (a better design exists: 43 percent,
  0.078 m^2, and the named one fails lens survival at the cold corner).
- "Lens survival holds at 10 W idle" (not at the cold corner for BEST_STRAP_ASBUILT; the
  duty study did not run the governing cold beta).

## 2. BLOCKER findings

### B1. The eclipse heater mode does not work for four of the five tuned designs

Text: Answer 5 ("or the Jetson at 25 W through eclipse") and the section 2 row "Jetson in
eclipse | 25 W before imaging in the cold case | Brings the visible camera to -5 C at or
soon after eclipse exit".

Evidence: `results/tables/s7_duty_runs.csv`, case C-COLD, node `vis_camera`, limit kind
`min_turn_on`, duty 0, `jetson_sun_w` 10, `jetson_eclipse_w` 25.

| Design | Orbit minimum at beta -60, C (cold / nominal / hot corner) | `warmup_after_eclipse_s` |
|---|---|---|
| BASELINE | -6.4 / -5.8 / -3.9 | 291 / 167 / 0 s (0 to 4.8 min) |
| BEST_COATINGS_ONLY | -8.7 / -9.5 / -8.0 | 783 / 1273 / 440 s (7 to 21 min) |
| BEST_STRAP_ASBUILT | -14.8 / -14.5 / -12.2 | NaN (never reaches -5 C) |
| BEST_MIN_PLATE | -12.0 / -11.3 / -9.3 | NaN |
| BEST_BALANCED | -12.6 / -11.6 / -9.8 | NaN |
| BEST_HOT | -14.1 / -13.1 / -11.3 | NaN |

At beta -75 there is no eclipse, so the mode adds no power: the camera stays at -8.5 to
-18.0 C for every design (same table). The mode therefore works only for the baseline
hardware and, slowly, for BEST_COATINGS_ONLY. The designs that the document recommends
(plate plus strap) need continuous power: 15.8 to 21.9 W for the 0.8 W/K designs and 20.2
to 23.9 W for BEST_STRAP_ASBUILT (`s7_cold_jetson.csv` plus my scan, finding S3). Section 5
bullet 4 is worded correctly (baseline only); Answer 5 and the recommendation row are not.

Correction: delete the row or restate it as "Jetson 16 to 24 W continuous before imaging
in the cold case (design dependent)"; state that the eclipse-only heater mode is enough for
the baseline hardware only and does nothing at high beta.

### B2. The two-stage search missed the best strap-as-built design (Answer 4 is wrong)

Text: Answer 4 ("the best design holds 38 percent duty at nominal (18 to 55 percent over
the corners) and needs 0.06 m^2 of plate"), the BEST_STRAP_ASBUILT row of the table.

Evidence: `research/scoping/m3_checks/s6_exhaustive_cyclic.py` solved the cyclic hot and
cold cases for all 240 designs of the sub-factorial that every winner shares (silver Teflon
over the Jetson, black assembly, no heat pipe), not only the stage-1 candidates. Output:
`s6_exhaustive_cyclic.csv`. The 113 designs that S6 stage 2 also solved agree to 1e-4 K.

- Design `P:az93|S:silver_teflon_10mil|J:silver_teflon_10mil|C:black_anodize|A:black_anodize|V:az93|A_pl:0.078|G:rated|HP:0`
  (not in stage 2): hot margin -2.75 K at beta 15, cold lens margin +1.23 K at beta -45.
  The AZ-93 / AZ-93 twin: -2.78 K / +1.28 K.
- BEST_STRAP_ASBUILT (polished cavity, 0.06 m^2): -4.39 K / +0.02 K.
- Sustainable duty of the missed design (`missed_asbuilt_design.py`, one window, 10
  percent duty grid, betas -75 to 75, worst limited node): 0.59 / 0.43 / 0.24 (cold /
  nominal / hot corner), governed by the visible camera at beta 15. The same script gives
  0.544 / 0.384 / 0.184 for BEST_STRAP_ASBUILT (table: 0.545 / 0.382 / 0.182), so the
  method is a valid control.
- Cold case of the missed design over all 13 betas and 3 corners (`missed_asbuilt_cold.py`):
  worst lens margin +0.35 / +1.23 / +2.34 K (cold / nominal / hot corner), always at
  beta -45. It also has a black cavity, so its unpowered warm-side lens is near 23 C
  instead of 46 C (`s6_search.csv`, `off_lens_max_c`).

Cause: `_stage2_candidates` fills the as-built quota with the top 6 designs per plate area
by STEADY hot margin. The steady screen prefers the polished cavity; at 0.078 m^2 all six
are polished-cavity designs (three of them heat-pipe duplicates) and all six fail
`cold_ok` (cold margin -0.66 to -0.85 K), so
S6 holds no cold-ok as-built design at 0.078 m^2 at all (`s6_search.csv`: stage 2,
`G:rated`, `A_pl:0.078`). The cold filter of stage 1 (steady margin >= -2 K) cannot see
this, because the steady cold margin is 2.5 to 4.6 K better than the cyclic one.

Correction: Answer 4 becomes "43 percent at nominal (24 to 59 percent over the corners),
with 0.078 m^2 of plate and a black cavity". Replace the named design, or run stage 2 on
the full sub-factorial (240 designs, 16 cyclic runs each, took about 6 minutes on 8
workers here). Other roles
are not affected: for the 0.5 and 0.8 W/K straps the best cold-ok margin per plate area
is identical in the exhaustive run and in S6, and BEST_HOT, BEST_BALANCED, BEST_MIN_PLATE
and BEST_COATINGS_ONLY remain the best of their role. Two feasible designs were also
missed (0.5 W/K, 0.06 m^2, black cavity: hot +0.59 / +0.61 K, cold +1.72 / +1.83 K); they
matter for S10 below.

### B3. Lens survival at 10 W idle fails at the cold corner for BEST_STRAP_ASBUILT; the duty study did not run the governing cold beta

Text: Answer 5 ("lens survival (-20 C) holds if the Jetson idles at 10 W"), section 2 row
"Jetson idle power 10 W", section 5 bullet 2 ("tuned designs 5.8 to 9.8 W (corners and
betas -60, -75)").

Evidence: `duty_study` takes the cold betas from `ds.cold_betas` (-75) plus the STEADY
worst beta (-60). The cyclic worst beta of the lens is -45 or 0 for every design
(`s6_search.csv` `cold_beta_deg`: 74 designs at -45, 149 at 0; exhaustive run: 106 / 134;
no other beta governs, including -30, -15, +15, +30). `cold_beta_scan.py` solved C-COLD
(instrument off, Jetson 10 W) for the six named designs, three corners, all 13 betas
(`cold_beta_scan.csv`, 264 runs, all converged):

| Design | Worst lens margin K, cold / nominal / hot corner (beta) | Jetson W for lens -20 C, cold corner, worst beta | Jetson W for camera -5 C (orbit minimum), same point |
|---|---|---|---|
| BASELINE | +6.17 (0) / +6.88 (0) / +7.40 (0) | about 6.5 (extrapolated) | 15.0 |
| BEST_COATINGS_ONLY | +3.83 (0) / +3.48 (-45) / +3.86 (-45) | 7.7 | 16.9 |
| BEST_STRAP_ASBUILT | -0.28 (0) / +0.02 (-45) / +1.50 (-45) | 10.2 | 23.3 |
| BEST_MIN_PLATE | +0.93 (0) / +0.88 (0) / +1.37 (0) | 9.4 | 19.8 |
| BEST_BALANCED | +1.40 (-45) / +2.01 (-45) / +2.93 (0) | 9.0 | 20.1 |
| BEST_HOT | +0.21 (-45) / +0.83 (-45) / +1.85 (0) | 9.8 | 21.9 |

BEST_STRAP_ASBUILT is below -20 C at the cold corner at betas -45, -30, -15 and 0 (-0.07
to -0.28 K). The size is small against the model uncertainty, but the document applies no
margin and states the criterion as raw margin >= 0, so the statement "holds" is false for
one named design, in the unsafe direction, on a survival limit. `cold_ok` is also decided
at the nominal corner only and at a margin (0.02 K) equal to the cyclic tolerance (0.02 K).

Correction: add betas -45 and 0 (or the whole grid) to the S7 cold case; restate the
range as "tuned designs 5.8 to 10.2 W"; say that lens survival at 10 W holds with +0.2 to
+3.9 K at the worst corner for four tuned designs and fails by 0.3 K for BEST_STRAP_ASBUILT
(which B2 replaces: its replacement holds +0.35 K at the cold corner). Recommend an idle
floor above 10 W, or state 10 W as marginal.

## 3. SHOULD-FIX findings

S1. Clear anodize "up to 26 K worse at the hot corner" (Answer 1). `s2_design_summary.csv`,
B-HOT, HOT corner worst margin: clear anodize -43.0 K against AZ-93 -28.5 K = 14.5 K
(15.1 K against silver Teflon). Correct to "about 15 K". The nominal "6 to 7 K" is right
(6.7 / 7.3 K).

S2. "The steady-state margin is 8 to 19 K better than the cyclic margin" (section 3).
`s6_search.csv`, `hot_margin_steady_c - hot_margin_c` over the 223 stage-2 designs: 6.2 to
11.3 K (mean 9.0; as-built strap 11.1 to 11.3, 0.5 W/K 8.8 to 9.4, 0.8 W/K 6.2 to 8.8).
Baseline 8.2 K. The steady and cyclic governing betas also differ (steady: 75 for 1280 of
1920 designs; cyclic: 15 for 205 of 223).

S3. Cold-case numbers in Answer 5 and section 5 (`s7_duty_runs.csv`, `s7_cold_jetson.csv`,
`cold_beta_scan.csv`):
- "1 to 3.5 K of raw margin for the tuned designs": 0.0 to 3.5 K at nominal (section 5 and
  the table already say +0.0); -0.3 to +3.9 K over corners (B3).
- "it sits at -12 to -14 C": the baseline is at -10.8 to -12.4 C (nominal, negative
  betas); the tuned designs are at -13.1 to -18.9 C at nominal and -8.0 to -19.9 C over
  corners and betas. `results/figures/README.md` says "-15 to -18 C"; the two files
  disagree.
- "14 to 24 W of continuous Jetson power": 12.3 to 23.9 W over corners in
  `s7_cold_jetson.csv` (13.6 to 23.9 W at nominal).
- Baseline lens "5.0 to 6.3 W": 3.5 to 6.3 W in the table over corners (5.0 to 5.8 W
  nominal), about 6.5 W at the true worst beta. Tuned "5.8 to 9.8 W": 2.8 to 9.75 W in the
  table, up to 10.2 W at the true worst beta.
- Baseline camera "13.6 to 14.6 W": 12.3 to 14.6 W in the table, 15.0 W at beta 0, cold
  corner. "0.8 W/K designs 15.8 to 21.6 W": up to 21.9 W.
- "At 20 W constant the tuned designs ... reach it within 17 min": 16.5 min is BEST_HOT,
  cold corner, beta -60 only; no warm-up exists at beta -75 (no eclipse).

S4. "The lenses and motor lag and swing 5 to 15 K per orbit" (section 4).
`s7_duty_runs.csv`, B-HOT, ONE, duty 0.5, nominal, `t_max_c - t_min_c`: visible lens barrel
4.4 to 16.8 K, lens front 5.1 to 14.2 K, SWIR lens 6.9 to 21.8 K, motor stator 17.3 to
21.6 K (visible camera 12.3 to 25.4 K). The motor does not lag; it swings as much as the
camera (fig13).

S5. Pattern gains (section 4). `s7_sustainable.csv`, nominal: baseline +3.2 (TWO) / +5.5
(FOUR) points; as-built-strap designs +4.6 to +6.8; 0.8 W/K designs +0.6 to +1.7 and 0 for
BEST_HOT (already at the sunlit cap). Correct "1 to 2 points" to "0 to 2 points". "Matters
little" is true for the 0.8 W/K designs only: for the as-built strap the gain is 18 to 30
percent of the duty.

S6. BEST_HOT sustainable duty "0.62" (table) and "the sunlit arc (62 percent)" (Answer 3).
The minimum over betas is 0.611 at beta 0 (the sunlit cap there); 0.615 is the cap at
beta 15. Section 4 itself says 61 percent at beta 0. BEST_BALANCED at the cold corner is
0.61 for the same reason.

S7. Jetson face and assembly rows of section 2.
- "black there costs about 4 K of hot margin (steady)": 3.9 K is steady best-against-best;
  the paired steady mean is 4.7 K (0.7 to 7.0 K). Section 3 says only cyclic results are
  used. Cyclic values: 3.8 K on the baseline (`s2_design_summary.csv`, JETSON_FACE_ST10
  -13.81 K against -17.58 K); 1.4 K paired on the 0.078 m^2 / 0.8 W/K designs (4 pairs);
  1.5 K in the section 3 lever list (+3.6 against +5.1). Quote the cyclic numbers and the
  design they belong to. No black-Jetson design passes `cold_ok`.
- "A low-emittance assembly costs about 20 K": 22.3 K at nominal, 10.5 K at the cold
  corner, 40.6 K at the hot corner (`s2_design_summary.csv`, LOW_E_ASSEMBLY). A
  low-emittance assembly never reached stage 2 of the search.

S8. Mount row of section 2. "Heat into the facility stays below 1.1 W conducted" is the
nominal baseline; the hot corner is 1.30 W, and 3.1 to 3.7 W including radiation to the
mount plane. "A 1 W/K mount conducts 7 to 9 W": 6.3 / 6.5 / 9.6 W at the governing beta
and 8.9 / 9.0 / 9.6 W as the maximum over betas (cold / nominal / hot corner). "Tuned
designs are below 0.8 W conducted": the values are +0.76, +0.10, -0.30, -0.14, -0.17 W
(`s6_top.csv`); three are negative, that is, heat flows from the facility into the
payload. Say so.

S9. Off-facility section.
- "The tuned on-facility designs are 2 to 7 K colder ... (-74 to -79 C coldest lens)":
  `s6_search.csv` `off_lens_min_c` gives -71.6 to -79.1 C for the five named designs
  against -68.0 C for the baseline on the same attitude set, that is 3.6 to 11.1 K colder.
- "a bare-metal tray in sun can drive the lens to 87 to 133 C in the screening
  (`s1_screening.csv`...)": the numbers are in `s3_maps.csv`, study S3vi, case A-OFF-WARM
  (chromate 88.5 to 132.5 C, polished or VDA 86.9 to 118.2 C). `s1_screening.csv` and
  fig08 show 67.5 C (cold environment). Fix the citation.
- "taped faces reach -69 to -76 C when unpowered" (Answer 1): traceable to fig01 only
  (axis-aligned set; ST10 -69, BEST -76). The survey coldest node for the silver Teflon
  set is -73.5 C (nominal, no tray) to -82.3 C (cold corner, tray). The conclusion (far
  below the -40 C adhesive rating) is unchanged; cite a table.
- Warm side: "the warmest lens is 37 C (AZ-93, nominal)" omits the baseline hot corner:
  51.7 C without a tray and 71.2 C on the default clear-anodize tray (3 percent of runs
  above 60 C, `s4_distribution.csv`, fig06b). The 60 C lens limit is exceeded by the
  baseline itself, not only by a low-emittance cavity.

S10. Lever list of section 3 (`lever_summary`) takes the best margin over ALL stage-2
rows, including designs that fail `cold_ok`. The +5.1 K designs fail lens survival at
10 W. Among cold-ok designs (`s6_search.csv`, confirmed by the exhaustive run): strap as
built / 0.5 / 0.8 W/K = -4.4 (-2.75 with B2) / +2.5 / +4.3 K; plate 0 / 0.02 / 0.04 /
0.06 / 0.078 m^2 = -6.3 / -2.1 / +0.95 / +3.2 / +4.3 K; cavity black +4.3, polished
+3.2 K. Note also that a 0.5 W/K strap closes the hot case among cold-ok designs with
0.06 m^2 (+1.44 K with a polished cavity but only +0.10 K cold margin; +0.6 K hot and
+1.8 K cold with a black cavity, not in stage 2) or 0.078 m^2 (+2.46 K, black cavity). Answer 3
presents only 0.8 W/K; the smaller strap change is the lower-risk request to the owner
(open item 2 asks for "3 to 5 times").

S11. "The visible camera is the limiting part in every design and corner" (section 2).
`s7_sustainable.csv`: the motor stator governs BEST_MIN_PLATE at the hot corner at betas
-75 and -60. At the hot corner at the sustainable duty the motor has about 0 K of margin
over betas for BEST_BALANCED, BEST_HOT and BEST_MIN_PLATE (-0.0 / -0.1 / -0.3 K) and at
50 percent duty the baseline motor is at 80.8 C (-10.8 K). Section 3 says "inside their
limits at nominal" without the hot-corner result. Add the motor as the second limiting
part.

S12. Risks present in the tables and absent from the text.
- On-facility, unpowered, cold: lens -29.0 C (nominal) and -31.1 C (cold corner), below
  -20 C at every beta up to +45 (`s4_on_facility_unpowered.csv`). `RESULTS.md` uses this
  only as the start of the first power-on. Any power loss on the facility is a lens
  survival violation; it belongs in the answers and in the requests to the facility.
- The first power-on times are for BASELINE and the earlier BEST only; no S6 winner was
  run (`s5b_power_on.csv`).
- Polished-cavity winners (BEST_COATINGS_ONLY 44.7 C, BEST_MIN_PLATE about 28 C warm-side
  lens at nominal) have no hot-corner off-facility value; the only hot-corner value with a
  low-emittance cavity is 74.2 C (LOW_E_CAVITY).
- The 80 C plate limit under the Jetson and the Jetson die are never mentioned: margins
  are >= 24.8 K and >= 23 K at the sustainable duty in all corners (`s7_duty_runs.csv`).
  One sentence closes the item.
- Answer 3 heading says a design "holds 50 percent duty"; no design holds 50 percent at
  the hot corner (best 47 percent). The numbers are given, the bold text should carry
  "at nominal".

## 4. NOTES

N1. S6 logic as documented: `cold_ok`, `hot_ok_at_ref_duty`, `feasible`,
`balanced_score_c`, `rank`, both Pareto flags and the role selection recomputed from
`s6_search.csv` and match. Stage-2 hot betas (0, 15, 30, 75 plus steady worst) and cold
betas (-75, -60, -45, 0 plus steady worst) contain the true governing betas: in the
exhaustive run with hot betas -75, -15, 0, 15, 30, 45, 60, 75 and cold betas -75 to +30
the hot case governs at 15 (196), 30 (24) or 0 (20) and the cold case at 0 or -45; no
`cold_ok` flag changes. Hot and cold case definitions are the S2 builders (`b_hot_spec`,
`c_cold_spec`). Docstrings of `design_search.py` say 3840 designs; the factorial has 1920.

N2. S7 logic: schedule correct (window centred on orbit noon, clipped to the sunlit arc;
mean internal power 32.500 W by hand and in the model at duty 0.55); two independent code
paths (`duty_case` and the S2 schedule with imaging minutes) give the same peak to 0.001 K;
worst margin is monotonic in duty in all 138 one-window groups, so linear interpolation on
a 2.5 percent grid is safe; no non-converged run. Duty sweeps exist at betas 0, +-30,
+-60, +-75 plus the governing beta only; beta 15 is covered only because it governs at
nominal.

N3. Independent spot check (`duty_spot_check.py`), BEST_BALANCED, B-HOT, nominal, beta 15,
one window: visible camera peak 44.338 C at duty 0.550, 44.988 C at 0.569, 45.196 C at
0.575, 46.074 C at 0.600. Crossing of 45 C at duty 0.5693 (table 0.569). Time step 15 s
with tolerance 0.005 K: 44.335 / 45.192 C; 7.5 s: 45.189 C.

N4. Conservation. Cycle energy balance of the same runs: load 67.108 W, rejected 67.121 W,
stored +0.007 W, imbalance -0.020 W (relative 2.9e-4). Steady balance: fig07 shows 59.0 W
out for 59.1 W in (B-HOT) and 25.6 / 25.6 W (C-COLD).

N5. Is the hot governing beta of 15 deg physical? Yes. With a low-absorptance face over
the Jetson the direct-Sun penalty of the port side at beta 75 (about 0.7 x 1414 W/m^2 x
0.009 m^2, near 9 W on a black face) disappears. What remains is the camera, a small mass
behind a weak link, whose peak is quasi-steady at imaging power above the structure
temperature at the end of the window. At low beta the single noon-centred window overlaps
the peak of Earth infrared and albedo and the orbit-average absorbed flux on the
nadir-side faces is highest; 15 deg beats 0 because the eclipse is slightly shorter while
the Earth loads are nearly the same. The steady screen averages the camera power over the
orbit and so under-weights the strap and the timing; this is why its governing beta (75)
and its ranking of the cavity finish differ from the cyclic ones (finding B2).

N6. Is "splitting windows helps little" physical? Partly. With the as-built strap the
camera rise above the structure is large (time constant of minutes) and relaxes between
windows, so 2 or 4 windows gain 5 to 7 points. With 0.8 W/K the camera follows the slow
structure, whose time constant is longer than the orbit, so only the mean power counts and
the gain is 0 to 2 points. Every-second-orbit imaging is worse for the same reason. The
statement should carry this split (S5).

N7. Cold case plausibility: camera near -12 C at 10 W idle. Internal 11.1 W plus 14.4 W
absorbed against about 0.25 m^2 of high-emittance area, facility at 0 C behind a 0.05 W/K
mount, starboard sink at -50 C; the camera is unpowered and follows the structure
(fig07 bottom, fig14b). Jetson power is applied to the Jetson node at all times with the
EPS loss; interpolation of the minimum power is on a monotonic, near-linear curve
(1.6 to 1.8 K per W, `cold_beta_scan.csv`). Plausible.

N8. Anchors. Off-facility coldest lens -72.6 C (nominal) to -79 C (tray, cold corner),
coldest node -82 C: above the free-space lower envelope (-78 to -103 C). Clear anodize:
coldest -66.6 C, median -39.9 C, inside the -45 to -83 C anchor for an anodized box.
On-facility unpowered -29 to -31 C, near the -34 C anchor of a small exposed experiment.
Mirror symmetry: `tests/test_boundaries.py::test_mirror_symmetry` passes and fig06c is
mirror-symmetric in beta row pair by row pair (for example aa18 / aa19: -68, -51, -42, -7,
18 against 18, -7, -42, -51, -68).

N9. Oddity (a), bare-metal tray gives a lens at 87 to 133 C: physical for the assumed
boundary, not a numerical artifact. The tray is one isothermal 1 m^2 node with both faces
at absorptance / emittance near 4 to 5, Sun-normal at beta -75, with no other sink; such a
plate reaches about 490 K alone and feeds 3 to 88 W into the payload through the mount
(`s3_maps.csv`, S3vi, `q_facility_conducted_w` -3.2 to -88.5 W). Polished and VDA trays
give identical results because their nominal properties are identical (0.14 / 0.03 in
`tcs/finishes.py`). The boundary is unrealistic, as the text says.

N10. Oddity (b), clear-anodize tray gives a warm lens of 38.6 to 39.1 C whatever the
conductance: physical coincidence, not an artifact. In that attitude the equilibrium
temperature of the clear-anodize tray almost equals that of the payload plate, so the
mount carries 0.03 to 0.49 W over 0.03 to 10 W/K (`s3_maps.csv`, S3vi, A-OFF-WARM). For
the other finishes the flow changes with conductance as expected (AZ-93 tray +1.2 to
+16.2 W out of the payload, black -0.7 to -14.0 W, chromate -3.3 to -88.5 W).

N11. Off-facility section against INPUTS: consistent. The owner statements are applied to
the on-facility case only; the survey is orientation-agnostic (224 attitudes, all betas),
stowed, unpowered, new finishes, with and without the assumed tray. The two shares
(per orientation at its worst beta; per orientation-beta run) are labeled correctly in the
text and match `s4_distribution.csv` and `s4_cold_tail.csv`.

N12. Disclosed limits that I checked and found fairly stated: the search ranked at the
nominal corner only (section 7); silver Teflon stood in for the low-absorptance Jetson
finish and AZ-93 there was not run (section 2); the strap is a hardware change on a link
to the rotating assembly (open item 2); specular and adhesive flags of silver Teflon
(Answer 1).

N13. fig08 shows that the mount conductance is a strong hot-case lever (5 W/K lowers the
steady camera by about 11 K). It is excluded by the heat-sink rule; one sentence in
section 7 would tell the reader that the isolation costs margin.

## 5. Figures

All cited PNG files exist and open. Limit lines and units are present in every figure.

| Figure | Shows what the text says | Remarks |
|---|---|---|
| fig01 | yes | Source of the -69 / -76 C tape values (S9) |
| fig02 | yes | Black-anodize band box runs past the map edge; contour labels faint |
| fig03 | yes | Motor hot-corner band above 70 C is visible; not in the text (S11) |
| fig04 | yes | Lens bump near eclipse entry is direct Sun below the local horizontal |
| fig06a | yes | Title says "share of orientations"; the axis and the table are per (orientation, beta) run. Could mislead; the text is labeled correctly |
| fig06b | yes | Shows the baseline hot corner on the tray up to 71 C (S9) |
| fig06c | yes | Mirror-symmetric (N8) |
| fig06d | yes | Lines join 4 tabulated crossings, as the caption says |
| fig06e | yes | Supports N9 and N10 |
| fig07 | yes | Right panel titles are cut off at the right edge |
| fig08 | yes | Tray-finish bar is 67.5 C (cold environment), not the 87 to 133 C quoted from it; labels overlap the "margin = 0" line in the right panel |
| fig09 | yes | Baseline and earlier BEST only; lines join two points |
| fig10a | yes | |
| fig10b | partly | "Best achievable" cyclic points include designs that fail the cold criterion (S10); the paired panel is steady only |
| fig10c | yes | Hollow markers show the cold failures correctly; lacks the missed as-built design (B2) |
| fig11, fig12 | yes | fig12 as-built bar changes with B2 |
| fig13a, b, c | yes | BEST_HOT sustainable trace lies on the clipped 75 percent trace (expected) |
| fig14a | partly | Caption "each design at its coldest beta (-60)" is the steady worst beta; the cyclic worst is -45 or 0 (B3) |
| fig14b | yes | |
| fig15a | yes | Caption under the panels is cut off at both edges |
| fig15b | yes | Legend overlaps the 90 C limit line |

## 6. Claim-tracing table

Status: C = confirmed, W = wrong, P = partly right or mislabeled, N = not traceable to the
cited source. Line numbers are those of `RESULTS.md`.

| Line | Claim | Source checked | Status | Corrected value |
|---|---|---|---|---|
| 23 | Kickplate swap < 1 K, 960 steady / 92 cyclic pairs | `s6_search.csv`, `summary.json` lever_summary | C | max 0.86 K steady, 0.34 K cyclic hot, 0.62 K cyclic cold (port-only pair counts) |
| 24 | Clear anodize 6 to 7 K worse at nominal | `s2_design_summary.csv` | C | 6.7 / 7.3 K |
| 25 | Clear anodize up to 26 K worse at hot corner | `s2_design_summary.csv` | W | 14.5 K (15.1 K against silver Teflon) |
| 28 | Taped faces -69 to -76 C unpowered | fig01 only | N | -73.5 to -82.3 C in the survey tables |
| 32 | Baseline camera 62.6 C at 50 percent | `s2_design_summary.csv` | C | |
| 34 | Baseline sustainable 18 percent (6 to 23) | `s7_sustainable.csv` | C | 0.182 (0.063 to 0.229) |
| 36 | 0.8 W/K + 0.04 m^2 holds 53 percent nominal, 38 hot corner | `s7_sustainable.csv` | C | 0.531 / 0.380 |
| 38 | 0.078 m^2: sunlit arc (62 percent), 47 hot corner | `s7_sustainable.csv` | P | 61 percent (0.611 at beta 0); 0.469 |
| 40 | Strap as built: 38 percent (18 to 55), 0.06 m^2 | `s7_sustainable.csv`; exhaustive run | W | best is 43 percent (24 to 59) with 0.078 m^2, black cavity (B2) |
| 42 | Finishes only: 27 percent (13 to 32) | `s7_sustainable.csv` | C | 0.268 (0.130 to 0.321) |
| 43 | Lens survival holds at 10 W idle | `s7_duty_runs.csv`; `cold_beta_scan.csv` | P | fails by 0.28 K, cold corner, BEST_STRAP_ASBUILT (B3) |
| 44 | 1 to 3.5 K margin for tuned designs | `s6_top.csv` | W | 0.0 to 3.5 K nominal; -0.3 to +3.9 K over corners |
| 45 | Camera sits at -12 to -14 C at 10 W | `s7_duty_runs.csv`; scan | W | baseline -10.8 to -12.4 C; tuned -13.1 to -18.9 C nominal |
| 46 | Needs 14 to 24 W continuous | `s7_cold_jetson.csv` | P | 12.3 to 23.9 W over corners |
| 46 | Or 25 W through eclipse | `s7_duty_runs.csv` | W | baseline only (B1) |
| 47 | Coldest lens -72 to -79 C | `s4_distribution.csv`, `s6_search.csv` | C | |
| 48 | Below -20 C in every orientation at its coldest beta | `s4_cold_tail.csv` | C | 0 percent |
| 49 | -20 C in about 2.2 h | `s5a_cooldown.csv` | C | 2.19 h |
| 57 | Black over Jetson costs about 4 K (steady) | `summary.json`, `s2_design_summary.csv` | P | steady 3.9 (paired 4.7); cyclic 3.8 baseline, 1.4 to 1.5 tuned |
| 58 | Low-emittance assembly about 20 K | `s2_design_summary.csv` | P | 22.3 K nominal (10.5 to 40.6 over corners) |
| 59 | Polished cavity gains about 0.8 K; warm lens 28 to 46 C against 21 C | `s6_search.csv` | C | 0.8 to 1.1 K; black 21 to 24 C |
| 60 | Polished cover 0.7 K worse | `summary.json` | C | 0.70 K |
| 61 | 0.04 m^2 minimum for 50 percent at nominal | `s6_search.csv`; exhaustive run | C | +0.95 K, needs 0.8 W/K and polished cavity |
| 63 | Heat pipe no effect | `summary.json` | C | 0.02 K |
| 64 | Below 1.1 W conducted; 1 W/K mount 7 to 9 W | `s2_design_summary.csv`, `s3_maps.csv` | P | 1.07 W nominal, 1.30 W hot corner; 6.3 to 9.6 W |
| 66 | 25 W in eclipse brings camera to -5 C | `s7_duty_runs.csv` | W | baseline only (B1) |
| 79-84 | Named-design table, margins | `s6_top.csv` | C | -17.6/+6.9; -11.03/+3.48; -4.39/+0.02; +0.95/+0.88; +2.33/+2.01; +4.31/+0.83 |
| 79-84 | Named-design table, duties | `s7_sustainable.csv` | P | BEST_HOT 0.61 / 0.61 / 0.47; BEST_BALANCED cold corner 0.61; rest confirmed |
| 87 | Camera limiting in every design and corner | `s7_sustainable.csv` | W | motor stator governs BEST_MIN_PLATE, hot corner, beta -75 / -60 |
| 91 | Baseline -17.6 K (-28.5 to -13.6), beta +75 | `s2_design_summary.csv` | C | |
| 96-100 | Lever list | `summary.json` lever_summary | P | numbers match the JSON but include cold-failing designs (S10) |
| 101 | Steady 8 to 19 K better than cyclic | `s6_search.csv` | W | 6.2 to 11.3 K |
| 103 | Governing beta 75 to 0..15 | `s7_sustainable.csv`, exhaustive run | C | 75; 15, 15, 15, 0, 15 |
| 105 | Baseline 1.1 W conducted, 3.1 W total | `s2_design_summary.csv`, fig07 | C | 1.07 / 3.07 W |
| 106 | Tuned designs below 0.8 W conducted | `s6_top.csv` | C | +0.76 to -0.30 W (sign note, S8) |
| 116 | Sunlit caps 61 / 63 / 74 / 100 percent | `summary.json` | C | 0.611 / 0.629 / 0.740 / 1.0 |
| 117 | BEST_HOT reaches the cap at nominal and cold | `s7_sustainable.csv` | C | |
| 120-121 | Pattern gains 3-5 / 5-7 / 1-2 points | `s7_sustainable.csv` | P | 3 to 6 / 5 to 7 / 0 to 2 |
| 122 | Every second orbit: 13 against 18 percent | `s7_sustainable.csv` | C | 0.129 / 0.182 |
| 126 | Lenses and motor swing 5 to 15 K | `s7_duty_runs.csv` | W | lenses 4 to 22 K, motor 17 to 22 K |
| 127 | Start-up 5 to 7 orbits, overshoot 0.01 K | `s7_startup_summary.csv` | C | <= 0.013 K |
| 130 | Beta step: 44.99 / 49.5 / 47.8 C | `s7_env_change.csv` | C | |
| 137 | Lens margin baseline +7; tuned +0.0 to +3.5 | `s6_top.csv` | C | nominal only |
| 140 | Lens power: baseline 5.0 to 6.3 W; tuned 5.8 to 9.8 W | `s7_cold_jetson.csv`; scan | P | 3.5 to 6.3 (6.5 at beta 0); 2.8 to 9.75 (10.2 at true worst beta) |
| 141-143 | Camera power ranges | `s7_cold_jetson.csv`; scan | P | baseline 12.3 to 15.0; coatings 14.9 to 17.4; 0.8 W/K 15.8 to 21.9; as-built 20.2 to 23.9 |
| 144 | Baseline 10 / 25 W: -5 C 0 to 5 min after eclipse exit | `s7_duty_runs.csv` | C | 0 to 4.8 min, beta -60 |
| 145 | 20 W constant: within 17 min | `s7_duty_runs.csv` | C | 16.5 min, beta -60 only |
| 147-149 | First power-on 1.3 / 1.0 / 2.7 h | `s5b_power_on.csv` | C | baseline; earlier BEST 1.4 / 1.1 / 2.9 h; winners not run |
| 157-159 | Coldest lens min / median / max per finish | `s4_distribution.csv` | C | |
| 160-163 | Shares per orientation | `s4_cold_tail.csv` | C | 0/0/17/57/79; 0/9/51/75/92; 0/0/28/68/94 |
| 164 | Per-run shares 26 / 38 percent | `s4_distribution.csv`, fig06a | C | |
| 166 | Swing up to 6 K | `s4_swing_check.csv` | C | 5.9 K |
| 167-168 | Cooldown 2.2 / 3.1 / 4.3 / 6.2 h; tray 1.9 h | `s5a_cooldown.csv` | C | |
| 169-170 | Battery worth 3 K | hand: 14.4 kJ / 4.8 kJ/K | C | |
| 171 | Warmest lens 37 C (AZ-93, nominal) | `s4_distribution.csv` | P | 36.9 C; hot corner 51.7 C, 71.2 C on the tray |
| 172 | Low-e cavity 45 to 46 C nominal, above 60 C hot corner | `s6_top.csv`, fig06b | C | 44.7 to 46.1; 61.3 C (BEST), 74.2 C (LOW_E_CAVITY) |
| 174-175 | Bare-metal tray 87 to 133 C in the screening | `s3_maps.csv` S3vi | N | right numbers, wrong file; `s1_screening.csv` has 67.5 C |
| 177 | Tuned designs 2 to 7 K colder (-74 to -79 C) | `s6_search.csv` | W | 3.6 to 11.1 K colder (-71.6 to -79.1 C) |
| 185 | Strap 0.16 W/K end to end | `s6_search.csv` legend, fig10c | C | |
| 229 | Full run about 17 minutes on 16 workers | not run (instructed) | N | not checked |

## 7. Reviewer scripts

All under `research/scoping/m3_checks/`, run from the study folder with `uv run python`.

| Script | Output | Purpose |
|---|---|---|
| `duty_spot_check.py` | console | Duty spot check, two code paths, energy balance, time-step halving (N3, N4) |
| `s6_exhaustive_cyclic.py` | `s6_exhaustive_cyclic.csv` | Cyclic hot and cold cases of 240 designs, wider beta sets (B2, N1) |
| `cold_beta_scan.py` | `cold_beta_scan.csv` | Cold case of the named designs over all betas and corners, Jetson power sweep (B3, S3) |
| `missed_asbuilt_design.py` | console | Sustainable duty of the missed as-built design, with BEST_STRAP_ASBUILT as control (B2) |
| `missed_asbuilt_cold.py` | console | Cold case of the missed design over all betas and corners (B2, B3) |

Not checked: the run time in section 9; the hot-corner off-facility warm lens of the
polished-cavity winners; the first power-on of the S6 winners; AZ-93 over the Jetson (not
in the model runs).
