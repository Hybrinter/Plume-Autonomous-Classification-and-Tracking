# Results: kickplate finish and passive thermal measures

Status: model results, no margins applied, not correlated to test. Every number is a raw
prediction at one of three uncertainty corners (COLD / NOMINAL / HOT). Inputs are in
`INPUTS.md`. Tables are in `results/tables/` (columns in its README), figures in
`results/figures/` (one paragraph each in its README), headline numbers in
`results/summary.json`. An independent review of an earlier draft is in
`research/reviews/m3_results_review.md`; this version applies its findings and uses the
re-run search and duty-cycle tables.

Definitions used below:

- Raw margin: limit minus predicted temperature for a hot limit, predicted minus limit for
  a cold limit. Positive is inside the limit.
- Duty cycle: fraction of the orbit at full power (imaging: Jetson 25 W, cameras 5 W each,
  motor 10 W, EPS losses 5 W). Outside imaging the cameras and motor are off and the Jetson
  idles at 10 W. The 50 percent value is a reference point, not a requirement.
- Sustainable duty cycle: the largest duty cycle with every limited part inside its hot
  limit over the repeating orbit, at the design's worst beta.
- Exposed plate area: mounting-plate area beyond the payload footprint that radiates.
- All transient statements are from cyclic (repeating-orbit) solutions. Steady orbit-average
  results are 6 to 11 K too optimistic in the hot case and are not used for conclusions.

## 1. Answers

1. **Kickplate finish: AZ-93 on both kickplates.** AZ-93 and silver Teflon are thermally
   the same on this payload. With every other parameter fixed, the swap changes the hot
   margin by less than 0.4 K and the cold lens margin by less than 0.7 K in the cyclic
   results (166 to 349 design pairs), and by less than 1 K in the steady results (1,440
   pairs). Clear anodize is 6.7 K worse than AZ-93 in the hot case at nominal and 14.5 K
   worse at the hot corner. The choice between AZ-93 and silver Teflon is therefore
   non-thermal: silver Teflon is specular (the 10 percent specular limit may flow down) and
   its adhesive is rated to about -40 C, while the coldest part of a taped payload reaches
   -74 to -82 C when unpowered. AZ-93 has neither problem.
   Sources: `s6_search.csv`, `summary.json` (`S6_search.lever_summary`),
   `s2_design_summary.csv`, `s4_distribution.csv`; fig01, fig02, fig10b.
2. **The kickplate finish does not close the hot case. Plate area and the camera link do.**
   With the baseline hardware the visible camera reaches 62.6 C at 50 percent duty (limit
   45 C) for any candidate finish. The baseline sustains 18 percent duty at nominal (6 to
   23 percent over the corners).
3. **Finishes alone raise that to 27 percent** (13 to 32 percent): a low-absorptance
   surface over the Jetson, a black imaging assembly and a polished cavity, with no plate
   area and the strap as built.
4. **With 0.078 m^2 of exposed plate and the strap as built: 43 percent** (24 to 59
   percent). **With a 0.5 W/K strap as well: 58 percent** (41 percent at the hot corner).
   A 0.8 W/K strap reaches the sunlit-arc limit of 61 percent (47 percent at the hot
   corner), or holds 53 percent with only 0.04 m^2 of plate. No design holds 50 percent at
   the hot corner.
5. **Cold case, powered: 10 W of Jetson idle power is marginal for lens survival** in the
   designs with plate area (+0.0 to +2.0 K at the worst beta and corner; baseline +6.2 K).
   The visible camera does not reach its -5 C turn-on temperature at 10 W idle in any
   design. Holding it there needs 13 to 15 W continuous for the baseline and 17 to 23 W
   for the tuned designs. Running the Jetson at 25 W in eclipse only (10 W in sunlight)
   works for the baseline and the finishes-only design, and only at betas that have an
   eclipse; near beta 75 there is none, so continuous power is needed in any case.
6. **Off-facility, unpowered: no finish solves it, and plate area makes it worse.** The
   coldest lens is -73 C for the baseline and -85 to -95 C for the designs with exposed
   plate (worst orientation, no tray, nominal). No orientation keeps the lenses above
   -20 C at every beta. From 20 C the lenses reach -20 C in about 2.2 hours. This needs an
   operational or powered answer from Aegis and NASA, not a coating.
7. **A power loss on the facility is also a lens problem**: installed and unpowered, the
   lenses settle at -27 to -32 C in the cold case for every design.

## 2. Recommended configuration

| Item | Recommendation | Basis |
|---|---|---|
| Kickplates (both) | AZ-93 | Thermal tie with silver Teflon; no specular or adhesive question |
| Cover over the Jetson (port side) | AZ-93 or another low-absorptance, high-emittance finish | Black there costs 3.8 K on the baseline camera (cyclic); AZ-93 against silver Teflon: +0.06 K hot, -0.12 K cold |
| Imaging assembly (rotating) | Black anodize (high emittance) | A low-emittance assembly costs 22 K at the visible camera (10 to 41 K over the corners) |
| Cavity interior | Black anodize | Polished aluminum gains about 0.8 K of hot margin at equal plate area, but with 0.078 m^2 it fails lens survival at idle, and it raises the unpowered warm-side lens by up to 30 K at the hot corner. It is needed only to hold 50 percent duty with 0.04 m^2 |
| Lens cover and backstop | AZ-93 | Polished cover is 0.8 K worse |
| Exposed mounting plate | As much as is available up to 0.078 m^2; each 0.02 m^2 is worth 4 K at first and 1 K at the end | fig10a; it makes the unpowered cold case worse (section 6) |
| Camera strap | 0.5 W/K end to end if the motor torque allows (as built: about 0.16 W/K) | Worth about 5 K at the camera; 0.8 W/K adds 1.8 K more |
| Heat pipe | Not needed | 0.03 K effect |
| Mount to facility | Isolated (0.05 W/K assumed) | See section 3 for the heat flow and what the isolation costs |
| Jetson idle power | Above 10 W when on-facility; set from the cold-case table in section 5 | Lens survival |
| Before imaging in the cold case | Jetson at 17 to 23 W continuous, design dependent | Visible camera turn-on |

Named designs from the search (2,880 designs screened in steady state; 701 solved as
cyclic orbits, including every one of the 480 designs with a black assembly, a
low-absorptance Jetson cover and no heat pipe). All have a black assembly, AZ-93 lens
cover, no heat pipe and an isolated mount. Margins are at 50 percent duty, nominal corner,
at each design's worst beta. Sources: `s6_top.csv`, `designs.csv`, `s7_sustainable.csv`;
fig10a, fig10c, fig12.

| Design | Exterior finish (kickplates, Jetson cover) | Cavity | Plate m^2 | Strap W/K | Hot margin K | Cold lens margin K (nominal / cold corner) | Sustainable duty (cold / nominal / hot corner) |
|---|---|---|---|---|---|---|---|
| BASELINE | AZ-93, black Jetson face | black | 0 | as built | -17.6 | +6.9 / +6.2 | 0.23 / 0.18 / 0.06 |
| BEST_COATINGS_ONLY | AZ-93 | polished | 0 | as built | -10.9 | +3.4 / +3.7 | 0.32 / 0.27 / 0.13 |
| BEST_STRAP_ASBUILT | AZ-93 | black | 0.078 | as built | -2.7 | +1.2 / +0.2 | 0.59 / 0.43 / 0.24 |
| BEST_STRAP_0P5 | AZ-93 | black | 0.078 | 0.5 | +2.5 | +0.7 / +0.1 | 0.61 / 0.58 / 0.41 |
| BEST_MIN_PLATE | AZ-93 | polished | 0.04 | 0.8 | +1.0 | +0.8 / +0.8 | 0.59 / 0.53 / 0.38 |
| BEST_BALANCED | silver Teflon 10 mil | black | 0.06 | 0.8 | +2.3 | +2.0 / +1.4 | 0.61 / 0.57 / 0.43 |
| BEST_HOT | AZ-93 | black | 0.078 | 0.8 | +4.3 | +0.6 / +0.0 | 0.61 / 0.61 / 0.47 |

- A duty of 0.61 is the sunlit-arc limit at beta 0 (section 4), not a temperature limit.
- An all-AZ-93 exterior was preferred for a role when it was within 0.5 K of the best
  design; the largest margin given up was 0.03 K.
- The visible camera is the limiting part in all but three cases. The motor governs at the
  hot corner at high negative beta for BEST_MIN_PLATE and BEST_HOT, and at the sustainable
  duty it has as little as 0.1 K left for BEST_BALANCED and 2.1 K for BEST_STRAP_0P5
  (`s7_sustainable.csv`, fig12). The motor is the second part to watch.
- The plate under the Jetson (80 C) and the Jetson (90 C) have at least 12 K of margin at
  50 percent duty in every named design and corner. For the baseline at the hot corner the
  Jetson is at its limit (-0.0 K) and the motor is 10.8 K over (`s7_duty_runs.csv`).

## 3. On-facility hot case

- Baseline at 50 percent duty: visible camera 62.6 C, raw margin -17.6 K (-28.5 to -13.6
  over the corners), worst beta +75 (port plate in full sun). Source:
  `s2_design_summary.csv`; fig01, fig03, fig04.
- Lever ranking on the worst hot margin at 50 percent duty, nominal. Each value is the best
  design that also keeps the lenses above -20 C at 10 W idle (`summary.json`
  `S6_search.lever_summary`, fig10b):
  - Camera strap as built / 0.5 / 0.8 W/K: -2.7 / +2.5 / +4.3 K.
  - Exposed plate 0 / 0.02 / 0.04 / 0.06 / 0.078 m^2: -6.2 / -2.1 / +1.0 / +3.3 / +4.3 K.
  - Cavity black / polished: +4.3 / +3.3 K. Lens cover AZ-93 / polished: +4.3 / +3.5 K.
  - Kickplate finish, Jetson cover AZ-93 against silver Teflon, heat pipe: under 0.1 K.
- The worst beta moves from +75 (baseline) to 0 to 30 deg for the tuned designs. With a
  low-absorptance Jetson cover the direct-Sun penalty at high beta goes away, and what
  remains is the camera peak at the end of an imaging window that coincides with the
  strongest Earth heating.
- Heat into the facility through the mount: baseline 1.1 W at nominal and 1.3 W at the hot
  corner (3.1 to 3.7 W including radiation to the mounting plane). Named designs: +0.7 to
  -0.3 W; a negative value means heat flows from the 30 C facility into the payload.
  A 1 W/K mount would conduct 6 to 10 W. Source: `s2_design_summary.csv`, `s6_top.csv`,
  `s3_maps.csv`; fig05d, fig07.
- The isolation costs margin: a 5 W/K mount would lower the camera by about 11 K in the
  steady screening (fig08). It is excluded here because the facility must not be used as a
  heat sink.

## 4. Duty cycle and transient behavior

Sources: `s7_duty_runs.csv`, `s7_sustainable.csv`, `s7_histories.csv`,
`s7_startup_summary.csv`, `s7_env_change.csv`; fig11, fig12, fig13a to fig13c, fig15a,
fig15b.

- Sustainable duty cycle per design and corner is in the table in section 2 and against
  beta in fig12. It is the main performance number of a design.
- Imaging is assumed to stop in eclipse. The sunlit arc then limits one window per orbit to
  61 percent at beta 0, 63 percent at 30 deg, 74 percent at 60 deg and 100 percent at
  75 deg. BEST_HOT is at this limit at the nominal and cold corners. The assumption is the
  owner's to confirm (section 8).
- Window pattern, sustainable duty at nominal (one / two / four windows per orbit / every
  second orbit):
  - BASELINE 0.18 / 0.21 / 0.24 / 0.13.
  - BEST_COATINGS_ONLY 0.27 / 0.32 / 0.33 / 0.20.
  - BEST_STRAP_ASBUILT 0.43 / 0.47 / 0.48 / 0.31.
  - 0.5 and 0.8 W/K designs: gain of 0 to 2 points; every second orbit is limited to 0.31
    by the sunlit arc.
  With the strap as built the camera runs well above the structure during a window and
  relaxes between windows, so splitting helps by 3 to 7 points. With a stronger strap the
  camera follows the structure, whose time constant is longer than the orbit, so only the
  mean power counts. Imaging every second orbit is worse in every case.
- Orbit swing at 50 percent duty, nominal: visible camera about 12 to 25 K, motor about 17
  to 22 K, lenses about 4 to 22 K. The camera and the motor rise through the whole imaging window and
  peak at its end (fig04, fig13a).
- Start-up from idle to 50 percent duty settles within 0.1 K in 5 to 7 orbits, with no
  overshoot (0.01 K). Source: `s7_startup_summary.csv`, fig15a.
- Beta step from 0 to 75 deg with BEST_BALANCED held at its sustainable duty (0.57): the
  visible camera peaks at 44.99 C, the Jetson at 49.5 C, the motor at 47.8 C. The design
  keeps its limits through the change. Only this design was run. Source:
  `s7_env_change.csv`, fig15b.

## 5. On-facility cold case

Cold environment, new finishes, facility at 0 C, instrument off, betas -75, -60, -45, -30
and 0. The worst beta for the lenses is 0 or -45 deg. Sources: `s7_cold_report.csv`,
`s7_cold_jetson.csv`, `s7_duty_runs.csv`, `s7_power_on.csv`, `s7_on_unpowered.csv`;
fig14a, fig14b, fig09.

| Design | Lens margin at 10 W idle, K (cold / nominal / hot corner) | Visible camera minimum at 10 W idle, C | Jetson W for lenses above -20 C | Jetson W for camera above -5 C | 25 W in eclipse reaches -5 C |
|---|---|---|---|---|---|
| BASELINE | +6.2 / +6.9 / +7.4 | -10 to -13 | 5.2 to 6.6 | 13.4 to 15.0 | yes, every beta with an eclipse |
| BEST_COATINGS_ONLY | +3.7 / +3.4 / +3.7 | -13 to -16 | 6.1 to 7.8 | 17.0 to 18.0 | yes, every beta with an eclipse |
| BEST_STRAP_ASBUILT | +0.2 / +1.2 / +2.2 | -16 to -20 | 8.0 to 9.8 | 19.9 to 22.7 | no (some betas at the hot corner) |
| BEST_STRAP_0P5 | +0.1 / +0.7 / +1.6 | -17 to -20 | 8.6 to 9.9 | 19.8 to 22.4 | no |
| BEST_MIN_PLATE | +0.8 / +0.8 / +1.2 | -16 to -19 | 8.9 to 9.5 | 18.1 to 19.9 | at beta -30 and 0 only |
| BEST_BALANCED | +1.4 / +2.0 / +2.9 | -16 to -18 | 7.7 to 9.0 | 17.9 to 20.1 | no at the cold corner |
| BEST_HOT | +0.0 / +0.6 / +1.5 | -17 to -20 | 8.7 to 10.0 | 19.8 to 22.2 | no |

- Power ranges are over the three corners at the worst beta. At beta -75 there is no
  eclipse, so an eclipse heater mode adds nothing there.
- The better a design rejects heat, the more idle power it needs. A margin of 0.0 to
  0.2 K is inside the solver tolerance; treat 10 W as not enough for the 0.078 m^2 designs.
- Imaging at 25 percent duty or more also keeps the camera at or near its turn-on
  temperature (fig14b).
- First power-on from the installed, unpowered cold state (lenses at -18 to -31 C) with
  the Jetson at 25 W: lenses reach -20 C in 1.1 to 1.4 h, the motor reaches -20 C in 1.0
  to 1.2 h, the visible camera reaches -5 C in 2.6 to 3.3 h, for every named design.
- Installed but unpowered: lenses at -27 to -30 C (nominal) and -31 to -32 C (cold corner)
  in the steady state, with orbit minimums down to -35 C. This is below the -20 C
  datasheet limit for every design.

## 6. Off-facility, unpowered

Sources: `s4_distribution.csv`, `s4_cold_tail.csv`, `s4_offfacility_runs.csv`,
`s4_swing_check.csv`, `s5a_cooldown.csv`, `s7_off_named.csv`, `s3_maps.csv`; fig06a to
fig06e, fig16. 224 orientations (24 axis-aligned, 200 random), all betas, stowed, steady
orbit average. These boundary conditions are derived by the model, not given by the owner.

- Baseline hardware, coldest lens per orientation at its coldest beta, nominal, no tray
  (min / median / max): AZ-93 -72.6 / -47.9 / -32.9 C; silver Teflon 10 mil -73.5 / -49.2
  / -33.7 C; clear anodize -66.6 / -39.9 / -26.0 C. No orientation stays above -20 C at
  every beta.
- Share of orientations that stay above a candidate survival limit at every beta (AZ-93,
  nominal, no tray): 0 percent at -20 and -30 C, 17 percent at -40 C, 57 percent at -50 C,
  79 percent at -60 C. Clear anodize: 0 / 9 / 51 / 75 / 92 percent. On the default tray
  the AZ-93 shares are 0 / 0 / 28 / 68 / 94 percent.
- Share of all (orientation, beta) combinations above -20 C: 26 percent for AZ-93, 38
  percent for clear anodize (fig06a). Use this view if NASA can constrain beta.
- The orbit swing adds up to 6 K below the steady value at beta 0 (`s4_swing_check.csv`).
- Cooldown from 20 C (AZ-93, coldest orientation, no tray): -20 C in 2.2 h, -30 C in
  3.1 h, -40 C in 4.3 h, -50 C in 6.2 h. On the tray: -20 C in 1.9 h.
- The 4 Wh battery holds 14.4 kJ. The payload heat capacity is about 4.8 kJ/K, so the
  battery is worth 3 K once. It cannot hold the lenses through a multi-day unpowered phase.
- Named designs, coldest lens over all orientations, nominal (no tray / on the tray):
  BASELINE -73 / -75 C; BEST_COATINGS_ONLY -77 / -74 C; BEST_MIN_PLATE -85 / -77 C;
  BEST_BALANCED -92 / -79 C; the three 0.078 m^2 designs -94 to -95 / -77 to -78 C.
  Exposed plate area costs up to 22 K when the payload is free of a tray. The on-facility
  hot case and the off-facility cold case pull in opposite directions.
- Warm side, warmest lens over all orientations (no tray / on the default clear-anodize
  tray):
  - Nominal: BASELINE 37 / 39 C; black-cavity designs 28 to 34 / 29 to 36 C;
    BEST_MIN_PLATE 36 / 38 C; BEST_COATINGS_ONLY 50 / 54 C.
  - Hot corner: BASELINE 52 / 71 C; black-cavity designs 46 to 50 / 62 to 65 C;
    BEST_MIN_PLATE 64 / 76 C; BEST_COATINGS_ONLY 77 / 87 C.
  On the tray at the hot corner every design, the baseline included, has an orientation
  with a lens above 60 C. The 60 C limit was given for operation; an unpowered hot
  survival limit for the lenses is needed. The polished cavity is the worst choice here.
- Tray finish is the largest unknown. A bare-metal tray modeled as one isothermal plate in
  full sun drives the warm-side lens to 87 to 133 C (`s3_maps.csv`, study S3vi; fig06e).
  This boundary is not realistic; the real tray finish and layout are needed.

## 7. Assumptions that carry the result

- Mount isolated at 0.05 W/K, because the facility must not be used as a heat sink.
- Mounting surface 0 to 30 C; starboard side blocked by station hardware; port, ram and
  wake clear; payload on the nadir side.
- Camera strap 0.2 W/K rating in series with bolted joints, 0.16 W/K end to end at nominal.
- Gap pads on the camera bodies only. Lens barrels cool through the camera and by radiation.
- Cover 34 mm in front of the stowed lenses; openings treated as diffuse.
- Imaging only in the sunlit arc; one window centered on orbit noon unless stated; Jetson
  10 W when not imaging.
- No margins. Finish aging per `INPUTS.md` section 8A (hot corner uses aged, high
  absorptance values).
- The search ranked designs at the nominal corner and 50 percent duty. `cold_ok` in the
  search table is a nominal-corner flag. Corner behavior is known for the named designs
  only.
- The Jetson cover is modeled as a finish on the outer face of the Jetson node. A real
  cover adds a contact or radiation gap that is not modeled.

## 8. Open items and requests

For the owner:

1. Is imaging limited to the sunlit arc? If not, the 61 to 74 percent limit goes away and
   eclipse imaging (colder environment) becomes available.
2. Can the camera strap reach 0.5 W/K end to end (about 3 times the as-built value) within
   the motor torque budget? It joins the rotating assembly to the backstop.
3. What covers the Jetson on the port side? The result needs a low-absorptance,
   high-emittance surface there with good thermal contact to the Jetson or the port plate.
4. Is the mounting plate inside the 6.1 kg, and what is its size?
5. Visible camera turn-on at -5 C governs the cold case. Is a lower turn-on limit, a
   pre-heat at 17 to 23 W, or a warm-up of about 3 hours at first power-on acceptable?
6. What is the unpowered hot survival limit of the lenses? The 60 C limit is exceeded
   off-facility in some orientations at the hot corner.

For Aegis and NASA:

1. Off-facility: orientation on the tray, tray finish and attachment, expected beta range
   and duration, and whether survival power is available during transfer or at the
   worksite. Without one of these the lenses go below -20 C within about 2 hours.
2. Exposed plate area of 0.04 to 0.078 m^2: is it available without removing another
   experiment?
3. Is an isolating mount permitted, and what heat flow into the facility is allowed?
4. Do the 10 percent specular limit and the heat-sink rule flow down to this payload?
5. Station hardware temperature seen by the starboard face, and the ELC-3 site.
6. Power outages on the facility: expected duration. Unpowered on the facility the lenses
   settle near -30 C.

## 9. Not done

- No test correlation. Joint conductances, the strap value and finish properties are
  handbook or datasheet values.
- The beta-step transient was run for one design only.
- The search did not vary the backstop finish, the motor outer finish or the edge finish.
- A Jetson cover as a separate part, and the Jetson die-to-plate interface, are not
  modeled; the 80 C plate limit stands in for the die limit.

## 10. How to reproduce

```powershell
uv run python thermal_coating_study/run_study.py all
```

```powershell
uv run python thermal_coating_study/run_study.py plots
```

Subcommands: `screen`, `matrix`, `maps`, `offfacility`, `transients`, `search`, `duty`,
`plots`. The full run takes about 65 minutes on 16 workers; `duty` is 46 minutes of that,
mostly the off-facility table for the named designs.
