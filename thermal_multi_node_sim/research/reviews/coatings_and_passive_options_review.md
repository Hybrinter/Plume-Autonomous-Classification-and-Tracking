# Review of `research/coatings_and_passive_options.md`

Scope: independent check of the finishes and passive-options notes. The checked file was not
edited. Inputs used: `INPUTS.md`, the checked notes, `research/orbital_heating.md`,
`research/reviews/conduction_network_review.md`, and the web sources listed in section 8.
Re-derivations: `research/scoping/check_coatings_passive.py` (standard library only; run with
`uv run python thermal_multi_node_sim/research/scoping/check_coatings_passive.py`).

Verdict words: CONFIRMED (reproduced or re-read in the source), CORRECTED (old and new value
given), UNRESOLVED (source not readable, or depends on an OPEN input).
Reviewer statements from memory are tagged ASSUMED. Notation as in the notes: a = solar
absorptance, e = infrared emittance, eN normal, eH hemispherical.

## 0. Summary

- The property table is sound. Every digit that could be re-read in the Kauder tables, in
  NASA/TP-2013-217498 and on the AZ Technology page matches the notes. Four items need
  correction (section 1): the clear-anodize a range leaves out higher values that are in the
  cited source; the black-anodize nominal is not the 6061 flight value; the "delta a <= 0.01"
  statement has one exception; the 0.23 contaminated AZ-93 value is a Mir value, not an ISS
  value.
- All emittances in the table are normal emittance or of unstated type. None is a stated
  hemispherical value. The radiator balance needs eH. This is UNRESOLVED and worth 0.02 to
  0.05 on the high-e finishes.
- The unpowered equilibrium numbers (-57 / -43 / -19 C) are arithmetically right for the
  notes' own formula, but they are a sphere average in a mean environment. They are not a
  cold bound. With the orbital-heating cold fluxes on a 5-face box the same finishes give
  -64 to -78 C, -36 to -59 C and -20 to -39 C with direct sun, and -90 to -103 C for all
  three without direct sun. The "main cold-case lever" works only on faces that see the Sun.
- Passive devices: the arithmetic is right. The thermal-switch numbers were measured in
  8 Torr of CO2, not in vacuum. The "20 h at 10 K" battery result is right as arithmetic but
  uses a coupling and a temperature difference that the payload does not have.
- The ICES 2018 quotes are verbatim. Summary item 9 over-reads them: the paper lists MLI as
  a normal part of the passive design of transferred hardware. Only robotically REMOVED
  covers and MLI are "not pursued".

## 1. Property table (item 1)

### 1.1 Sources re-opened by the reviewer

| Source | How | Result |
|---|---|---|
| AZ Technology AZ-93 page [S6] | HTML | All quoted numbers match. Emittance type not stated |
| NASA/TP-2013-217498 [S5] | text layer of the PDF | Tables 5 to 12, 22, 23 and sections 3, 4.2, 4.3, 5.1 re-read; all quoted digits match except as listed below |
| Kauder TP-2005-212792 [S1] | text layer of the PDF | Tables 4.1, 4.2, 4.4, 4.5 re-read; all quoted digits match |
| Henson and Iovine, ICES 2018 [S13] | text layer of the PDF | Quotes verbatim (section 6) |
| Henninger RP-1121 [S2] | scan, no text layer | Not re-read. Values agree with reviewer memory (ASSUMED) and with the Kauder tables, which repeat most of them |
| Sheldahl Red Book [S3] | the copy is an encrypted PDF with text extraction restricted | NOT re-read. All [S3] digits are UNRESOLVED in this review |

### 1.2 Row by row

| Finish | Notes value | Check | Verdict |
|---|---|---|---|
| AZ-93 BOL | 0.13/0.15/0.17, e 0.89/0.91/0.93 | Vendor 0.15 +/- 0.02 at >= 5 mil, 0.91 +/- 0.02. MISSE AZ93 on 6061 controls 0.15 to 0.17, e 0.91 to 0.93 | CONFIRMED |
| AZ-93 EOL 6 months | 0.14/0.16/0.23 | MISSE delta a -0.01 to +0.01, e unchanged, 1 to 4 years. High value: see section 2 | CONFIRMED (nominal), CORRECTED (meaning of 0.23) |
| Z-93 / Z-93P | Kauder 0.16/0.92, MISSE 0.14 | Kauder Table 4.2 Z93 0.16/0.92. MISSE Z-93P 0.14 to 0.13-0.15, e 0.91 to 0.90-0.91 | CONFIRMED |
| Silver Teflon 5 mil | 0.07/0.08/0.09, e 0.75/0.78/0.81 | MISSE-2 0.08 to 0.07, e 0.78 to 0.77-0.79. Henninger 0.08/0.81 (ASSUMED from memory) | CONFIRMED |
| Silver Teflon 10 mil | 0.07/0.09/0.10, e 0.80/0.85/0.88 | MISSE controls 0.07 to 0.09, e 0.85. Henninger 0.09/0.88 (ASSUMED from memory) | CONFIRMED |
| Silver Teflon 10 mil EOL | 0.08/0.10/0.12 | MISSE-6 and 7B: 0.08 to 0.10 after 1.45 to 1.49 years | CONFIRMED |
| Clear sulfuric anodize BOL | a 0.27/0.40/0.50, e 0.67/0.84/0.88 | Kauder Table 4.4: clear 0.27/0.76 and 0.35/0.84; series 0.32/0.75, 0.37/0.81, 0.44/0.85; Type 2 Class 1 0.43/0.67; with sealer 0.50/0.84, 0.70/0.86, 0.59/0.87; clear on 7075 0.68/0.82; sulphuric 0.42/0.87. MISSE hardware 0.43 to 0.49, e 0.83 to 0.87 | CORRECTED: the high a 0.50 leaves out 0.59, 0.68 and 0.70 from the same table |
| Black anodize | 0.65/0.88/0.94, e 0.82/0.86/0.89 | Kauder Table 4.1 0.88/0.88; Table 4.4 0.65/0.82, 0.86/0.86, AnoBlack 0.94/0.89, series 0.51 to 0.73. MISSE-2 0.90/0.85. MISSE-7B on 6061: 0.71 to 0.70 (ram), 0.69 to 0.68 (wake), e 0.86 | CONFIRMED range. CORRECTED nominal for 6061: see below |
| Hard anodize | 6061 0.90/0.86, 7075 0.83/0.87, 2024 0.76/0.90 | Kauder Table 4.4, same digits | CONFIRMED |
| Polished / buffed Al | 0.14/0.03, 0.16/0.03 | Kauder Table 4.5, same digits | CONFIRMED |
| Chromate conversion | 6061 0.44/0.14, 2024 0.42/0.10, Iridite 0.24/0.04 | Kauder Table 4.5, same digits. A second Iridite row gives e 0.11 with no a. MISSE-3 on 2219: 0.35 to 0.50, delta +0.01 to +0.07, e 0.05 to 0.07 | CONFIRMED |
| VDA | Henninger 0.08/0.02 | From memory (ASSUMED) the same. Sheldahl tape limits not re-read | CONFIRMED (Henninger), UNRESOLVED (Sheldahl) |
| Electroless nickel | Henninger 0.39/0.07, Kanigen 0.45/0.08, MISSE 0.42 to 0.41 and 0.39 to 0.39, e 0.09 | Kauder Table 4.5 electroless nickel 0.39/0.07, Kannigen 0.45/0.08. MISSE Table 10 same digits | CONFIRMED |
| Z306 | Kauder 0.96/0.91 | Kauder Table 4.1, same digits | CONFIRMED |
| Exposure table 1.1 | MISSE-6, 7B, 3 fluence and ESH | TP tables: same digits. MISSE-2 ram rows give 7.6e21 to 9e21 O/cm^2, notes say 8e21 to 9e21 | CONFIRMED (minor) |

### 1.3 Corrections and flags

1. Clear anodize a range. The notes' basis cell quotes "sealed 0.50-0.70" but the BOL range
   stops at 0.50. The cited table also has 0.59 (sealed, 1.5 mil as printed), 0.68 (clear on
   7075) and 0.70 (sealed, 0.002 as printed). Old: a BOL 0.27 / 0.40 / 0.50, EOL high 0.56.
   New: a BOL 0.27 / 0.40 / 0.70, or keep 0.50 only together with a purchase specification
   (thickness, hot deionized water seal, 6061) and witness coupons. EOL high with a
   nickel-acetate seal is 0.59 in the flight data (N3 frame 0.49 to 0.59), not 0.56.
2. Black anodize nominal. The only flight value on 6061 is a = 0.69 to 0.71, e = 0.86 to
   0.87 (MISSE-7B). The notes carry 0.88 as nominal. Old nominal 0.88 / 0.86. New: carry
   0.70 to 0.90 as a range; 0.70 / 0.86 for 6061 unless the dye lot is measured. This moves
   the section 3.1 "black anodize elsewhere" ratio from 0.62 to 0.51.
3. Summary item 1 says delta a <= 0.01 for silver Teflon 5 and 10 mil. One row is larger:
   10 mil with 966 adhesive, MISSE-6 ram, 0.07 to 0.09 (+0.02). Old: <= 0.01. New: <= 0.02.
   The TP says changes of +/- 0.01 are not statistically significant.
4. The AZ-93 table row quotes the contaminated case as "0.16 to 0.23". The source and the
   notes' own section 2.1 say 0.15 to 0.23. Old 0.16, new 0.15 (start value).
5. Alloy. Every MISSE sulfuric-anodize SAMPLE in TP Table 7 is on 2219-T851 or 7075. The
   +0.01 to +0.06 gains are for those alloys. The trays and baseplates of TP Table 8 have no
   alloy stated. None of this is a 6061 coupon. The notes do not say so.
6. VERIFIED tags that this review could not support: every [S3] value (Red Book copy not
   readable here), including the tape temperature limits and the "0.80 (N) / 0.85 (H)" 10 mil
   emittance. A dielectric film has eH below eN, so "N 0.80, H 0.85" is physically backwards
   and must be re-read before use.

### 1.4 Normal versus hemispherical emittance (UNRESOLVED)

- Kauder table headers are "alpha s" and "epsilon n": normal emittance (VERIFIED). Henninger
  is normal emittance (stated in the notes; ASSUMED from memory by the reviewer).
- TP-2013-217498 says only "infrared emittance", measured with an AZ Technology TEMP 2000A
  (VERIFIED). Kauder states that this instrument "can measure normal and hemispherical
  emittance" (VERIFIED). The TP does not say which one was recorded.
- The AZ-93 vendor page says "thermal emittance" with no type (VERIFIED).
- So the table is internally consistent only if all of these are normal values. No row is a
  stated hemispherical value. The notes then use the numbers as eH in section 3 and in the
  recommendation.
- Size of the effect (ASSUMED, standard dielectric and metal curves; Kauder section 1.1 has
  the curves): eH is about 0.93 to 0.96 times eN for eN of 0.8 to 0.9, and about 1.2 to 1.3
  times eN for polished metals. AZ-93 0.91 becomes about 0.86 to 0.88. Silver Teflon 10 mil
  0.85 becomes about 0.80 to 0.82, 5 mil 0.78 becomes about 0.73 to 0.75. VDA 0.03 becomes
  about 0.04.
- Consequence: 3 to 6 percent less radiator rejection in the hot case. Negligible for the
  unpowered equilibrium (the ratio moves by 0.01). Action: ask AZ Technology and the tape
  vendor for eH at 300 K, or carry the lower values above as the model low case.

## 2. Six-month degradation and atomic oxygen (item 2)

| Claim | Check | Verdict |
|---|---|---|
| AZ-93 a = 0.15 to 0.16 after 6 months | TP Table 12: nine AZ93-on-6061 rows, delta a -0.01 to +0.01 after 1.04 to 3.95 years, ram and wake, including ELC-2 (MISSE-7B 0.16 to 0.16) | CONFIRMED |
| AZ-93 a = 0.23 contaminated | TP: "Z-93P exposed on the POSA experiment on Mir increased ... from 0.15 to 0.23 because of 5,000 A of contamination and only 571 ESH" | CORRECTED: it is a Mir value. It is not an ISS expectation |
| Silver Teflon a <= 0.10 | TP Table 22: 10 mil 0.09 to 0.10 after 1.49 years; 5 mil 0.07 after 4 years | CONFIRMED |
| Anodize +0.01 to +0.06 per year | TP Table 7, MISSE-3 | CONFIRMED as a range, CORRECTED as a rate (below) |
| Kapton 21 to 42 um in ram | 3.0e-24 cm^3/atom x 0.7e21 and 1.4e21 O/cm^2 | CONFIRMED arithmetic; fluence is an upper bound (below) |

Notes:

- AZ-93 high case. ISS flight contamination in the same TP is "on the order of 500 A of
  silicate or less" over up to 4 years, "not enough to impact radiator performance". The
  Mir case had 10 times that in 8 months. For 6 months on ISS the supported EOL range is
  0.14 / 0.16 / 0.18 (BOL tolerance plus 0.01). Keep 0.23 as a stress case that needs a
  local silicone source to happen. The notes call Z-93 "the ISS bellwether"; the TP sentence
  is general and the number that follows it is from Mir.
- Anodize. The gain is not a rate. The MISSE-3 wake samples received only 790 ESH (about
  what the notes derive for 6 months) and show the same +0.02 to +0.06 as the ram samples at
  1750 ESH. The earlier POSA-I result quoted by the TP is darkening "after only 800 ESH".
  Use the full gain at 6 months. The notes' table already adds the full +0.06 at the high
  end, so the table stands; the "per year" wording does not. Hot-deionized-water-sealed tray:
  no change in 1.45 years. Unknown-seal baseplate on ELC-2: +0.03 and +0.04 in 1.49 years.
- Erosion recomputed. Depth = yield x fluence. Kapton H 3.0e-24 cm^3/atom:
  0.7e21 gives 21 um, 1.4e21 gives 42 um, 25.4 um is reached at 0.85e21. FEP 2.0e-25:
  1.4 and 2.8 um. All as in the notes.
- Fluence basis. The notes scale from MISSE-3, 6 and 7B (2006 to 2011). The reviewer adds
  two points. (1) ISS flew near 340 to 355 km then and flies near 410 to 420 km now
  (ASSUMED from memory for the earlier altitude; INPUTS 8.1 for the present one), so the
  ram flux now is lower for the same solar activity. (2) MISSE-FF era ram fluence is
  reported as 2.97e20 O/cm^2 in 0.89 years (MISSE-12) to 3.93e20 in 1.17 years (MISSE-10)
  (SNIPPET, search summary of a 2026 NASA TM; not opened). That is about 1.7e20 per
  6 months, 4 to 8 times below the notes' range, and gives 5 um of Kapton. Those flights
  were near solar minimum; 2026 to 2027 is after maximum, so a value between 2e20 and
  1.4e21 is the honest range. The notes' 21 to 42 um is an upper bound, not an expectation.
  The conclusion (do not use bare Kapton on a ram face) is unchanged as a design rule but
  1 mil would probably survive 6 months.
- Port truss near the solar arrays. Verdict: the location does not change the contamination
  picture for the worse, with two caveats.
  - The nearest flight analog is MISSE-7B on ELC-2 on the S3 truss (VERIFIED, TP). ELC-3 is
    on the port truss at the mirror-image position (ASSUMED from memory; the exact site is
    an owner open item in INPUTS section 9). The MISSE-7B rows show no change for AZ93 (0.16 to 0.16 ram and wake), +0.01 for silver Teflon, and
    +0.03 to +0.04 for an anodized baseplate (VERIFIED, TP Tables 8, 12, 22). Truss carriers
    are far from the Russian-segment thrusters and the docking ports, which are the strong
    plume sources (ASSUMED from memory).
  - The solar arrays and their radiators are not known as strong molecular sources
    (ASSUMED). Their effect is thermal (shadowing and reflected sunlight; the ICES paper
    lists array and radiator positions as a driver of the transfer environment) and
    electrical (plasma and charging near high-voltage arrays; relevant to the OPEN
    grounding and charging question in the notes, and to thin anodic films).
  - Caveat 1: local sources dominate. Neighbouring payloads on the same carrier and the
    payload itself (the gap pad if it is silicone based, thread-locking compound, harness)
    can deposit silicone on the kickplates and on the lenses. The gap-pad chemistry is not
    in INPUTS (OPEN). This is the only credible route toward the 0.23 case.
  - Caveat 2: deposited silicone darkens only with UV. The port kickplate sees the Sun at
    positive beta in +XVV; the starboard kickplate is reported blocked (INPUTS 3.1).

## 3. Unpowered equilibrium estimates (item 3)

### 3.1 Recomputation of the notes' own formula

sigma T^4 = r q_s + q_IR with q_s = 250 and q_IR = 80 W/m^2, radiator 0.0626 m^2 of AZ-93
(0.16 / 0.91) and 0.0724 m^2 of the other finish:

| Other finish | r notes | r reviewer | T notes | T reviewer |
|---|---|---|---|---|
| AZ-93 | 0.176 | 0.176 | -57 C | -56.9 C |
| VDA 0.12 / 0.03 | 0.317 | 0.316 | -43 C | -43.0 C |
| Gold 0.22 / 0.03 | 0.45 | 0.439 | -32 C | -32.7 C |
| Black anodize 0.88 / 0.86 | 0.62 | 0.618 | -19 C | -19.5 C |
| Black anodize 0.70 / 0.86 (6061 flight value) | - | 0.509 | - | -27.3 C |

Arithmetic CONFIRMED. Assumptions behind it: isothermal body; every face receives the same
flux; sphere-average view of the Earth (0.33) on all six directions including nadir; mean
environment (OLR 241 W/m^2, solar about 1367 W/m^2 with 0.39 eclipse fraction, albedo 0.3);
EOL a for AZ-93, BOL a for the other finish.

### 3.2 Recomputation with the orbital-heating fluxes

Model: isothermal 5-face box, mounting face adiabatic (case E5 of `orbital_heating.md`),
on-facility attitude (+XVV), orbit-average COLD envelope fluxes from `orbital_heating.md`
section 4 (S 1322 W/m^2, albedo 0.16 plus correction, OLR 200 W/m^2). Other-finish area per
face (reviewer reading of INPUTS 3.2 and 3.3): Jetson and motor footprints, 0.006 m^2 of the
wake face around the backstop, all of the ram face, all of the face opposite the mounting
plate. Only this attitude was checked; `orbital_heating.md` sampled 1000 more.

| Case | All AZ-93 | AZ-93 + VDA | AZ-93 + gold | AZ-93 + black 0.88 | AZ-93 + black 0.70 |
|---|---|---|---|---|---|
| beta 0 | -78 C | -59 C | -44 C | -25 C | -35 C |
| beta +30 | -71 C | -49 C | -35 C | -20 C | -30 C |
| beta +75 | -64 C | -37 C | -28 C | -23 C | -31 C |
| beta -75 | -64 C | -36 C | -29 C | -33 C | -39 C |
| beta 0, no direct Sun | -101 C | -90 C | -88 C | -96 C | -97 C |
| beta 75, no direct Sun | -103 C | -92 C | -91 C | -100 C | -100 C |

The all-AZ-93 column reproduces `orbital_heating.md` (-78 C for E5 coldest, -103 C NOSUN).

### 3.3 Why the two notes disagree, and which to use

The -57 C of the coatings notes and the -78 to -100 C of the orbital-heating notes answer
different questions. Neither has an arithmetic error.

| Step | All AZ-93 temperature |
|---|---|
| Coatings notes: sphere, mean environment | -57 C |
| Same sphere, cold environment (q_s 229, q_IR 66 W/m^2) | -65 C |
| Box instead of sphere: the nadir face (largest Earth view, 0.89) is on the tray and adiabatic; the remaining faces average 46 W/m^2 of Earth IR instead of 66; the two largest faces lie along the orbit normal and get no Sun at beta 0 | -78 C |
| One more face blocked, or the box shadowed by ISS structure (E4, NOSUN) | -96 to -103 C |

Use the orbital-heating range for the cold bound. The coatings-notes numbers are a mean
case. The notes say "crude" and add one sentence that the real case is colder, but summary
item 6 and the recommendation list give the mean numbers without that warning.

Corrected numbers for the three quoted cases (cold environment, on-facility attitude):

| Case | Old | New, with direct Sun | New, no direct Sun |
|---|---|---|---|
| All AZ-93 | about -57 C | -64 to -78 C | -101 to -103 C |
| Low-emittance tape on non-radiator faces | about -43 C | -36 to -59 C | -90 to -92 C |
| Black anodize on non-radiator faces | about -19 C | -20 to -33 C (a 0.88); -30 to -39 C (a 0.70) | -96 to -100 C |

Three consequences the notes do not state:

1. A high a/e finish only helps on a face that is sunlit. With no internal power the
   equilibrium does not depend on the size of the emittance, only on absorbed over emitted.
   In ISS shadow the low-e and black options give no useful gain. "Each face with e 0.03
   cuts its loss 30 times" is true for a heated body and misleading for an unpowered one.
2. No finish combination reaches the -20 C lens limit in any cold case above. The best case
   touches -20 C at one beta. The finding of INPUTS section 7 (the cold case does not close
   with coating alone) stands and extends to the non-radiator finishes.
3. The mixed-finish result depends on which face carries which finish and where the Sun is.
   A single ratio r hides this. The model must carry the finish per face.

Time constant: the notes' 3.4 h (e 0.9, -20 C, 5.5 kJ/K) is CONFIRMED. At -60 C it is 5.7 h;
with AZ-93 radiators and VDA elsewhere 7 to 12 h. `orbital_heating.md` quotes 7 h at 196 K.
These agree. All are short against 168 h, so the equilibrium argument holds. The all-low-e
102 h case is not short against one week, but nobody proposes it.

## 4. Passive devices (item 4)

### 4.1 Paraffin thermal switch

| Claim | Check | Verdict |
|---|---|---|
| Closed about 0.6 W/K, open 0.019 W/K (development test) | SAE 2002-01-2273 abstract, re-found by search (SNIPPET) | CONFIRMED as a snippet |
| Closed > 1.2 W/K, open < 0.018 W/K (flight design) | SAE 2002-01-2275 abstract did not show these digits in the reviewer's search | UNRESOLVED |
| Test environment | The 2273 abstract says the test was in 8 Torr of CO2 (SNIPPET) | CORRECTED: the notes omit this |
| "Closed it matches the 0.2 W/K strap" | Series: 0.2 with 1.2 gives 0.171; 0.2 with 0.6 gives 0.150 W/K. With the 0.133 W/K end-to-end strap of the conduction notes: 0.120 and 0.109 W/K | CORRECTED: the closed switch costs 10 to 25 percent of the strap path |
| Open about 10 times lower | 0.2 in series with 0.018 gives 0.0165 W/K, 12 times lower | CONFIRMED |

- Vacuum. The quoted conductances include gas conduction in the Mars atmosphere. In vacuum
  the open value is lower (good) and the closed value depends on dry metal contact at the
  actuator force, which can be lower (bad). No vacuum value for this switch is in the notes.
- Hot case. The conduction review found the camera hot case already marginal (backstop must
  stay below about 8 to 14 C). A series element that removes 10 to 25 percent of the strap
  path makes that worse. The notes present the switch as free in the hot case. It is not.
- Mass and size for a 6 kg payload. The notes leave them OPEN. Reviewer memory (ASSUMED):
  flight paraffin switches of this class are of the order of 0.1 kg and a few tens of mm in
  diameter and height. That is about 2 percent of the payload mass and fits on the
  0.110 m x 0.150 m backstop. Mass and size are realistic. The other points are the real
  obstacles: it is a built-to-order qualified mechanism, not a catalog part (the notes name
  one heritage maker and one prototype); the set point is fixed by the wax; the closing
  force loads the strap end fitting; and the vacuum conductance must be measured.
- The notes' own statement that the open switch does not change the 2-week lens equilibrium
  is right and important. With the switch open the lens follows the cavity by radiation
  (0.003 to 0.056 W/K at -60 C, conduction review) and the motor path (0.01 to 0.02 W/K).
  The cavity is at the structure temperature. The switch buys time (hours), not temperature.

### 4.2 Fastener isolation, recomputed

G = k A / L. M3 washer OD 7 mm, ID 3.2 mm, 1 mm: A = 30.4 mm^2. M4 washer OD 9, ID 4.3:
A = 49.1 mm^2. Steel shank, core 0.85 d, 10 mm, k 14.4 W/m/K.

| Joint | Washer | Shank | Joint = washer + (washer in series with shank) | Notes |
|---|---|---|---|---|
| M3 G10 (k 0.56) | 0.0170 | 0.0074 | 0.0222 W/K | 0.022 |
| M3 Ultem (k 0.22) | 0.0067 | 0.0074 | 0.0102 W/K | 0.010 |
| M4 G10 | 0.0275 | 0.0131 | 0.0364 W/K | 0.036 |
| M4 Ultem | 0.0108 | 0.0131 | 0.0167 W/K | 0.017 |

CONFIRMED: 0.01 to 0.04 W/K per fastener for 1 mm washers. Flags:

- INPUTS says "steel bolts", not stainless. With carbon or alloy steel (k about 45 W/m/K,
  ASSUMED) the M3 shank is 0.023 W/K and the joints rise to about 0.027 (G10) and 0.012
  (Ultem) W/K. Bolt alloy is OPEN.
- INPUTS requires at least two bolts per joint, so a joint is 0.02 to 0.07 W/K or more.
- The values are bulk only. Contact resistance lowers them; a metal bushing or a missed
  washer raises them by a factor of 10.
- Where it can be used. The notes propose isolation "between the imaging assembly node and
  the radiators". The imaging assembly is joined to the structure only through the motor
  (GIVEN) and rotating parts may carry coatings only (GIVEN). The only stationary joint in
  that path is the strap end fitting on the backstop, and a fixed isolator there removes the
  hot-case path as well. Fixed isolation is usable for the lens cover and similar parts only.

### 4.3 Heater battery, recomputed

Hold time = 4 Wh / (G x deltaT).

| G | deltaT 10 K | deltaT 40 K | deltaT 60 K |
|---|---|---|---|
| 0.20 W/K | 2.0 h | 0.5 h | 0.3 h |
| 0.06 W/K | 6.7 h | 1.7 h | 1.1 h |
| 0.02 W/K | 20.0 h | 5.0 h | 3.3 h |

CONFIRMED: 0.02 W/K and 10 K give 0.2 W and 20 h. The 2.6 K whole-payload figure is
CONFIRMED (14.4 kJ / 5.5 kJ/K; 3.0 K with the 4.83 kJ/K of the conduction notes). Flags:

- 0.02 W/K total is not reachable. Open switch 0.017, motor path 0.01 to 0.02, radiation to
  the cavity 0.003 to 0.056 W/K at -60 C: the floor is about 0.03 W/K with low-e coatings on
  the imaging assembly and about 0.06 to 0.09 W/K otherwise.
- 10 K is not the need. The surroundings are at -36 to -100 C (section 3) and the lens limit
  is -20 C. The needed deltaT is 16 to 80 K. At 0.06 W/K and 40 K the battery lasts 1.7 h.
- A heater on the lens node is on the rotating assembly. INPUTS section 6 allows coatings
  only there. The notes do not flag this.
- Cell capacity at -20 C and below is lower than 4 Wh (the notes list it as OPEN).
- Net: the owner's expectation in INPUTS 2.1 (battery too small) is confirmed. The battery
  covers a transient of the order of an hour.

Other arithmetic in section 3 and 4 of the notes re-derived and CONFIRMED: washer and
standoff table, single-shield effective emittance 0.015, open-cavity loss 2.2 W, PCM masses
(0.32 kg per eclipse at 30 W, 60 kg for 2 weeks at 10 W), time-constant table.

## 5. Silver Teflon adhesive near -45 C (item 5)

- The Red Book sentence could not be re-read (section 1.1). UNRESOLVED as a quotation.
- Independent support: the 3M data sheet for adhesive transfer tape 966 lists a low
  temperature service limit of -40 C, says parts should be tested for low-temperature shock
  service, and says that once properly applied, low-temperature holding is satisfactory
  (SNIPPET, search summary of the data sheet). The claim is therefore plausible and
  consistent with the adhesive maker. CONFIRMED in substance.
- Meaning (ASSUMED, general behaviour of acrylic pressure-sensitive adhesives): near the
  glass transition the adhesive becomes glassy. Peel strength falls toward zero and failure
  becomes brittle. Static holding of an undisturbed bond remains. The tape does not fall
  off at -45 C; it loses tolerance to peel loads: edge lifting from the expansion mismatch
  between FEP and aluminum, bubbles, and contact.
- Consequence. Every off-facility cold prediction is below -45 C: -57 C in the coatings
  notes, -86 to -100 C for silver Teflon in `orbital_heating.md`, and the on-facility sink of
  a shaded kickplate is -77 to -93 C. The cold end is also below the -60 C continuous rating
  that the notes quote, for up to 2 weeks. The notes list this only as "adhesion margin is
  OPEN" and still rank the 10 mil tape second with the 5 mil as a variant. The reviewer
  reading is stronger: the tape is outside its stated continuous range in the predicted
  cold case and needs a cold test before it can be carried.
- If it is carried: prefer 5 mil over 10 mil (lower edge stress), rounded corners and
  burnished edges, no tape where the robot or a tool can touch, and a coupon test on a
  6061 plate through the predicted cold soak and several cycles (ASSUMED practice). AZ-93
  and anodize have no such limit.

## 6. Reading of the ICES 2018 paper (item 6)

Quotes checked against the text layer of NTRS 20180004474:

| Quote in the notes | In the paper | Verdict |
|---|---|---|
| "thermal protection is purely passive and rarely reliant on removable protective thermal covers" | Present, EVR section | CONFIRMED |
| "Robotically removed covers/MLI are generally not pursued" | Present, EVR section | CONFIRMED |
| Heaters through robot-compatible power feeds; overnight park in a benign environment | Present | CONFIRMED |
| Small ORU thermal clock about 2 h | "approximately 2 hours for a small ORU" | CONFIRMED |

Reading errors and omissions:

1. Summary item 9 says "removable covers and MLI are generally not used for robotic
   transfers". The paper says something narrower. Its abstract states that the hardware "is
   under passive thermal control, use of optics/multi-layer insulation/heaters" during
   transfer. MLI that stays on the hardware is normal. Only covers or MLI that a robot would
   have to REMOVE are "not pursued". CORRECTED: old "MLI generally not used for robotic
   transfers"; new "robot-removed covers and blankets are not pursued; fixed MLI is a normal
   part of the passive design".
2. The paper says nothing about NASA moving away from MLI. The notes mark their
   interpretation ASSUMED and the Aegis requirement OPEN; that tagging is right. The owner
   statement in INPUTS section 6 stays GIVEN and is not supported or contradicted by [S13].
3. The last bullet of section 4.7 tags "low a/e and low-e finishes, rigid covers, thermal
   mass" as VERIFIED [S13]. The paper says the opposite about finishes: the nominal design
   "generally cold biases the hardware, i.e., low solar absorptance and high thermal
   emittance surface coatings/finishes". It does not recommend low-e finishes or rigid
   covers. It supports heaters, park position, array and radiator positioning, return to
   the airlock, and sometimes a favorable beta. CORRECTED: tag for the finish and cover
   part changes from VERIFIED to ASSUMED.
4. Omitted and relevant: the paper says heaters "may be incorporated in the design of
   External Payloads to maintain temperatures above lower temperature limits at the ONP
   location and/or for preheating prior to transfer operations", and that clocks stop with
   heaters, operational power, or return to the JEM airlock. The paper's time scales are
   hours (small ORU clock about 2 h; transfers over "days" need a park position). The GIVEN
   scenario of up to 2 weeks fully unpowered is far outside the practice the paper
   describes. This does not change the GIVEN; it is a question for Aegis: is the transfer
   tray powered, and what is the real unpowered timeline.
5. The paper treats external payloads as equivalent to ORUs for transfer. That supports
   using it for this payload.

## 7. Consistency with INPUTS.md and the other notes (item 7)

Contradictions and gaps, each stated plainly:

1. Heater on the lens node (notes 4.6, recommendation 9) against INPUTS section 6
   "rotating components: coatings only". Not flagged in the notes.
2. Fastener isolation "between the imaging assembly node and the radiators" (notes 3.5)
   against INPUTS section 4: the only mechanical connection is the motor, and the rotating
   side takes coatings only.
3. Low-e finish on the "mounting-plate exposed area" and on inner cavity walls (notes 3.2,
   recommendation 4) against INPUTS 3.2 and 3.3: the exposed mounting-plate area is the
   cooling design variable, the inner faces "also radiate", and INPUTS section 7 shows the
   external radiator area alone is marginal for 50 W. The notes' claim "without much loss
   of on-facility rejection" is unsupported. Gross emission of 0.0724 m^2 at 40 C is 34 W at
   e 0.86 and 1.2 W at e 0.03. The model must show the hot-case cost per face.
4. Cold-case temperatures (notes 3.1, summary 6) against `orbital_heating.md` 6.2: -57 C
   against -78 to -100 C for AZ-93. Explained in section 3.3. Use the orbital-heating bound.
5. Thermal capacity: the notes use 5.5 kJ/K (INPUTS 7). The conduction notes and their
   review give 4.83 kJ/K. Effect: time constants 12 percent shorter. No conclusion changes.
6. Strap conductance: the notes use the GIVEN 0.2 W/K as the end-to-end value. The
   conduction notes derive 0.082 / 0.133 / 0.176 W/K end to end. The switch and battery
   tables should be read with 0.133 W/K.
7. Emittance values in `orbital_heating.md` (silver Teflon 0.085 / 0.80, clear anodize
   0.35 / 0.80, black anodize 0.88 / 0.85, low-e 0.05) are placeholders that differ from
   the notes' nominals (0.09 / 0.85 for 10 mil, 0.40 / 0.84, 0.88 / 0.86, 0.03). The
   differences are inside the ranges. The model must take one set; the black anodize value
   needs the 6061 correction of section 1.3 in both files.
8. INPUTS 8.3 lists anodize as OPEN and Alodine e < 0.10. The notes give Alodine e 0.04 to
   0.14 (VERIFIED in Kauder). INPUTS should be updated; the 0.14 value is above the INPUTS
   snippet.
9. INPUTS section 7 estimate "-25 to -55 C for anodize": the notes do not compute an
   all-anodize body. `orbital_heating.md` gives -62 to -82 C (E5, E4) for the placeholder.
   The notes' statement that their numbers "match INPUTS 7" holds for AZ-93 only.
10. The notes rate every external finish for ram fluence because the transfer attitude is
    OPEN. Two weeks of ram is about 4 percent of the 6-month fluence. The on-facility
    orientation (GIVEN) decides the fluence: kickplates see grazing atomic oxygen in +XVV.
    Harmless but more conservative than needed.
11. No contradiction found with: candidate list, dimensions and areas (0.0626, 0.0724 and
    0.135 m^2 re-derived), strap rating, MLI avoidance, 4 Wh = 14.4 kJ, eclipse 36 min.

## 8. Verdict table

| Item | Verdict |
|---|---|
| 1. Property table | CONFIRMED for all re-read digits; CORRECTED clear-anodize a high, black-anodize nominal, delta a statement, POSA start value; UNRESOLVED emittance type and all Sheldahl digits |
| 2. Six-month degradation | CONFIRMED AZ-93 0.15 to 0.16, silver Teflon <= 0.10, anodize gain range; CORRECTED 0.23 is a Mir case, anodize gain is not a yearly rate; erosion arithmetic CONFIRMED, fluence is an upper bound |
| 3. Equilibrium estimates | Arithmetic CONFIRMED; CORRECTED as a cold bound |
| 4. Passive devices | Fastener and battery arithmetic CONFIRMED; CORRECTED switch closed-state penalty, test environment, reachable coupling; switch mass and vacuum conductance UNRESOLVED |
| 5. Adhesive at -45 C | CONFIRMED in substance (3M -40 C service limit); quotation UNRESOLVED; consequence understated in the notes |
| 6. ICES 2018 reading | Quotes CONFIRMED; summary item 9 and one VERIFIED tag CORRECTED |
| 7. Consistency | Three conflicts with GIVEN statements, one with `orbital_heating.md`, listed in section 7 |

## 9. Corrected values

| Quantity | Old | New |
|---|---|---|
| Clear sulfuric anodize a, BOL high | 0.50 | 0.70 (Kauder sealed and 7075 rows), or 0.50 only with a controlled specification |
| Clear sulfuric anodize a, EOL high, nickel-acetate seal | 0.56 | 0.59 |
| Black anodize nominal on 6061 | 0.88 / 0.86 | range 0.70 to 0.90; 0.70 / 0.86 from the 6061 flight sample |
| Ratio r, AZ-93 radiators + black anodize | 0.62 | 0.51 to 0.62 |
| Delta a, silver Teflon 10 mil, MISSE | <= 0.01 | <= 0.02 |
| Z-93P contaminated case | 0.16 to 0.23, "ISS" | 0.15 to 0.23, on Mir, 5000 A, 571 ESH |
| AZ-93 a, EOL high for 6 months on ISS | 0.23 | 0.18; 0.23 as a stress case |
| Anodize a gain | +0.01 to +0.06 per year | +0.01 to +0.06 within about 800 ESH (6 months); not a rate |
| Ram fluence per 6 months | 0.7e21 to 1.4e21 O/cm^2 | 0.2e21 to 1.4e21 O/cm^2 (lower end SNIPPET) |
| Kapton erosion per 6 months, ram | 21 to 42 um | 5 to 42 um |
| Unpowered equilibrium, all AZ-93 | about -57 C | -64 to -78 C sunlit; -101 to -103 C shadowed |
| Unpowered equilibrium, low-e tape on non-radiator faces | about -43 C | -36 to -59 C sunlit; -90 to -92 C shadowed |
| Unpowered equilibrium, black anodize on non-radiator faces | about -19 C | -20 to -39 C sunlit; -96 to -100 C shadowed |
| Strap path with closed switch | "matches 0.2 W/K" | 0.15 to 0.17 W/K (0.11 to 0.12 W/K with the 0.133 W/K strap) |
| Switch conductances, environment | not stated | measured in 8 Torr CO2; vacuum values OPEN |
| Battery hold of the lens | 20 h at 10 K and 0.02 W/K | 1 to 7 h at 0.06 W/K and 10 to 60 K; about 0.03 W/K is the floor |
| Radiator emittance used as eH | AZ-93 0.91; 10 mil 0.85; 5 mil 0.78 | low case 0.87; 0.80; 0.74 until the vendors state eH (ASSUMED) |
| MLI in robotic transfers | "generally not used" | only robot-removed covers and MLI are not pursued |

## 10. Sources opened by the reviewer

- AZ Technology, AZ-93 product page (aztechnology.com/product/1/az-93). Opened.
- Finckenor, Golden, Kravchenko, NASA/TP-2013-217498, NTRS 20140003183. Opened (text layer).
- Kauder, NASA/TP-2005-212792, NTRS 20070014757. Opened (text layer; tables 4.1, 4.2, 4.4,
  4.5 and section 3.2).
- Henson, Iovine, ICES 2018, NTRS 20180004474. Opened (text layer).
- Henninger, NASA RP-1121, NTRS 19840015630. Fetched; scanned images only; not read.
- Sheldahl Red Book (jbc-tech.com copy). Fetched; encrypted with extraction restricted; not
  read.
- SNIPPET only: SAE 2002-01-2273 and 2002-01-2275 abstracts; 3M adhesive transfer tape 966
  data sheet; NASA TM on MISSE-9 to MISSE-15 polymer experiment fluences (NTRS 20240000755
  and 20250003756); optics.org listing for the TEMP 2000A.
