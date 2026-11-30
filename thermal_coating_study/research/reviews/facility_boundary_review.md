# Review of research/facility_boundary.md (independent check)

Role: checker only. The reviewed file was not edited. Inputs used: INPUTS.md, the reviewed file,
and public sources re-opened by the reviewer. Nothing else in the repository was read.

Status tags as in INPUTS.md section 0. In this review VERIFIED means the reviewer opened the source
and read the passage. "Notes" means research/facility_boundary.md. Units SI; temperatures in deg C.

Verdict words: CONFIRMED (source re-opened, claim holds), CORRECTED (claim changed, old and new
given), UNRESOLVED (could not be confirmed; treat as OPEN).

---

## 0. Sources re-opened by the reviewer

| Ref | Source | Result |
|---|---|---|
| [PG] | External Payloads Proposer's Guide to the ISS, GSFC 420-01-09 Change 01 (2015), full PDF | Opened. Working URL: explorers.larc.nasa.gov/HPSMEX/SMEX/pdf_files/ISS-External-Payload-Proposers-Guide.pdf. The 2019APSMEX/MO path returns 404. The Guide states that it is not a design-to document. |
| [M16] | Plis et al., NTRS 20230014023, full PDF incl. Fig. 2 | Opened. |
| [M7B] | Jaworske and Siamidis, NTRS 20090015384, full PDF | Opened. |
| [TAMU] | engineering.tamu.edu/research/tamu-spirit.html | Opened (page text through a summarizing fetch). |
| [DSR] | NASA ISS Daily Summary Reports 2019-01-02, 2019-01-04, 2019-01-07, 2020-03-12, 2021-04-26, 2022-07-27, 2022-07-29, 2022-08-03, 2022-08-05 | Opened (summarizing fetch; quoted fragments only). |
| [INL] | ISS National Lab facility page for MISSE-FF | Opened (summarizing fetch). |
| [LIU] | Liu et al., "Effect of Concurrent UV Irradiation and Contamination on Silver Coated Teflon Radiator Surface", Aerospace Corp., NASA Contamination Workshop 2017 | Opened, full slides. |

Not re-opened (claims that rest on them stay at the Notes' own tag and are UNRESOLVED here):
[ESA] page, [WIKI] page, TAMU flyer and Quick Reference Guide, ICES 2018 robotics paper, ISS
handbook entries, SSP 57003 / SSP 57003-ELC themselves (only quoted through [PG]), SSP 51071.

---

## 1. Item 1 - ELC-3 location and the nadir view

### 1.1 Location: CONFIRMED (VERIFIED [PG])
- Sec. 3.1: "ELC2 is starboard zenith, ELC4 is starboard nadir, ELC3 is port zenith, and ELC1 is
  port nadir."
- Fig. 3.1.1-2: ELC-3 "Port upper, 2 Zenith payload sites"; site PFAP5 wake/zenith, site PFAP3
  ram/zenith. Table 3.1.6-1 agrees. Outboard side also carries SASA, HPGT, ATA; inboard side SPDM
  arm and CTC-5.
- Fig. 3.1.4-1 labels UCCAS-2 as ELC-3 (P3 upper).
- Sec. 3.4.8: sites on ELC 1 to 3 are on opposing sides of the carrier. Contamination tables give
  the ELC interface face of the site 3 envelope as -Y and of site 5 as +Y. The Notes' derivation
  (site 3 projects inboard/starboard, site 5 projects outboard/port) follows from this. CONFIRMED
  as DERIVED.
- Pink in the fish-eye figures: "areas swept by the ISS solar (photovoltaic) arrays as they track
  the sun". CONFIRMED.

Not supported by an opened source (stay ASSUMED/OPEN): distance from ELC-3 to the port SARJ ("a
few metres"), height of the facility nadir face above the P3 truss ("2 to 4 m"), which site
TAMU-SPIRIT occupies, slot position of the pallet carrier on the nadir face.

### 1.2 "A nadir-facing payload looks at ELC and truss, not open Earth": UNRESOLVED
The claim is plausible but is stated more firmly than its basis allows.
- [PG] has fish-eye views for ELC-3 only in the aft (site 5), forward (site 3) and zenith
  directions (Figs. 3.1.6-5, 3.1.6-6). There is NO nadir fish-eye and no port or starboard
  fish-eye. The viewpoint is at the ExPA (about 0.56 m in toward the ExPA centre and 0.41 m up),
  not at a carrier on the facility nadir face. VERIFIED absence.
- So every entry in the Notes' per-direction table for nadir, port and starboard is a geometric
  inference, not a reading of a figure. The Notes say this in sec. 1.2 ("DERIVED from those images
  plus geometry", fractions "ASSUMED"). That tagging is correct.
- The text below the table is firmer than the tags: "Port clear: NOT CORRECT", "The nadir face
  itself does not look at clean Earth. It looks down at ELC-3 and the P3 truss", and strategy
  finding 3 "The nadir view is partly structure, not open Earth". These read as findings. They
  are ASSUMED until Aegis supplies a nadir view. The Notes' "VERIFIED, pink in PG Fig. 3.1.6-5"
  for the port side is verified only for the aft and zenith hemispheres of site 5, not for a
  port-looking face on the nadir side of the facility.
- Site and position dependence: REAL. Inboard vs outboard site swaps which side is walled by the
  ELC. The slot on the nadir face and the neighbour carriers change ram/wake blockage. Height
  above the truss sets nadir blockage (see sec. 6 of this review).
- Reviewer geometry check (DERIVED, with ASSUMED truss width 4.6 m): a nadir-facing element
  centred above a long strip of half-width 2.3 m at height h has view factor
  2.3 / sqrt(2.3^2 + h^2): 0.75 at h = 2 m, 0.61 at 3 m, 0.50 at 4 m. This supports the Notes'
  direction (large nadir blockage) and suggests their high bound (0.70) is not bounding.
- Thermal blockage and optical line of sight are different questions. The Notes use hemispherical
  blockage to cast doubt on the lens Earth view. A lens with a narrow field of view needs only a
  clear boresight cone. Neither is established by an opened source.

### 1.3 Comparison with MISSE-FF on ELC-2: UNRESOLVED
- [INL] VERIFIED: MISSE-FF is on ELC-2 "near the solar arrays" and holds "three MISSE experiment
  carriers on each facility face (ram, wake, zenith and nadir)". The page does not say what the
  nadir carriers see. VERIFIED absence.
- [M16] has no nadir carrier data. [M7B] Fig. 3 gives a nadir-face heating trace for ELC-2 (peak
  about 310 to 330 W/m^2 in one case), which shows the modelled nadir face receives Earth-side
  flux, but it does not give a blocked fraction.
- [TAMU] VERIFIED: "Due to the orientation of TAMU SPIRIT, we are unable to use the ISS's camera
  to view SC's/PC's." No face directions, no site, no temperatures are given on that page.
- No opened source describes the nadir field of view of either facility. The question must go to
  Aegis (the Notes' question 3 is the right one).

---

## 2. Item 2 - "must not use the ELC as a heat sink": CONFIRMED (wording), scope clarified

Exact text, [PG] sec. 3.1.3 (VERIFIED): "Thermal Conduction: The external payload must not use
the ELC as a heat sink and must not employ thermal control methods that reject heat to
neighboring payloads (SSP 57003-ELC, Revision D, Section 3.4.4.3)."

Scope:
- The subject is "the external payload", i.e. the ExPA/FRAM-level payload (here the host
  facility), relative to the ELC and to neighbouring ExPA payloads.
- It says nothing about heat flow between a hosted sub-payload and its host facility. That rule,
  if any, is an Aegis flow-down. The owner's GIVEN statement (told by Aegis not to sink extra
  heat into the facility) is the only basis for it. The Notes say so in sec. 1.5 ("Aegis flows
  them down (ASSUMED)"); sec. 3.3 item 1 ("directly violates the spirit of") and item 5 ("Option
  (a) matches the requirement text") lean on the ELC text more than it supports.
- The text is quoted through a 2015 proposer's guide, not from the IRD. Current revision and
  wording of SSP 57003-ELC were not opened.

---

## 3. Item 3 - 10 percent specular reflectivity limit

### 3.1 Wording and source: CONFIRMED
Exact text, [PG] sec. 3.1.3 (VERIFIED): "Payload Surface Specular Reflectivity: External payload
surfaces with a view to any ISS or other external payload surface shall have a specular
reflectivity of 10% or less (SSP 57003, Revision H, Section 3.4.3)."
- The source is SSP 57003 Rev H (generic attached-payload IRD), not SSP 57003-ELC. The Notes cite
  it correctly in the bullet but place it under a heading that names SSP 57003-ELC Rev D.
- [PG] gives no size threshold, no waveband, no measurement method and no exemption. VERIFIED
  absence. The underlying IRD was not opened.

### 3.2 Applicability to small sub-payload surfaces: UNRESOLVED
- As worded it applies to any external surface with a view to ISS or other payload hardware. By
  the Notes' own view table that is every side face of this payload.
- Whether Aegis flows it down, and whether small areas are waived in practice, is OPEN (the
  Notes' question 11 covers it).

### 3.3 Does it constrain silver Teflon tape: likely yes; not source-verified for a number
- Reviewer general knowledge, NOT source-verified: standard smooth silvered FEP is a second-
  surface mirror; most of its solar reflectance is specular, far above 10 percent. No opened
  source gave a specular reflectance value.
- [LIU] VERIFIED: "Roughening the smooth SCT surface is proposed to reduce the specular
  reflection". Smooth sample roughness 0.02 um RMS, abraded 3.23 um RMS. So diffuse (roughened)
  silver Teflon exists for exactly this reason.
- [LIU] VERIFIED penalty: "Abraded silver coated Teflon (SCT) showed faster degradation than the
  smooth counterpart" (solar absorptance rise under contamination plus UV; e.g. about 0.14
  abraded vs 0.11 smooth at the same exposure point in that test). This matters here because
  [PG] forecasts contamination above the design value at ELC-3 on cold surfaces.
- SNIPPET only: a non-specular silver Teflon tape was developed at NASA Langley and tested for
  Orbiter radiators (NTRS 19810023654). Not opened.
- "Diffuse/embossed variants are the usual answer": UNRESOLVED. Their existence and purpose are
  supported; "usual on ISS payloads" is not. Diffuse white coatings are the other common answer
  (reviewer general knowledge, not source-verified).

---

## 4. Item 4 - MISSE-16 and MISSE 7B numbers: CONFIRMED (numbers), CORRECTED (context)

### 4.1 MISSE-16 [M16] (VERIFIED)
- Text: temperature "did not go down below negative 34.3 C" (Dec 2022, swing side, wake MSC) and
  did not rise above 44.8 C (Oct 2022, swing side, zenith MSC). CONFIRMED.
- Fig. 2 re-read independently: the Notes' monthly table agrees within about 3 C. Mount sides
  span about -17 to +43 C. CONFIRMED.
- Install 2022-07-31 to 08-02, first data mid-August, exposure 193 / 173 / 183 d, powered off
  2023-03-27, no ELC name, no sensor description, no beta angles. CONFIRMED.

Context the Notes omit or state loosely (CORRECTED):
- OLD: -34.3 C is the wake swing-side minimum. NEW: same number, but [M16] reports a hardware
  anomaly: the wake 3 and ram 3 swing sides opened only PARTIALLY. The -34.3 C extreme comes from
  a partially opened swing half, so its view to space differs from a fully open carrier.
- OLD: "Mount sides (closest analog to 'facility-side' structure)". NEW: mount and swing are both
  halves of the sample carrier (exposed sample decks). The mount half is attached to the
  facility but is not facility structure and is not the interface plate. Using -17 to +43 C as a
  proxy for the mounting-surface temperature is ASSUMED, not DERIVED.
- Imaging in [M16] ran at daily, then weekly, then monthly cadence. If temperatures were logged
  with images, monthly min/max come from sparse samples and the true extremes can be wider. The
  Notes flag the sampling question as OPEN; keep it OPEN.
- INPUTS sec. 8.2 "-34 C (wake) to +45 C (zenith)" can be upgraded from SNIPPET to VERIFIED, with
  the caveat that both values are swing-side values.

### 4.2 MISSE 7B [M7B] (VERIFIED)
- Chromic anodize alpha 0.44, eps 0.56; 27 cases; 278 and 500 km; beta -75 to +75 deg in 10 deg
  steps; heating 0 to 620 W/m^2; Fig. 3 values; Table 2 values (nominal hot 24 C ram / 50 C wake;
  nominal cold -45 C ram / -40 C wake at beta -65 to -75 deg; off-nominal cold -83 C ram / -65 C
  wake; below -60 C for beta below -45 deg; 2 percent / 5 percent of mission). CONFIRMED.

Context (CORRECTED):
- OLD (Notes sec. 2.2): "an UNPOWERED anodized box on an ELC reached -65 to -83 C". NEW: MISSE 7B
  is an opened, hinged Passive Experiment Container on ELC-2 with ram-facing and wake-facing
  halves. The -83 / -65 C values are model results for ram-side and wake-side experiment
  hardware in the "off nominal" case where the active experiments are not powered. The carrier
  stays attached to the ELC. It is not a free, closed, fully unpowered box.
- The cold worst case occurs at high NEGATIVE beta (-65 to -75 deg), i.e. near-continuous sun
  with the sun on the far side and the ram and wake faces at grazing incidence or shadowed. It
  is not a low-beta long-eclipse case, and it is for ELC-2 (starboard truss). Transfer to ELC-3
  needs the mirror-image check (which beta sign puts the ELC between the sun and the payload).
- The 2 percent / 5 percent occupancy figures are the paper's estimate for that mission.
- Consequence for the Notes' sec. 5 bullet "At high negative beta ... a milder case for us":
  UNSUPPORTED. [M7B] shows that the high-beta case with the sun blocked by station hardware is
  the cold extreme, not a mild case. A payload shaded by the ELC for most of an orbit without
  eclipse relief can be the on-facility cold case. The Notes' table in sec. 6 does list beta -75
  in the cold column; the sentence in sec. 5 conflicts with it.

---

## 5. Item 5 - attitude statistics, 6 h survival, tray durations

### 5.1 +XVV 95 percent: CONFIRMED with caveat
[PG] Table 3.4.1-1 (VERIFIED): "+XVV Torque Equilibrium Attitude (TEA)" "95% of Flight Time";
all other attitudes "< 5% of Flight Time". Table 3.1.3-2 envelopes and Table 4.2.3-1 TEA ranges
as quoted in the Notes: CONFIRMED.
Caveat: this is a 2015 planning table in a proposer's guide. It is not a measured statistic for
the mission period. The Notes' sec. 6 entry "VERIFIED statistics" should read "VERIFIED 2015
planning value".

### 5.2 6 h unpowered survival: CONFIRMED with scope caveat
Exact text (VERIFIED [PG]): "Unpowered Survival: All external payloads shall be able to survive
six (6) hours without power in the translation configuration and during on-orbit power-downs
(planned loss of power) (SSP 57003-ELC, Revision D, Section 3.4.4.1.1)." Also "This process may
take 6 hours for robotic transfer to the ELC ... from the Dragon".
Scope: a minimum survival requirement on the ExPA/FRAM-level payload for transfer from a visiting
vehicle trunk. It does not describe or bound the transfer-tray sequence through the JEM airlock.
The Notes say this correctly in sec. 4.2. "7 h for JEM-EF payloads": CONFIRMED.

### 5.3 Transfer-tray durations "2 to 5 days": CORRECTED
OLD (Notes sec. 4.1 and sec. 6): "in published cases the tray was outside for about 2 to 5 days
in total (airlock depress to tray return)"; "history is shorter" than the GIVEN envelope;
table entry "2 to 5 d total outside (VERIFIED history)".
NEW (VERIFIED [DSR], [M16]; quoted fragments):
- 2019 (MISSE-10): tray extracted from the JOTI on the slide table 2019-01-02 and moved to the
  ELC-2 site; MSC installs 01-03 and 01-04; "MISSE Transfer Tray (MTT) Install on JOTI" planned
  for the evening of 01-04; crew removed the tray from the slide table 01-07. Away from the
  airlock about 2.5 d; extraction to crew removal about 5 d.
- 2020: three MSCs on the tray, tray on the slide table and airlock depressurized 2020-03-12;
  exchange "later this week". End date not checked.
- 2021 (MISSE-14): MSC transfers 04-23, trolley operations 04-24, MT move 04-25 to bring the tray
  back. Start date not checked.
- 2022 (MISSE-16): four MSCs installed on the tray and tray installed 2022-07-27; MSC
  installation on the facility 07-31 to 08-02 [M16]; "MTT JOTI Install" (tray back at the
  airlock) 08-03; return carriers removed from the slide table 08-05. The outbound carriers were
  on the tray, unpowered, for about 4 to 6 d before installation; tray loading to tray return was
  about 7 d.
So the supported range is about 2.5 d to about 7 d per cycle, not 2 to 5 d. The dates of airlock
depressurization and of tray extraction in 2022 were not found, so the split between "in the
depressurized airlock" and "outside" is OPEN. History does not show the GIVEN 1 week transfer to
be clearly conservative; at least one cycle came close to it.
- Citation error: the Notes cite a DSR of 2022-07-29. That report contains no MISSE item. The
  relevant 2022 reports are 07-27, 08-03 and 08-05.
- Lead, not a finding: the 2022-07-27 ground activities list "SPDM Enhanced ORU Temporary
  Platform" next to the MISSE setup. This may answer where the tray is held during the worksite
  phase. Keep OPEN and ask Aegis.
- [TAMU] VERIFIED: checkout "could take anywhere from a few days to a few weeks"; experiments
  "would be unpowered for periods of time during installation and de-installation"; carriers
  reach the robotics team "through an airlock". The Notes' installed-but-unpowered case is
  supported.

---

## 6. Item 6 - blockage fractions and effective sink temperatures (ASSUMED)

Arithmetic: the T_eff table (sec. 1.4) reproduces from the stated formula. Envelope area
0.165 m^2, radiative conductance 0.39 W/K at 230 K and eps 0.85, tau about 3.9 h: all reproduce.

Tagging: the tables carry ASSUMED correctly. The following places present guesses as results and
should be read as ASSUMED:
- "Owner belief check" verdicts "CORRECT only if" and "NOT CORRECT" (sec. 1.2).
- Strategy findings 2 and 3 (sec. 6).
- "VERIFIED statistics" for attitude (see 5.1 above).

Ranges that look too narrow or are unsupported:
- Nadir blockage 0.30 / 0.50 / 0.70. The strip estimate in 1.2 of this review gives 0.50 to 0.75
  for the truss alone at 4 m to 2 m height, before ELC ORUs and facility self-blockage are added.
  Suggested sweep: high bound 0.90. The low bound 0.30 needs a height above about 7 m or a
  largely open truss; keep it only as an optimistic case.
- Ram and wake high bounds (0.40, 0.45) do not include neighbour carriers on the same face,
  which the Notes themselves list as OPEN. A neighbour carrier a few centimetres away can fill
  most of a side-face hemisphere. Suggested: separate "facility and neighbour carrier" blockage
  (close, near facility temperature) from "station" blockage (far, wide temperature range).
- Hardware temperatures in sec. 1.3 have no opened source (the Notes say so). The low and high
  T_eff cases pair low blockage with cold hardware and high blockage with hot hardware. The
  cross cases (high blockage with cold hardware, low blockage with hot hardware) are not in the
  table and can be the governing ones for a face that needs to reject heat.
- T_eff excludes Earth. For side faces Earth fills a large part of the unblocked hemisphere, so
  the listed T_eff values are well below the real radiative sink. The Notes warn against using
  T_eff directly; that warning should be kept with the table wherever it is copied.
- Contact conductance G_if 0 / 1 / 5 W/K. No source. Reviewer judgment, NOT source-verified: a
  bolted aluminium plate of up to 0.03 m^2 can plausibly reach 10 W/K or more; the JEM-EF passive
  interface in [PG] is 10 +/- 5 W/K (different hardware, order of magnitude only). Suggested high
  bound 15 W/K. Note that even 1 W/K exceeds the payload's total radiative conductance (about
  0.4 W/K at 230 K, about 0.8 W/K at 293 K, DERIVED), so the facility coupling dominates the
  on-facility heat balance unless the mount is isolated. The result is first-order sensitive to
  an unsourced number.
- T_fac -20 / +15 / +45 C rests on the mount-side proxy discussed in 4.1 of this review. ASSUMED,
  not DERIVED.
- Off-facility blockage 0 / 0.2 / 0.5 and "2 faces shielded": ASSUMED, no source. Fine as a
  sweep; not a nominal.

Unsupported geometry sentence (CORRECTED):
- OLD (sec. 5): "A sun ray from ELC-3 at beta 70 deg crosses the array plane about 2 m off the
  gimbal in Y for a 20 m separation (DERIVED)".
- NEW: at beta 70 deg the sun direction is 20 deg from the Y axis. Over 20 m of travel in Y the
  ray moves 20 m x tan(20 deg) = about 7.3 m in the X-Z plane, not 2 m, and the offset is not
  "in Y". The 20 m separation is itself ASSUMED. The qualitative statement (port arrays can
  shadow ELC-3 at high positive beta) stays plausible and OPEN.

Other small points:
- Beta sign convention (positive beta puts the sun on the port side in +XVV) rests on one [M7B]
  figure for ELC-2. Consistent, but confirm with the orbital-heating work.
- Contamination list is incomplete. [PG] also shows site 5 +Z at 18.9 to 22.9 nm/year and site 3
  +X at 15.1 nm/year (2015) at a -40 C receiver, above the 13 nm/year design value. The Notes
  list only site 5 +X (19.8 to 24.9 nm/year) and site 3 +Z (20.8 to 32.4 nm/year). The Guide
  attributes most exceedances to an adjacent ORU.

---

## 7. Item 7 - consistency with INPUTS.md

### 7.1 Corrected source statement
- OLD (Notes sec. 0): "SSP 51071 itself was not found as a public file".
- NEW: search results show "External Payloads Proposer's Guide to the ISS, SSP 51071 Baseline"
  (2017) posted on NASA LaRC pages (essp.larc.nasa.gov/EVI-6/pdf_files/ and
  explorers.larc.nasa.gov/2021APMIDEX/pdf_files/). SNIPPET; not opened by the reviewer. It is the
  successor of the 2015 guide and should be opened before the 2015 wording is used for design.

### 7.2 Contradictions between the Notes and GIVEN statements (listed, not decided)
1. INPUTS 3.1: owner believes ISS structure blocks the starboard view and that port, ram and
   wake see deep space. Notes: starboard is blocked only on the outboard site (5); on the
   inboard site (3) port is the blocked side; port is swept by the port arrays and is not a clean
   deep-space view. Basis of the Notes: DERIVED/ASSUMED.
2. INPUTS 2.2: "The lenses see the Earth the whole time on-facility." Notes: the nadir face looks
   at ELC-3 and the P3 truss; Earth view must be confirmed. Basis: ASSUMED geometry; no nadir
   view image exists in the opened sources.
3. INPUTS 2.2: mounting surface 0 to 30 C (Aegis estimate). Notes: not bounding; use -20 / +15 /
   +45 C and -46 / +55 C. Basis: MISSE-16 carrier mount-half data from another ELC (proxy).
4. INPUTS 2.2: the plate "is still expected to stabilize temperature through eclipse". Notes
   strategy finding 1: "The payload cannot count on a 0 to 30 C cold plate. Isolate the mount".
   Isolation removes the stabilizing path the owner expects.
5. INPUTS 2.1: off-facility up to 1 week transfer plus up to 1 week worksite. Notes: history is
   2 to 5 d and the GIVEN value is conservative. Reviewer finding in 5.3: history is about 2.5 to
   7 d per tray cycle, so the gap to the GIVEN value is smaller than the Notes state.
6. INPUTS 2.1: owner expects 4 faces to deep space off-facility. Notes sec. 6 nominal: "2 faces
   shielded by tray/neighbors". Basis: ASSUMED.
7. INPUTS 8.1 (SNIPPET): albedo 0.25 / 0.30 / 0.35, solar 1315 to 1322 and 1414 to 1422 W/m^2,
   Earth IR 241 W/m^2. Notes (VERIFIED [PG] Table 3.1.3-1): cold 1321 W/m^2, albedo 0.2, OLR
   206 W/m^2, 500 km; hot 1423 W/m^2, 0.4, 286 W/m^2, 278 km. The Notes flag this.
8. INPUTS 8.2 (SNIPPET): MISSE-16 "-34 C (wake) to +45 C (zenith)". Not a contradiction; the
   values are VERIFIED but are swing-side values, one from a partially opened carrier.

Consistent with INPUTS: 4 Wh battery cannot change equilibrium; envelope, mass and heat capacity
values; Aegis guideline -46 to +55 C used as survival bounds; mounting-plate normal nadir.

---

## 8. Verdict summary

| Item | Verdict |
|---|---|
| 1 ELC-3 location | CONFIRMED |
| 1 Nadir face sees ELC/truss, not open Earth | UNRESOLVED (plausible; ASSUMED; site, slot and height dependent; no nadir view in any opened source; MISSE-FF comparison not answerable from public pages) |
| 2 "must not use the ELC as a heat sink" | CONFIRMED wording; scope is ExPA-level payload vs ELC, not sub-payload vs facility |
| 3 10 percent specular limit | CONFIRMED wording and source (SSP 57003 Rev H sec. 3.4.3 via [PG]); flow-down to a sub-payload and "usual" use of diffuse silver Teflon UNRESOLVED; diffuse variant exists and degrades faster under contamination (VERIFIED [LIU]) |
| 4 MISSE-16 and MISSE 7B numbers | CONFIRMED numbers; context CORRECTED |
| 5 95 percent +XVV, 6 h survival | CONFIRMED with scope caveats |
| 5 Tray history 2 to 5 d | CORRECTED to about 2.5 to 7 d |
| 6 Blockage and sink values | Tagged ASSUMED in tables; several ranges too narrow; three statements CORRECTED or UNSUPPORTED |
| 7 Consistency with INPUTS | 7 contradictions with GIVEN or SNIPPET inputs listed for the owner; 1 source statement CORRECTED |
