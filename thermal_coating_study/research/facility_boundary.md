# Facility and ISS Boundary Conditions (ELC-3 on-facility, off-facility transfer)

Topic owner: research agent "facility boundary". Scope: boundary conditions that the ISS and the
host facility impose on the payload. This is research for strategy; it is not the thermal model.

Status tags follow INPUTS.md section 0: GIVEN, DERIVED, VERIFIED (source opened), SNIPPET (search
snippet only), ASSUMED (placeholder, needs confirmation), OPEN.

Coordinate words: ISS body frame in +XVV: +X ram (forward), -X wake (aft), +Y starboard,
-Y port, +Z nadir, -Z zenith (VERIFIED, Proposers Guide Fig. 4.2.3-2 and APM frame figure).

---

## 0. Sources actually opened

| Ref | Document | How opened | Notes |
|---|---|---|---|
| [PG] | External Payloads Proposer's Guide to the ISS, GSFC 420-01-09 Change 01, 2015 (explorers.larc.nasa.gov ISS-External-Payload-Proposers-Guide.pdf) | full PDF read | Quotes SSP 57003-ELC Rev D thermal requirements. Not a design-to document. 2015 configuration. |
| [M7B] | Jaworske and Siamidis, "Overview of MISSE 7B", NASA Glenn, NTRS 20090015384 | full PDF read | Thermal Desktop model on ELC-2, worst cases. |
| [M16] | Plis et al., "Laboratory and environmental impacts of space weathering ...", NTRS 20230014023 | full PDF read incl. Fig. 2 | MISSE-16 on MISSE-FF, measured temperatures. |
| [TAMU] | TAMU-SPIRIT web page (engineering.tamu.edu/research/tamu-spirit.html) and flyer PDF | fetched | Facility on ELC-3, MISSE-FF based. |
| [DSR] | NASA ISS Daily Summary Reports 2019-01-02, 2019-01-03, 2019-01-07, 2020-03-12, 2021-04-26, 2022-07-29 | fetched | MISSE Transfer Tray operations. |
| [ESA] | ESA image page "Bathed in sunlight" (2026-07) | fetched | High-beta period description. |
| [WIKI] | Wikipedia "ExPRESS Logistics Carrier" | fetched | ELC sites; internal conflict noted. |

Could not open: ISS External Payload Accommodations slides (LaRC, binary, unreadable), the Aegis
briefing PDF (binary unreadable), TAMU-SPIRIT Quick Reference Guide 2026 (binary unreadable; only a
search summary is available: "up to 12 SCs, three carriers per side", "one nadir SC slot unoccupied"
-> SNIPPET). SSP 51071 itself was not found as a public file; the Proposers Guide quotes the
governing ELC IRD (SSP 57003-ELC Rev D) and is used instead.

---

## 1. Where ELC-3 is and what surrounds it

### 1.1 Location (VERIFIED unless tagged)
- ELC-3 is on the port truss segment P3, upper (zenith-facing) attach site [PG sec. 3.1: "ELC3 is
  port zenith"; Fig. 3.1.1-2 "ELC-3 Port upper, 2 Zenith payload sites"].
- [WIKI] body text says P3 UCCAS-1 (zenith); its infobox says S3 (wrong). [PG] Fig. 3.1.4-1 power
  diagram labels UCCAS-1 as ELC-1 "P3 Lower" and UCCAS-2 as ELC-3 "P3 Upper". The UCCAS numbering
  conflicts between sources; "P3, zenith side" is consistent in all of them. Not important for
  thermal.
- ELC-3 sits near the port end of P3, i.e. close to the port Solar Alpha Rotary Joint (SARJ, between
  P3 and P4) and therefore close to the port photovoltaic array wings on P4 and P6 (DERIVED from
  truss order P1-P3-SARJ-P4-P5-P6; ASSUMED distance from ELC-3 to the SARJ of a few metres).
- ELC-3 has two ExPA payload sites, both near its zenith end [PG Fig. 3.1.1-2, Table 3.1.6-1]:
  - Site PFAP3, inboard side, optimum viewing ram/zenith.
  - Site PFAP5, outboard side, optimum viewing wake/zenith.
- ExPA sites on ELC-1..3 are on opposite sides of the carrier [PG sec. 3.4.8]. The contamination
  map (PG Table 3.4.8-1) marks the ELC interface face of the ELC-3 site 3 envelope as -Y and of site
  5 as +Y. DERIVED: the ExPA mounting plane is vertical with its normal along ISS +/-Y; a site-3
  payload projects starboard (inboard), a site-5 payload projects port (outboard).
- DERIVED consequence: a MISSE-FF type box on an ELC-3 ExPA has four "side" faces that point ram,
  wake, zenith and nadir, and an end face that points away from the ELC (port for site 5,
  starboard for site 3). This matches the MISSE-FF face names (ram, wake, zenith, nadir) [M16; TAMU
  guide SNIPPET mentions a nadir slot].
- Which ELC-3 site TAMU-SPIRIT uses: OPEN. [WIKI] lists ELC-3 FRAM-3 = CODEX (2024) and FRAM-5 =
  TSIS; whether either was vacated for TAMU-SPIRIT was not found.
- TAMU-SPIRIT is "modeled after the MISSE Flight Facility" and the first flight carries the facility
  plus pallet carriers [TAMU] (VERIFIED). Its web page also states that, due to its orientation, the
  ISS external cameras cannot view the carriers (VERIFIED, statement only).

### 1.2 What a payload on the NADIR face sees, per direction
Geometry: the payload hangs below the facility nadir face; its mounting plate (zenith side) is
bolted to the pallet carrier (GIVEN). The facility nadir face is above the P3 truss top, because
ELC-3 sits on the zenith side of P3 and the payload sites are near the ELC zenith end (VERIFIED
location, DERIVED consequence). The [PG] fish-eye images (Fig. 3.1.6-5, 3.1.6-6) were taken at the
ExPA, not at the nadir face, and show only ram/wake and zenith hemispheres, so the nadir-face
picture below is DERIVED from those images plus geometry. Pink areas in those images are the whole
array SWEEP (all SARJ angles); the instantaneous array blockage is much smaller.

Blockage = view fraction of that face's hemisphere filled by station hardware (excluding Earth).
All fractions ASSUMED (engineering estimate from the fish-eyes and geometry) unless noted.

| Payload face direction | Site 5 (outboard, nominal guess) sees | Site 3 (inboard) sees | Blockage low / nom / high |
|---|---|---|---|
| Zenith | Facility pallet and mounting plate (conductive interface) | same | 1.0 (GIVEN geometry) |
| Nadir | ELC-3 lower structure and ORUs (ATA, HPGT per PG Fig. 3.1.1-2), P3 truss top 2 to 4 m below (ASSUMED height), Earth beyond truss edges | ELC lower ORUs (CTC), P3 truss | 0.30 / 0.50 / 0.70 |
| Starboard | ExPA, ELC-3 outboard side wall and ORUs very close: mostly blocked | P3/P1 truss, P1 radiators (ASSUMED in view), Lab/Node below horizon, starboard arrays as a thin far sliver ([PG] Fig. 3.1.6-6 ram view shows starboard edge mostly open) | site 5: 0.60 / 0.75 / 0.90; site 3: 0.10 / 0.20 / 0.30 |
| Port | Port SARJ, P4-P6 truss near horizon, port PV array wings (P4 and P6, plus rollout arrays added since 2021, SNIPPET-level knowledge) sweeping the whole port half; photovoltaic radiator on P4 (ASSUMED in view) | ExPA and ELC-3 inboard side wall: mostly blocked | site 5: 0.10 / 0.20 / 0.35; site 3: 0.60 / 0.75 / 0.90 |
| Ram | Mostly open sky and Earth; truss/ELC below horizon; neighbor pallet carriers on the same nadir face if they are arranged along X (OPEN) | [PG] Fig. 3.1.6-6: mostly open, array slivers at port/starboard edges | 0.10 / 0.25 / 0.40 |
| Wake | [PG] Fig. 3.1.6-5 (site 5 aft view): starboard third dark structure, nadir band structure, port half array sweep | similar, mirrored | 0.15 / 0.30 / 0.45 |

Owner belief check ("starboard blocked, port clear"):
- Starboard blocked: CORRECT only if the facility is on the OUTBOARD site 5, where the ELC-3 body
  is on the starboard side of the facility. If the facility is on the INBOARD site 3, the ELC body
  is on the port side and the starboard view is fairly open (toward P1/S0, 30 to 50 m to the
  starboard arrays). DERIVED.
- Port clear: NOT CORRECT as a deep-space view. From site 5 the whole port half-sky is swept by the
  port array wings (VERIFIED, pink in PG Fig. 3.1.6-5), and the SARJ and P4 truss sit near the port
  horizon. The instantaneous array view factor is small (estimate 0.05 to 0.20, ASSUMED) but it is
  time-varying, the array backsides are hot in sunlight, and at high positive beta the arrays can
  shadow the port side of ELC-3 (DERIVED geometry below). Treat port as "mostly space with a
  moving warm/cold array".
- The nadir face itself does not look at clean Earth. It looks down at ELC-3 and the P3 truss. The
  GIVEN statement "lenses see the Earth the whole time on-facility" must be confirmed against the
  real nadir view (OPEN; ask Aegis for a nadir fish-eye).

### 1.3 Temperatures of surrounding hardware (for sink estimates)
None of these were found in an opened source. All ASSUMED (typical published-order values), to be
replaced if Aegis or NASA provides data.

| Hardware | Cold (C) | Hot (C) | Comment |
|---|---|---|---|
| PV array blanket (front/back) | -90 | +70 | Low mass; follows sun/eclipse within minutes. Backside faces ELC-3 when sun is on port side. |
| Photovoltaic radiator / main HRS radiators (ammonia) | -40 | +10 | Fluid near 2 to 10 C; radiator surface below that. |
| Truss structure, ELC frame, ORUs (white coated) | -60 | +60 | Large range; position dependent. |
| Pressurized modules (MLI covered) | -60 | +60 | Far from ELC-3; small view factor. |
| Facility (TAMU-SPIRIT) body and pallet | see sec. 3 | see sec. 3 | Treat as coupled boundary. |
| "Outside of ISS" popular extremes | -157 | +121 | VERIFIED [ESA], but these are surface extremes, not sink values. Do not use directly. |

### 1.4 Effective IR sink of the blocked part, per direction (DERIVED)
T_eff = (F_b T_hw^4 + (1 - F_b) (3 K)^4)^(1/4), Earth and sun excluded (they enter separately through
the unblocked fraction in the orbital-heating model). Values with the low/nom/high pairs of
section 1.2 and 1.3:

| Direction | Low (F_b, T_hw) -> T_eff | Nominal -> T_eff | High -> T_eff |
|---|---|---|---|
| Port (site 5) | 0.10, -90 C -> -170 C | 0.20, -20 C -> -104 C | 0.35, +70 C -> -9 C |
| Starboard (site 5) | 0.60, -50 C -> -77 C | 0.75, -10 C -> -28 C | 0.90, +50 C -> +42 C |
| Starboard (site 3) | 0.10, -60 C -> -153 C | 0.20, -20 C -> -104 C | 0.30, +30 C -> -49 C |
| Nadir | 0.30, -60 C -> -116 C | 0.50, -10 C -> -52 C | 0.70, +60 C -> +31 C |
| Ram | 0.10, -60 C -> -153 C | 0.25, -10 C -> -87 C | 0.40, +50 C -> -16 C |
| Wake | 0.15, -60 C -> -141 C | 0.30, -10 C -> -79 C | 0.45, +50 C -> -9 C |

Modeling advice: do not use one T_eff per face in the final model. Use two radiative "station"
nodes per face (blockage F_b at T_hw) plus space (3 K, VERIFIED [PG] sec. 3.4.6) plus Earth/sun from
the orbital-heating model, and sweep F_b and T_hw.

### 1.5 Requirements on our radiators from the ELC IRD (VERIFIED, [PG] sec. 3.1.3, quoting SSP 57003-ELC Rev D)
- Payload heat rejection shall be met by radiation to the environment, radiators inside the FRAM
  payload envelope.
- Active radiator surfaces shall have a cumulative view factor no greater than 0.1 to any ISS
  radiator or any generic envelope on another S3/P3 site.
- Surfaces viewing ISS or other payloads shall have specular reflectivity of 10 percent or less
  (SSP 57003 Rev H). Relevant to the silver Teflon candidate (specular second-surface mirror):
  FLAG for the coatings agents; Aegis may impose this through its facility ICD (OPEN).
- These apply to the facility as the ExPA payload; Aegis flows them down (ASSUMED).

---

## 2. Published flight temperature data and models

### 2.1 MISSE-16 on MISSE-FF [M16] (VERIFIED text; figure values read from the plot, +/- 3 C)
- Host: MISSE-FF (Aegis), on ELC-2 (ELC-2 location VERIFIED from [WIKI]: S3 zenith side; MISSE-FF
  installed there April 2018). [M16] itself does not name the ELC.
- Faces used: ram, zenith, wake (no nadir data). Slots "ram 3", "zenith 3", "wake 3".
- Period: MSCs installed 2022-07-31 to 2022-08-02; data mid-Aug 2022 to Mar 2023; exposure 193 d
  (wake), 173 d (zenith), 183 d (ram).
- Extremes (text): minimum -34.3 C, Dec 2022, swing side, wake MSC; maximum +44.8 C, Oct 2022,
  swing side, zenith MSC.
- Sensors: Fig. 2 gives "mount side" and "swing side" of each MSC (MSC opens like a book: the mount
  half stays on the facility, the swing half folds out). Sensor type, location and mounting are NOT
  described (VERIFIED absence). Whether the data are monthly extremes of continuous telemetry or of
  sparse samples: not stated (OPEN).
- Beta angles: NOT given in the paper (VERIFIED absence). OPEN; can be computed from dates by the
  orbital-heating agent.

Monthly min / max read from [M16] Fig. 2 (C, approximate):

| Face, side | Aug | Sep | Oct | Nov | Dec | Jan | Feb | Mar |
|---|---|---|---|---|---|---|---|---|
| Ram swing min / max | -7 / 15 | -1 / 39 | -17 / 41 | -1 / 39 | -22 / 33 | -1 / 35 | -15 / 42 | 1 / 35 |
| Ram mount min / max | 9 / 30 | 10 / 38 | -6 / 35 | -1 / 36 | -13 / 29 | -1 / 37 | -10 / 34 | 15 / 43 |
| Zenith swing min / max | -3 / 34 | -1 / 31 | -15 / 45 | -2 / 38 | -22 / 32 | -1 / 35 | -17 / 43 | 2 / 38 |
| Zenith mount min / max | 3 / 30 | 6 / 33 | -11 / 33 | -1 / 36 | -17 / 32 | -1 / 36 | -13 / 38 | 19 / 38 |
| Wake swing min / max | -8 / 37 | -10 / 37 | -25 / 38 | -11 / 39 | -34 / 26 | -11 / 30 | -26 / 38 | 0 / 36 |
| Wake mount min / max | 10 / 27 | 10 / 34 | -10 / 31 | -1 / 37 | -17 / 29 | -1 / 35 | -10 / 38 | 16 / 40 |

Observations (DERIVED):
- Mount sides (closest analog to "facility-side" structure) ranged about -17 C to +43 C over six
  months. That is wider than the owner's 0 to 30 C, on both ends.
- Cold dips repeat in Oct, Dec and Feb on all faces at once, which points to a station-level driver
  (beta-angle season, attitude, or array shadowing), not to a face-specific one.
- All faces have similar maxima (about 35 to 45 C). Face differences show mainly in the minima;
  wake swing is coldest.
- MSCs were powered (heaters/cameras) during the mission (MSCs "powered off" 2023-03-27, VERIFIED),
  so these are powered-carrier temperatures with unknown heater behavior (OPEN).

### 2.2 MISSE 7B model [M7B] (VERIFIED)
- Location ELC-2; hardware chromic anodize (alpha 0.44, eps 0.56). Thermal Desktop with an ISS
  model including neighbors, ELC manifest ULF3-ULF5, BOL/EOL optics.
- Cases: altitude 278 and 500 km, beta -75 to +75 in 10 deg steps, roll/pitch/yaw offsets
  (+XVV), with/without orbiter: 27 cases. Face heating rates 0 to 620 W/m2.
- Example (beta +55, 500 km, roll=pitch=yaw=15 deg, BOL): port face highest, about 580 to 615
  W/m2 sunlit; wake to about 525; nadir peaks about 330; zenith about 250; ram and starboard below
  about 200 (read from Fig. 3). DERIVED: at high positive beta the port side is the sun side.
- Results (Table 2): nominal powered hot 24 C (ram), 50 C (wake); nominal cold -45 C (ram), -40 C
  (wake) at beta -65 to -75; unpowered cold -83 C (ram), -65 C (wake); unpowered below -60 C for
  beta < -45 deg.
- Beta -65 to -75 occupied not more than about 2 percent of the mission; beta -45 to -75 not more
  than about 5 percent (their estimate).
- The model showed station shadowing events in the sunlit part of the orbit at the ELC location.

Strategy relevance: an UNPOWERED anodized box on an ELC reached -65 to -83 C in model cold cases.
Our off-facility phase is unpowered and our candidate coatings have lower alpha/eps than chromic
anodize (0.79), so -60 C or colder is credible off-facility (consistent with INPUTS sec. 7).

---

## 3. Thermal interface of the external site and the mounting surface

### 3.1 What the ISS documents say (VERIFIED [PG] sec. 3.1.3 / 3.3.3, quoting SSP 57003-ELC Rev D)
- ELC sites are strictly thermally passive; no active thermal interface. Payload thermal control by
  coatings, blankets, heaters, heat-pipe radiators.
- "The external payload must not use the ELC as a heat sink and must not employ thermal control
  methods that reject heat to neighboring payloads."
- AFRAM/PFRAM temperature limits -93 C to +127 C; AFRAM-to-PFRAM difference at berthing not more
  than 102 C.
- Unpowered survival: 6 h in translation configuration and during planned power-downs (FRAM
  payloads); 7 h for JEM-EF payloads.
- Space sink 3 K. Environment table (ELC): cold solar 1321 W/m2, albedo 0.2, OLR 206 W/m2, 500 km;
  hot 1423 W/m2, 0.4, 286 W/m2, 278 km. (Note: differs from INPUTS 8.1 SNIPPET albedo set; pass to
  orbital-heating agent.)
- Heater power to an ExPA payload: two 120 Vdc heater buses, 300 W each (facility level, not ours).
- Payload thermal model must be Thermal Desktop/SINDA compatible, at most 500 geometric and 500
  mathematical nodes (facility level).
- No contact conductance value for the ExPA/FRAM interface is published in [PG] (VERIFIED absence).
- For comparison only (Columbus EPF, not ELC): site temperature with no payload attached -72 to
  +48 C; the payload "should not rely on conductive heat exchange across the integrated payload to
  EPF interface"; reflected solar plus IR from payload onto other segments limited to 30 W/m2
  average, 60 W/m2 local (VERIFIED [PG] sec. 3.3.3). JEM-EF passive interface: 10 +/- 5 W/K,
  -45 to +65 C (VERIFIED, different facility).
- Induced environments: payloads must be compatible with induced thermal environments from docking
  and docked vehicles and with thermal interaction with other segments (Columbus text, VERIFIED).
  Contamination: design-to 130 Angstrom/year; ELC-3 site 3 and 5 forecasts exceed 130 A/yr on some
  faces only at -40 C receiver temperature (e.g., site 5 +X face 198 to 249 A/yr at -40 C; site 3 +Z
  (nadir) face 208 to 324 A/yr at -40 C) (VERIFIED [PG] Tables 3.4.8-1..3). DERIVED: cold nadir-
  facing surfaces near ELC-3 collect contamination, which raises solar absorptance over 6 months;
  relevant to end-of-life alpha of the coatings.
- Plume heating: no number found for ELC-3. OPEN (ask whether ELC-3 sites see Soyuz/Progress/
  Dragon approach or reboost plumes; MISSE-16 recorded two Russian vehicle coolant leaks directed
  away from MISSE-FF [M16]).

### 3.2 Assessment of the owner's 0 to 30 C
- 0 to 30 C is GIVEN as an Aegis sensor-based estimate. The MISSE-16 mount-side data (same facility
  family, other ELC) show roughly -17 to +43 C monthly extremes (VERIFIED from figure). The
  Columbus no-payload site range is -72 to +48 C. Aegis's own design guideline is -46 to +55 C
  (GIVEN).
- Conclusion (DERIVED): 0 to 30 C is plausible as an orbit-average or typical band of a massive
  powered facility structure, but it is not a bounding range. Use it as the NOMINAL band, not as the
  design limits.
- Unknowns that decide which number applies: where the earlier sensor was (pallet interface vs
  carrier deck vs electronics box), which face, which beta seasons, and whether facility heaters
  were active (OPEN; see sec. 7 questions).

### 3.3 How to model the mounting plate
Recommendation (DERIVED):
1. Do NOT use a fixed-temperature boundary. A fixed 0 to 30 C plate is an infinite heat sink/source
   and directly violates the spirit of "do not sink heat into the facility": the model would show
   the plate quietly absorbing tens of watts.
2. Model the mounting plate as our own node (aluminum, mass and area from CAD, exposed margins
   radiating) connected by a contact conductance G_if to a facility boundary node at T_fac.
3. Treat T_fac as a slowly varying boundary (large facility mass), constant per case or a small
   orbital swing (ASSUMED +/- 5 C), swept low / nominal / high (sec. 6).
4. Sweep G_if: 0 (adiabatic, isolated), nominal, high. Report the net heat flow Q_if into the
   facility for every case and treat |Q_if| above an Aegis-agreed allowance as a design failure, not
   as a cooling path. Until Aegis gives an allowance, design so that the orbit-average Q_if is about
   zero or into the payload at the hot case (ASSUMED rule).
5. Design intent options: (a) thermally isolate the mount (titanium/G-10 washers, low G_if) so the
   payload is self-sufficient: robust to unknown T_fac; or (b) couple well and accept the facility
   temperature as a stabilizer: only acceptable if Aegis approves a heat-flow allowance. Option (a)
   matches the requirement text; option (b) helps eclipse stability. This is a key strategy choice.

---

## 4. Off-facility sequence

### 4.1 What the operations records show (VERIFIED [DSR], [M16], [PG])
- Crew installs carriers on the MISSE Transfer Tray (MTT) inside the JEM, installs the JEM ORU
  Transfer Interface (JOTI) and the MTT on the JEM airlock slide table, then the JEM airlock is
  depressurized (2020-03-12; 2022-07-26/27 for MISSE-16).
- A "JEM RMS Small Fine Arm deployment" step is listed in the MSC installation activity (2020-03-12,
  2022-07-27). Its exact role was not stated.
- Ground robotics extract the MTT from the JOTI on the slide table and move it to the facility site
  with the Mobile Transporter (2019-01-02: "transferred to the ELC-2 site via the Mobile
  Transporter").
- The SPDM (Dextre) then transfers carriers one by one: "SPDM Operations in support of MISSE Sample
  Transfers" on 1/3 and 1/4/2019; MSC installs 1/3 to 1/4/2019; crew removes the MTT from the
  slide table 1/7/2019. In April 2021 (MISSE-14): MSC transfers 4/23, trolley ops 4/24, MT moves
  on 4/25 to bring the MTT back to the JEM airlock. MISSE-16 MSC installation: 2022-07-31 to
  2022-08-02.
- [PG]: Dextre and SSRMS work together; ground controllers in Houston run them; robotic transfer of
  a payload from a vehicle to an ELC takes about 6 h; robotic clearance and impact rules apply.
- DERIVED duration evidence: in published cases the tray was outside for about 2 to 5 days in total
  (airlock depress to tray return). The GIVEN "up to 1 week transfer + up to 1 week worksite" is a
  conservative envelope; keep it as GIVEN but note that history is shorter.
- Where exactly the MTT is held during the worksite phase (on the SPDM, on the SSRMS, on an EOTP,
  on a Mobile Base System platform, or on the ELC) was NOT found. OPEN.
- How carriers sit on the MTT: 8 carriers per tray (SNIPPET, AFRL/Aegis); 3 or 4 carriers loaded in
  the logged cases (VERIFIED 2020-03-12: three; 2022-07-27: four). Which faces are shielded by the
  tray or by neighbors: OPEN.
- MISSE-16 was installed 2022-07-31..08-02 but first data were taken in mid-August [M16], so there
  can be a further gap of days to weeks between installation and checkout/power (VERIFIED for that
  mission). [TAMU] also says checkout can take "a few days to a few weeks". DERIVED: the unpowered
  period may extend beyond the off-facility phase into the first on-facility days (installed but not
  yet powered, aperture open). Add this as a case.

### 4.2 Thermal constraints and "thermal clocks"
- ELC requirement: survive 6 h unpowered in translation configuration (VERIFIED [PG]). This is the
  only published "clock". Carrier-level stays on the MTT clearly exceed 6 h (DERIVED from the
  dates), so Aegis must already carry an MTT survival analysis or accept the risk (OPEN; ask).
- Dragon trunk survival thermostats switch on below -30 C (VERIFIED [PG] sec. 5.2.2.2) - indicates
  the program's view of "cold" for unpowered cargo, not a requirement on us.
- A NASA robotics paper (ICES 2018, SNIPPET) states robotic transfers can be staged to occur in a
  favorable thermal environment but take longer than EVA transfers. Possible lever: request
  transfer timing (beta season) and tray attitude. OPEN.
- Inside the depressurized JEM airlock with the outer hatch closed, the payload faces airlock walls
  near cabin temperature: benign (ASSUMED). Exposure starts when the slide table extends outside.

### 4.3 Transfer vs worksite severity (DERIVED)
- Payload radiative time constant: C = 6.1 kg x 900 J/kg/K = about 5.5 kJ/K (INPUTS DERIVED);
  external area about 0.165 m^2 (envelope 0.20 x 0.15 x 0.15 m, GIVEN), eps 0.85, T 230 K: radiative
  conductance about 0.39 W/K; tau about 4 h. Any phase longer than about 12 h reaches its orbit-
  average equilibrium. So the severity of transfer vs worksite is set by the orbit-average
  environment (attitude, shadowing, blockage, beta), not by duration.
- Transfer (tray on arm or MT, away from structure, arbitrary but constant LVLH attitude): more open
  sky, fewer warm neighbors, possibly a face fixed toward deep space; colder in most cases. Can also
  be hotter if a dark face is held sun-facing at high beta.
- Worksite (tray parked near ELC-3 and truss): more blockage by warm structure, possible station
  shadowing; usually milder cold but still unpowered.
- The owner's expectation (transfer worse than worksite, 4 deep-space faces vs 2) is DERIVED-
  plausible for the cold case but must be bounded, not assumed: sweep tray attitude over the six
  axis-aligned orientations and both beta extremes.
- Eclipse fraction matters most at low |beta| (about 0.39 at beta 0, INPUTS DERIVED). Coldest
  unpowered case: low |beta| or a high-beta case where the payload sits in station shadow.

---

## 5. Station attitude, beta, arrays

- Attitude statistics (VERIFIED [PG] Table 3.4.1-1): +XVV torque equilibrium attitude (TEA) 95
  percent of flight time; -XVV, +/-ZVV, +/-YVV together less than 5 percent.
- Allowed attitude envelopes (VERIFIED [PG] Table 3.1.3-2): +XVV and -XVV any beta -75..+75;
  +YVV only for beta -75..+10; -YVV only for beta -10..+75; +/-ZVV max 3 h. TEA typical yaw -7..0,
  pitch -10..+2, roll -1.5..+1.5 deg (requirement envelope wider: yaw to +15 or -15, pitch -20..+15,
  roll +/-15) (VERIFIED [PG] Table 4.2.3-1).
- -XVV ("flying backwards") is used for hours around Dragon reboosts and some Soyuz dockings, then
  back to +XVV (SNIPPET, ISS handbook entries 2025-2026). In -XVV, ram and wake swap and port and
  starboard swap (DERIVED): the "blocked" side of the payload becomes the sun side at a given beta.
- YVV at high beta (beta > 60 deg) was used in older operations to protect Progress batteries
  ("barbeque mode") (SNIPPET, ISS handbook 2004 entry). Rare in recent catalogs (SNIPPET).
- High-beta periods: above 60 deg several times per year; a 2026 period peaked at 74 deg with only
  one night pass of about 3.5 min over 5 to 10 July (VERIFIED [ESA]); "2-4 times a year" (SNIPPET).
- Arrays: "The solar arrays continuously track the Sun, but during high beta periods, some of the
  arrays shadow others" (VERIFIED [ESA]). A specific array "feathering" schedule for high beta was
  not found (OPEN). Arrays are also commonly parked or feathered for dockings, EVA and loads
  (ASSUMED, not verified here).
- What this changes for ELC-3 (DERIVED geometry):
  - At high positive beta the sun is on the port side (consistent with [M7B] Fig. 3, port face
    hottest at beta +55). For a site-5 payload, the port kickplate (Jetson side) is then the sun
    face for most of the orbit: this is the hot case.
  - The port array wings are a few to tens of metres outboard of ELC-3. A sun ray from ELC-3 at
    beta 70 deg crosses the array plane about 2 m off the gimbal in Y for a 20 m separation
    (DERIVED), so the P4/P6 wings can partly shadow ELC-3 at high positive beta depending on SARJ
    and beta-gimbal angles. Magnitude OPEN; it can only reduce the hot case, so the conservative hot
    case ignores it, and the array BACKSIDE (hot in sunlight) then adds IR to the port face.
  - At high negative beta the sun is on the starboard side; for site 5 that side is the ELC wall,
    so the payload is shaded on starboard and the ELC wall warms: a milder case for us, unless the
    station flies -XVV.
  - [M7B] model shows shadowing events at the ELC-2 location during the sunlit arc (VERIFIED); expect
    the same type at ELC-3.

---

## 6. Recommended boundary conditions (low / nominal / high)

| Item | Low (cold) | Nominal | High (hot) | Status / basis |
|---|---|---|---|---|
| Facility boundary node T_fac (on-facility) | -20 C | +15 C | +45 C | DERIVED from MISSE-16 mount sides (about -17..+43 C) and GIVEN 0..30 C as nominal band. Also run -46 / +55 C (GIVEN Aegis guideline) as survival bounds. |
| Contact conductance plate-to-facility G_if | 0 W/K (adiabatic) | 1 W/K | 5 W/K | ASSUMED; sweep. Real bolt pattern/area OPEN. Report Q_if every case. |
| T_fac orbital swing | 0 | +/- 5 C | +/- 10 C | ASSUMED (massive facility) |
| Space sink | 3 K | 3 K | 3 K | VERIFIED [PG] |
| Station blockage and hardware temperature per face | sec. 1.2/1.4 low | nominal | high | ASSUMED; must be a sweep |
| Site | site 5 (outboard) | site 5 | site 3 (inboard) checked as variant | OPEN which site |
| Attitude | +XVV TEA (pitch -10 deg) | +XVV TEA (pitch about -5 deg, yaw about -3 deg) | +XVV and -XVV both; YVV at high beta as sensitivity | VERIFIED statistics; offsets ASSUMED within VERIFIED envelope |
| Beta for on-facility | low-beta (0 deg, max eclipse) and -75 | sweep -75..+75 | +75 (sun on port, near-continuous sun) | VERIFIED range |
| Array shadowing on ELC-3 at high beta | 50 percent sun blocked (sensitivity) | 0 | 0 | OPEN; conservative hot ignores it |
| Off-facility tray attitude | worst of 6 axis orientations, one face fixed to deep space, no tray shielding | 2 faces shielded by tray/neighbors | worst sun-facing orientation at beta +75 | GIVEN "attitude must be bounded"; shielding OPEN |
| Off-facility blockage | 0 (free space on arm) | 0.2 (near structure) | 0.5 (parked against ELC/truss) | ASSUMED |
| Off-facility duration | 2 x 7 d (GIVEN) | 2 to 5 d total outside (VERIFIED history) | - | Equilibrium after about 12 h (DERIVED), so duration matters only for cumulative cold exposure |
| Installed-but-unpowered on facility | aperture open, no power, 0 to 3 weeks | - | - | DERIVED from [M16] / [TAMU] checkout delays |
| Environment constants | 1321 W/m2, albedo 0.2, OLR 206 | orbital-heating agent | 1423 W/m2, 0.4, 286 | VERIFIED [PG] ELC table; reconcile with INPUTS 8.1 |

Must be sensitivity sweeps because they cannot be known now: facility site (3 vs 5), T_fac, G_if,
per-face blockage and hardware temperature, neighbor carriers on the nadir face, array shadowing at
high beta, tray attitude and shielding off-facility, unpowered duration after installation,
end-of-life alpha (contamination on cold nadir-facing surfaces).

Strategy-level findings (DERIVED):
1. The payload cannot count on a 0 to 30 C cold plate. Isolate the mount and design the payload to
   be self-sufficient, or get an explicit heat-flow allowance from Aegis.
2. Port is the sun side at high positive beta and sees the port arrays; starboard is blocked only on
   the outboard site. The Jetson-on-port layout puts the largest heat source on the face that gets
   the hottest environment at high +beta: check this case early.
3. The nadir view is partly structure, not open Earth: less Earth IR/albedo than a free nadir face
   but warmer structure IR. The lens Earth-view statement needs confirmation.
4. Off-facility and early-unpowered cases dominate the cold design; the phases reach equilibrium in
   hours, so a 4 Wh battery cannot change equilibrium; only alpha/eps and conductive isolation of
   the lenses can.

---

## 7. Questions for Aegis that do not require release of the controlled thermal model

Facility and site
1. Which ELC-3 ExPA site does TAMU-SPIRIT occupy: inboard (PFAP3) or outboard (PFAP5)?
2. On the nadir face, where is our pallet carrier among the three slots, and what is in the
   neighboring slots (geometry and powered/unpowered)?
3. Can you share a MAGIK-type fish-eye (or a sketch with angles) from the nadir-face carrier
   position, looking nadir, port, starboard, ram and wake? This is a picture, not the model.
4. Distance from the nadir face down to the P3 truss top, and what ORUs are directly below.

Earlier flight data (the 0 to 30 C figure)
5. Where exactly was the sensor that gave 0 to 30 C (pallet interface plate, carrier deck, electronics
   box)? Which facility, which face, which months, and which beta range did it cover?
6. Is 0 to 30 C an orbit-average band, a daily min/max, or a mission min/max? Were facility heaters
   active and at what set points?
7. Can you share the MISSE-FF mount-side min/max by month (similar to the published MISSE-16 plot)
   for nadir-face carriers, if any exist?

Mechanical/thermal interface
8. Pallet carrier plate material, thickness, finish, and the contact area and bolt pattern (number,
   size, torque) of our interface. Is a thermal isolator (washers/spacers) allowed or required?
9. What net heat flow into the facility is acceptable (orbit average and peak), and is "do not sink
   heat" meant as zero, as a number, or as "do not rely on it"?
10. Facility-side temperature limits at the interface for survival and operation.

Optics and contamination
11. Is the 10 percent specular-reflectivity limit (SSP 57003) flowed down to us? (affects silver
    Teflon)
12. Any contamination forecast for the nadir face of the facility at ELC-3?

Off-facility
13. Where is the transfer tray held during the worksite phase (SPDM, SSRMS, EOTP, ELC, other), and
    in what LVLH attitude typically?
14. How are carriers arranged on the tray; which of our faces are covered by the tray or neighbors?
15. Typical elapsed time from airlock depress to installation and to first power-on for recent
    missions; any thermal constraint (clock) Aegis or NASA applied to unpowered carriers on the
    tray, and can transfer timing avoid low-beta/long-eclipse periods?
16. Is there any heater or keep-alive power on the tray or via the SPDM umbilical during transfer?

Station operations
17. Does Aegis receive advance notice of -XVV, YVV, or array park/feather periods, and did earlier
    carriers see temperature excursions linked to them?
</content>
</invoke>
