# ELC-3 Site 3, nadir slot N3: geometry for the on-facility environment

Topic: where the facility sits on ELC-3, which side of the payload the ELC is on, and what
the sky regions and the `facility_underside` rectangle of `environments/on_facility.json`
hold after the Aegis answers of 2026-12-01.

Tags: GIVEN (owner statement; an Aegis statement relayed by the owner is "GIVEN 2026-12-01,
Aegis"), VERIFIED (source opened), SNIPPET (search summary only), DERIVED (computed here from
VERIFIED, GIVEN or ASSUMED inputs), ASSUMED (placeholder), OPEN.

Frame used throughout: the site frame of `on_facility.json` (+x ram, +y starboard, +z nadir,
origin at the centre of the mount footprint, mount plane z = 0, the mount side is z < 0).
Sky azimuth runs from +x toward +y; elevation is positive toward zenith (-z).

---

## 1. Site 3 is the inboard site

Answers (GIVEN 2026-12-01, Aegis):
- 5, the nadir slot: "You can probably have your pick as most others have not sought that
  location. I imagine N3 would probably be best for Earth viewing."
- 6, the site and the size: "ELC-3 Site 3. Facility dimensions are roughly 46" L x 34" W x
  38" H." (1.168 x 0.864 x 0.965 m)
- 7, the attitude: "The majority of the time the Facility is LVLH, Ram is truly Ram etc.
  Sometimes the ISS does weird orientations for various reasons (even flying backwards or
  sideways), but infrequently. The polar plots are CUI, but the TAMU SPIRIT program has them
  and can share/show them to you as appropriate. Ask to see the document "EC-4833", which
  they have in their CUI Box."

Owner decisions (GIVEN 2026-12-01): mirror the on-facility geometry to Site 3; adopt slot N3.
The earlier statement "ISS structure blocks the starboard view; port, ram and wake see deep
space" (INPUTS 3.1) is superseded until the polar plots are seen.

Evidence in the Proposer's Guide [PG] (all VERIFIED):
- Sec. 3.1.1 (p. 18): "ELC2 is starboard zenith, ELC4 is starboard nadir, ELC3 is port
  zenith, and ELC1 is port nadir."
- Fig. 3.1.1-2 (p. 20): "ELC-3 / Port upper / 2 Zenith payload sites / Site PFAP5 is
  Wake/Zenith / Site PFAP3 is Ram/Zenith". The circled site is at the ram/zenith corner of the
  inboard view. DERIVED: PFAP3 is at the ram end of the zenith edge of the deck; the deck
  extends from it toward wake (-x) and nadir (+z). The inboard view also shows the robotic
  arm (SPDM) and a CTC ORU on that side.
- Table 3.1.6-1 (p. 34): "ELC-3 / P3 Upper / ExPA 5 Wake/Zenith ... ExPA 3 Ram/Zenith".
- Sec. 3.4.8 (p. 98): "The payload sites on ELCs 1-3 are located on opposing sides of the
  carrier ELC."
- Table 3.4.8-1 (p. 99): "Gray cells represent the payload interface surfaces with the ELC".
  Row "ELC3 - Site 3": gray in the -Y column. Row "ELC3 - Site 5": gray in +Y. So the Site 3
  mounting face is -y (port) and the facility projects +y (starboard). The Site 3 nadir face
  is red (324 A/year at -40 C); the text links most red cells to "an adjacent ORU on the
  ELC".
- Cross-check: row "ELC2 - Site 3" is gray in +Y, so MISSE-FF on ELC-2 Site 3 projected port,
  which is inboard for a starboard ELC. "Site 3 = inboard" holds on both ELCs (DERIVED).

What is on Site 3 now: CODEX was installed at ELC-3 site 3 in November 2024 (SNIPPET, NASA
text; ELC-3 FRAM-3 in [WIKI], VERIFIED earlier). "Its operations ended in September 2025"
([NASA-CODEX], VERIFIED). No statement of its removal was found. The TAMU page says only
"Express Logistics Carrier 3" and a launch in August 2027 ([TAMU], VERIFIED). Only Aegis
places TAMU-SPIRIT on Site 3.

Earlier notes: `zenith_view.md` and `facility_boundary.md` assumed the outboard site PFAP5
(`zenith_view.md` 2.2). Now apply:
- the Site 3 columns of `facility_boundary.md` 1.2 and 1.4 (port mostly blocked 0.60 / 0.75 /
  0.90; starboard 0.10 / 0.20 / 0.30);
- the mirror rule of `zenith_view.md` 6.2 (row for site PFAP3): the patch to az [190, 350]
  deg, the cone to -y, the free end of the facility to starboard.

Attitude: no installation pitch or roll is entered (`placement.rotate` stays empty). Aegis
states that the facility is LVLH most of the time. The +8 deg pitch of MISSE-FF on ELC-2
(SNIPPET, `zenith_view.md` F10) is not carried over. Off-nominal station attitudes are
"infrequent" and are not modelled.

## 2. Sky regions

All three regions are on the `station` node (+50 C hot / -50 C cold, ASSUMED) and are
ASSUMED placeholders.

| Region | Shape | Extent | Stands for |
|---|---|---|---|
| `elc_deck_upper` | patch | az [190, 350] deg, el [0, 90] deg | ExPA plate and ELC-3 deck on the port side, above the mount plane (mirror of az [10, 170]) |
| `elc_wall_port` | cap | toward -y, half angle 60 deg | inboard side of ELC-3 and its equipment, close on the port side |
| `starboard_far` | patch | az [30, 150] deg, el [-45, -16] deg | truss, radiators and modules below the horizontal on the starboard side |

Both port regions are on the same node, so their overlap does not change the result.

View fraction of the cap (DERIVED): a cap of half angle theta centred on the normal of a
face fills sin^2(theta) of its view. sin^2(60 deg) = 0.866^2 = 0.75: the Site 3 port value of
`facility_boundary.md` 1.2 (range 0.60 to 0.90). The cap reaches 60 deg below the horizontal
toward -y, so it also covers a part of the Earth for the port face (limb 19.3 deg below the
horizontal at 410 km, `zenith_view.md` 5.3).

View fraction of the starboard patch for a face with normal +y (DERIVED):
F = (1/pi) x (cos az_lo - cos az_hi) x [el/2 + sin(2 el)/4] from el = 16 to 45 deg.
- cos 30 - cos 150 = 0.866 + 0.866 = 1.732.
- [el/2 + sin(2 el)/4] at 45 deg = 0.3927 + 0.2500 = 0.6427; at 16 deg = 0.1396 + 0.1325 =
  0.2721; difference 0.3706.
- F = 1.732 x 0.3706 / pi = 0.204. Site 3 starboard value of `facility_boundary.md` 1.2:
  0.20 (range 0.10 to 0.30).

The patch lies below the path of the Sun: the Sun elevation in LVLH is asin(cos beta cos u),
at most asin(cos 75 deg) = 15 deg from the horizontal at beta -75 deg. The patch starts at
16 deg below the horizontal. The starboard face keeps its direct Sun. Below 19.3 deg the patch
covers a part of the Earth; above it, space.

Fish-eye views for Site 3 ([PG] Fig. 3.1.6-6, p. 37, VERIFIED): forward (ram) and zenith only.
The viewpoint is at the ExPA, 0.56 m (22 in) toward its centre and 0.41 m (16 in) up, not at a
nadir slot. Pink areas are the sweep of the solar arrays over all joint angles.
- Forward: the port rim, zenith to nadir, is dark structure (ELC and ExPA); the band toward the
  centre is the port array sweep; the starboard half is mostly open with a thin sliver of the
  starboard arrays at the rim; a structure item sits in the starboard-nadir quadrant; truss
  lines the nadir rim.
- Zenith: the port third is dark structure, the rest of the port half is the port array
  sweep; the starboard half is open with a starboard array sliver at the rim.
- No aft, nadir, port or starboard view exists for Site 3 (Table 3.1.6-1 marks them "-").
The three regions follow this picture: a wall on the port side, an open starboard side with
structure low on it.

Consequence for the Sun (DERIVED from the regions):
- The Jetson (port kickplate) now faces the ELC wall.
- Positive beta (Sun on the port side, within 15 deg of the horizontal at beta +75 deg): the
  Sun is inside the port cap; the port face is shaded.
- Negative beta (Sun on the starboard side): the Sun passes above `starboard_far`; the
  starboard (motor) face is sunlit.
- This is the reverse of the earlier PFAP5 set, where the starboard cone shaded the starboard
  face and the port face had its Sun.

Half-turn option: a half turn of the payload on the carrier (`placement.rotate`, about z, 180
deg) puts the Jetson on the open starboard side and turns the lenses from ram to wake. It is a
design option for the owner, not adopted.

Polar plots: the regions are placeholders for the plots of EC-4833. That document is CUI,
held by the TAMU SPIRIT program. Its content must not be copied into this repository. Only
the regions derived for the model may be entered, after the owner clears them.

## 3. Facility dimensions, slot N3 and the facility underside

Assignment of 46 x 34 x 38 in to the site axes ([PG] Fig. 3.1.1-3 and 3.1.1-4, VERIFIED:
ExPA envelope footprint 46 x 34 in (1.168 x 0.864 m), height 49 in (1.245 m) off the plate):

| Size | Axis | Confidence |
|---|---|---|
| 38 in (0.965 m) | y, away from the ELC (starboard) | DERIVED, high: 46 x 34 in equals the envelope footprint; 38 in fits in the 49 in height; the photo of the QRG (Fig. 2) shows the carriers with their long axes away from the base |
| 34 in (0.864 m) | x, ram-wake | ASSUMED, 50 / 50: the clocking of the ExPA at Site 3 is not stated |
| 46 in (1.168 m) | z, zenith-nadir | ASSUMED, the other of the two |

Carrier pitch (DERIVED): three PCs side by side along x: 0.864 / 3 = 0.288 m. This lies in
the 0.25 to 0.29 m read from the MISSE photo (`zenith_view.md` 2.3). Gap to a neighbour
0.288 - 0.241 = 0.047 m (even spacing ASSUMED).

PC plate in the model: x +/-0.1205 m, y +/-0.2225 m (0.241 x 0.445 m, 9.5 x 17.5 in), long
axis along y, payload centred (ASSUMED).

`facility_underside` spans (DERIVED from the ASSUMED layout):
- x: N3 at the ram end. The ram edge of the facility is half a pitch from the PC centre:
  +0.144 m. The wake edge is 0.144 - 0.864 = -0.720 m. Span x [-0.72, 0.144] m.
- y: the free (starboard) end 0.02 m beyond the PC end (ASSUMED, as in `zenith_view.md` 3):
  0.2225 + 0.02 = +0.2425 m. The ExPA plate on the port side is at 0.2425 - 0.965 = -0.7225 m,
  0.50 m beyond the PC end. Span y [-0.7225, 0.2425] m.
- z = -0.144 m (opened science carriers in the neighbour slots, unchanged).

Why the ram end: PFAP3 is at the ram end of the ELC-3 deck, so the deck and its ORUs extend
toward wake and nadir behind the facility. A ram-end nadir slot sees less of them than a
wake-end slot. This fits "N3 would probably be best for Earth viewing", but it is a guess. The
Quick Reference Guide has no slot names. MISSE-FF on ELC-2 Site 3 projected port; the same hardware on ELC-3
Site 3, zenith up, is turned a half turn about zenith, which swaps ram and wake. A slot number
fixed to the hardware therefore does not give the end (DERIVED).

Alternatives (DERIVED):
- N3 at the wake end: x [-0.144, 0.72] m.
- 46 in along x: pitch 1.168 / 3 = 0.389 m; ram end: x [-0.974, 0.195] m (0.1947 - 1.168 =
  -0.9737; the rounded inputs 0.195 - 1.168 give -0.973, 1 mm apart). The neighbour gap
  becomes 0.148 m.

This replaces the end-slot row of `zenith_view.md` 6.2 (x [-0.97, 0.13] m), which used a
wider facility.

Not entered yet: neighbour hardware below the mount plane (a PC in N1 or N2 with hardware up
to 0.229 m below its plate, `zenith_view.md` 2.5). The `neighbours` node stays at +35 /
-10 C (ASSUMED).

## 4. What stays unknown

- Which physical end of the nadir face N3 is; what N1 and N2 hold.
- Which of 46 in and 34 in lies along ram-wake.
- The regions of EC-4833 for slot N3: all three sky regions are placeholders.
- Public confirmation of TAMU-SPIRIT on Site 3; whether CODEX has been removed.
- The installation pitch and roll on the ExPA (LVLH is taken); the temperatures of the ELC
  wall, the deck and the neighbours (ASSUMED).

Questions that remain for Aegis:
1. Which end of the nadir face is N3 in flight (ram or wake), and the slot order N1 to N3?
2. What is planned for N1 and N2: carrier type, hardware below the plate, power, finish?
3. Which facility dimension lies along ram-wake: 46 in or 34 in? Distance from the PC end
   to the free end and to the ExPA plate?
4. Is the facility mounted with a pitch or roll on the ExPA?

Questions for the TAMU SPIRIT program:
1. A viewing of EC-4833 for nadir slot N3: the regions of ELC-3, the ExPA, the truss, the
   radiators and the arrays, in azimuth and elevation, as far as the CUI rule permits.
2. Which end the EC-4833 plots take as N3, and at which installation angle they were made.
3. The TAMU-SPIRIT-1 addendum for first-flight PC constraints (not found online).

## 5. Sources

Opened:
- [PG] External Payloads Proposer's Guide to the ISS, GSFC 420-01-09 Rev -, 2015-04-30,
  pages 18, 20, 21, 34, 37, 98, 99:
  https://explorers.larc.nasa.gov/HPSMEX/SMEX/pdf_files/ISS-External-Payload-Proposers-Guide.pdf
- [QRG] TAMU-SPIRIT Quick Reference Guide, Fall 2026 (August 2026), full text, Fig. 2, 11, 12:
  https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guide-2026-A11y1.pdf
- [TAMU] https://engineering.tamu.edu/research/tamu-spirit.html
- [NASA-CODEX] https://science.nasa.gov/mission/codex
- [KASI] https://codex.kasi.re.kr/eng/codex/iss.php (ELC-3 on the zenith side of P3; no site).
- Gunter's Space Page, MISSE-FF (mass about 435 kg; no dimensions).
- In this repository: `zenith_view.md`, `facility_boundary.md`, [WIKI] as read there.

Search snippets only:
- NASA text on the CODEX installation "at Express Logistics Carrier, site 3 (ELC-3)"; KASI
  paper arXiv 2012.01120, "installed onto zenith-pointing location (ELC-3-3)".
- NASA LISA-T paper, NTRS 20250003078, and Spaceflight101 SpX-14 page (404 when fetched):
  MISSE-FF on ELC-2 Site 3 and its views; ISS National Lab page: three carriers per face.

Could not be verified: slot names N1 to N3 and their ends; facility dimensions and their
axes (not in the QRG); a public source placing TAMU-SPIRIT on Site 3; the removal of CODEX; a
slot-numbering drawing of MISSE-FF; "DRRM"; EC-4833 (CUI, not sought).
