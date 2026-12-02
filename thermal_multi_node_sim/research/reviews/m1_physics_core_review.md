# Milestone 1 review: physics core

Reviewed: `tcs/env.py`, `tcs/finishes.py`, `tcs/radiation.py`, `tcs/network.py`,
`tcs/solve.py` and their five test files, against `INPUTS.md`, `tcs/types.py`,
`research/orbital_heating.md`, `research/reviews/orbital_heating_review.md` and
`research/reviews/coatings_and_passive_options_review.md`. None of the reviewed files was
edited. Independent checks are in `tests/test_review_m1.py` (19 pass, 6 strict xfail).
`tcs/payload.py` and `tcs/boundaries.py` appeared during the review (next work package).
They were not reviewed; they were only searched for the patterns that trigger the findings
below.

Units: SI. Line numbers are those of the files on 2026-11-25 15:45 local time.
`radiation.py` was changed by its author during the review (see section 8).

## 0. Verdict

- No blocker. No error was found in the main calculation path: frames, signs, eclipse,
  view factors, albedo, Gebhart factors, links, residual, Jacobian and the integrator all
  reproduce independent calculations.
- Seven should-fix items. Four are in `radiation.py` and are silent wrong-answer traps for
  geometry that the present payload model does not use. Two are in `solve.py` (one loud
  failure, one optimistic convergence flag). One is a nominal value in `finishes.py`.
- The present `payload.py` geometry (closed cavity of inward walls, openings as surfaces,
  one free convex box, power steps 2 s wide) triggers none of S1 to S5.

## 1. Findings ranked by severity

### Blocker

None.

### Should fix

| ID | File and line | Defect | Recorded in |
|---|---|---|---|
| S1 | `radiation.py:196` | Coincident back-to-back patches: the hit goes to the patch with the smaller round-off distance | xfail `test_thin_two_sided_partition_view_factors` |
| S2 | `radiation.py:188-198`, `292` | A back-side hit is credited to the front surface, then averaged by the reciprocity fix | xfail `test_back_side_hit_is_rejected_or_not_credited_to_the_front` |
| S3 | `radiation.py:213-222` | Reciprocity loop returns the last matrix after 10000 rounds with no signal | xfail `test_reciprocity_failure_is_not_silent` |
| S4 | `radiation.py:297-298` | `leak_fraction` is reported but never enforced; misses are removed by row normalization | pass `test_box_resting_on_a_wall_needs_cut_out_and_no_contact_face` |
| S5 | `solve.py:52`, `117-119` | Absolute 1e-6 W residual test fails by round-off when C/h is above about 1.8e7 W/K | xfail `test_load_step_on_a_large_capacitance_node_integrates` |
| S6 | `solve.py:493-496` | Cyclic "converged" means one-orbit drift below `tol_k`, not error below `tol_k` | xfail `test_cyclic_converged_means_within_tolerance_of_periodic_state` |
| S7 | `finishes.py:124-126` | Clear anodize nominal is the range midpoint, not the reviewed nominal | xfail `test_clear_anodize_nominal_is_the_reviewed_value` |

S1. Thin two-sided plate. Input: closed box 2 x 1 x 1 m of inward walls, plus a
zero-thickness partition at x = 0 made of two coincident patches (`part_l` facing -x,
`part_r` facing +x), 100000 rays, seed 3. Correct: F(-x wall to `part_l`) = 0.1998,
F(-x wall to `part_r`) = 0, and the mirror image for the +x wall. Result with `part_l`
listed first: F(-x wall to `part_l`) = 0.1415, F(+x wall to `part_l`) = 0.0623,
F(+x wall to `part_r`) = 0.1899. With `part_r` listed first the numbers swap sides.
`leak_fraction` is 0 and rows sum to 1, so nothing flags it. Cause: both patches give the
same hit distance and `np.argmin` (line 196) picks by round-off or list order.
Fix: among hits at equal distance prefer the patch whose normal faces the ray
(`denom < 0`), for example by adding `t_min` to the distance of back-side hits before the
`argmin`.

S2. Back-side hits. Same box with only `part_r` (one-sided, facing +x). The -x wall hits
its back in 20 percent of its rays; `part_r` never emits toward -x. The reciprocity fix
averages 0.2 with 0 and returns F(-x wall to `part_r`) = 0.0694. That is neither the
opaque-adiabatic answer (0) nor the two-sided answer (0.1998). The contract sentence in
`types.py:283-284` ("rays arriving from the back side are still intercepted") is the
origin. Fix: after S1, count back-side hits per surface and raise `ValueError` if any
remain ("give the plate thickness or add the opposite face"). A back side that is really
exposed must be its own patch.

S3. Silent reciprocity failure. Input: `big` 2 x 2 m at z = 0 facing +z and `small`
0.5 x 0.5 m at z = 0.5 facing -z, nothing else. Result: F = [[0, 1], [1, 0]],
`leak_fraction` 0.948, A_i F_ij = 4.0 m^2 against A_j F_ji = 0.25 m^2, returned as a normal
`ViewFactors` whose docstring promises reciprocity. For a correctly closed enclosure the
loop converges (all closed cases tried did), so non-convergence always means bad geometry
(leaks, S1 or S2). `radiation_links` then hides it, because it takes the symmetric part.
Fix: raise `ValueError` with the residual when the loop ends without meeting 1e-9.

S4. Leak not enforced. Input: unit cube of inward walls with `box_patches` box
0.4 x 0.4 x 0.3 m resting on the floor. The contact face of the box is coplanar with the
floor, its rays pass through (hits at distance 0 are rejected) and leave the enclosure:
`leak_fraction` = 0.200, box area 0.80 m^2 instead of the exposed 0.64 m^2, box-to-walls
area factor 0.665 m^2 against 0.535 m^2 for the correct model (contact face left out, floor
footprint cut out): +24 percent, with a valid-looking matrix. If the floor had an outer
side or an outer enclosure the rays would hit that instead and not even the leak would
show. Fix: raise in `view_factors` when `leak_fraction` exceeds a small limit (keyword
`max_leak: float = 1e-3` keeps the contract signature), and give `box_patches` a way to
omit faces.

S5. Newton tolerance. `_newton` converges on `max|R - C/(beta h) (T - target)| < 1e-6 W`.
The term can only be resolved to `C/h * ulp(T)` = `C/h * 5.7e-14` at 300 K, so the test
cannot pass for C/h above about 1.8e7 W/K; halving the step makes it worse and
`_advance` ends in `RuntimeError`. Failing inputs (one node, 1 W/K to 300 K, 10 W step,
`dt_s` 15 s): step written 1 ms wide (the width the authors' tests use) with C = 5e4 J/K;
1e-4 s wide with C = 5000 J/K; 1e-5 s wide with C = 1000 J/K; any schedule with a
pseudo-boundary node of C >= 1e9 J/K at 15 s. The failure is loud, not silent. Fix: use
`tol = max(1e-6, 8 * eps * max(cap_over_h * T))`, or also accept a Newton step below
1e-10 K. Until fixed: write load steps at least 0.01 s wide and model fixed-temperature
bodies as boundary nodes.

S6. Cyclic convergence. The test is `max|T(P) - T(0)| < tol_k` (line 493). With a slowest
time constant tau the distance to the periodic state is about `tol_k * tau / P`. Analytic
case: one node, C = 2e4 J/K, g = 0.5 W/K (tau = 7.2 orbits), sinusoidal load, exact
periodic mean 300 K. `tol_k` 0.1 / 0.01 / 0.001 K gives `converged=True` with a true
error of 0.71 / 0.067 / 0.0063 K from a 250 K start and 0.33 / 0.072 / 0.0067 K from the
default steady start (which "converged" after one orbit at 0.1 K). Second case: 900 J/K
plate with a 500 J/K node behind 0.02 W/K: true error 4.5 to 5.2 times `tol_k`. The
unpowered cold case has tau of 8 orbits or more. Fix: keep the last two drifts, estimate
the contraction `rho = err_n / err_(n-1)` and require `err_n * rho / (1 - rho) < tol_k`
(optionally apply that extrapolation to the start state to save orbits). Until fixed:
call with `tol_k` at least 10 times smaller than the accuracy wanted.

S7. Clear anodize nominal. Code: absorptance 0.485, emittance 0.775 (midpoints of 0.27 to
0.70 and 0.67 to 0.88). The coatings review carries 0.27 / 0.40 / 0.70 and 0.67 / 0.84 /
0.88, and the flight hardware it cites is 0.43 to 0.49 with 0.83 to 0.87. The midpoints
are pulled by one-off table rows (e 0.67 belongs to an a 0.43 sample, a 0.70 to an e 0.86
sample). Ratio a/e 0.63 against 0.48. Effect on a sunlit adiabatic-backed plate at
beta 75 deg, S 1367 W/m^2: 347 K against 325 K, +23 K on the nominal case of one of the
three candidate coatings. Fix: nominal 0.40 / 0.84 (aged 0.435). The band ends are right.

### Notes

N1. Eclipse edges (`env.py:371-375`). See section 3. No sub-step handling is needed at
360 or more samples per orbit.

N2. Solar-zenith albedo correction (`env.py:393-396`). See section 3. The default is right.

N3. Envelope environment sets (`env.py:54-56`). See section 4. Acceptable.

N4. Other finish choices (`finishes.py`):
- Chromate (151-153): nominal 0.37 / 0.09 is a midpoint. The notes carry 0.42 / 0.08 and
  the 6061 table value is 0.44 / 0.14. Prefer the 6061 value for 6061 structure.
- Polished aluminum (142-144): 0.14 to 0.16 and 0.03 to 0.04 with no aging. The notes
  carry 0.14 / 0.16 / 0.20 and 0.03 / 0.03 / 0.05, aged 0.14 / 0.18 / 0.25 and 0.03 / 0.04 /
  0.06 (ASSUMED). The code band is narrow; INPUTS gives single values, so it complies.
- Bare copper (178-180): aged absorptance up to 0.55 with emittance kept at 0.02 to 0.04.
  Tarnish raises emittance too. The hot corner gives a/e = 27, which no surface has. The
  `Finish` type has one emittance band, so this cannot be expressed. Small areas only.
- Clear anodize hot corner: 0.76 / 0.67 (a/e 1.13) pairs extremes of different samples;
  the worst single sample is 0.70 / 0.86 (0.81). Conservative, state it in the report.
- White and silver nominal emittance is the normal value; the hemispherical value is 3 to
  6 percent lower and is the `lo` end. Complies with INPUTS 8A.1.
- New / aged selection and the corner levels are the right way round for all 11 finishes
  (hot: high absorptance, low emittance; aged never below new).

N5. Soft power limit (`network.py:285-294`). Q = 0.917 q_max when the linear flow equals
q_max. Temperature drop against the linear law: +2.3 percent at 80 percent of q_max,
+27 percent at 98 percent. The flow never exceeds q_max. A load above q_max with no other
path has no steady state; `solve_steady` then returns `converged=False` (checked).

N6. Switch events are applied at step ends only (`solve.py:387-390`). Timing error up to
one step. A thermostat with 29 s on-time gave a duty of 0.208 at 1 s and 5 s steps,
0.224 at 15 s (+8 percent) and 0.240 at 30 s (+15 percent). With zero hysteresis the state flips every step or two and the
sensed temperature saws by `dt * dT/dt` (0.2 K at 1 s, 2.9 K at 15 s in the test case).

N7. Backward-Euler restarts. One first-order step follows every written load step and
every switch change. Measured convergence stays near second order for smooth loads and
drops to about 1.5 for stepped loads: a 500 W step on a 20 J/K node gave largest end
errors of 0.61 / 0.27 / 0.09 / 0.03 / 0.008 K at 60 / 30 / 15 / 7.5 / 3.75 s. No ringing.

N8. `validate` (`network.py:171-235`) does not reject duplicate conductor or link names
or non-finite conductances. `radiation_links` names links `rad:<a>:<b>`, so two
enclosures that couple the same node pair give two links with one name. Heat-flow tables
keyed by name will then merge or drop one.

N9. `solve_cyclic` uses the steady start without checking `converged` (`solve.py:479`).

N10. Output time grids are not uniform (they land on every kink of the schedule, so there
are at least as many steps as schedule samples), and a cyclic result holds both end
points. Averages must use trapezoid weights on `t_s`, not `mean`.

N11. `absorbed_fractions` treats the entering flux as diffuse at the opening. That is
right for Earth infrared and albedo, crude for collimated direct sunlight.

N12. `_impose_reciprocity` averages the two estimates with equal weight. For a small
surface facing a large one the large-surface estimate is the noisy one, so the result is
about 2 times noisier than the small-surface rays alone. Harmless at 1e5 rays or more.

N13. `env._sun_lvlh` returns a wrong y component if given an integer array
(`np.full_like` truncates). `face_fluxes` always passes floats. Private function.

N14. INPUTS 8A.2 quotes eclipse times 36.1 / 34.5 / 24.4 min under the heading
"h = 410 km". Those are the 400 km values. The code gives 36.07 / 34.39 / 24.12 min at
410 km, which is right.

## 2. Frames and signs (task item 1) -- correct

Own derivation: inertial basis e1 (toward the Sun projection), e2 (velocity at noon),
h = e1 x e2; Sun = cos(beta) e1 + sin(beta) h; position angle u from noon; LVLH x = v_hat,
z = -r_hat, y = z cross x. The result equals the code at every sample for beta +60, +20
and -35 deg, and so does the eclipse flag from an own cylinder test.
- +y is minus the orbit normal. Positive beta lights -y; +y gets exactly zero.
- Time zero is orbit noon (zenith flux = S cos(beta), spacecraft sunlit).
- A quarter orbit after noon the Sun is on the wake face, as it must be.
- `attitude_matrix` maps body to LVLH. Ram face: XVV_POS +x (lens), XVV_NEG -x
  (backstop), YVV_POS +y (starboard plate), YVV_NEG -y (port plate). All keep +z on nadir
  and have determinant +1. They agree with the face table of the orbital-heating review.

## 3. Environment fluxes (task item 2) -- correct

Independent method: integration over solid angle at the plate (rays into the Earth disc,
hit point and local normal on the R_E + 30 km sphere), against the code's surface-cap sum.
- `earth_view_factor`, 12 tilt angles from 0 to 175 deg and 3 azimuths, including the
  whole-disc limit (19.3 deg), the partly hidden disc and the cut-off at 160.7 deg:
  largest difference 4e-7. Examples at 410 km: 0.8912 (0 deg), 0.6665 (45), 0.2939 (90),
  0.0975 (120), 0.0050 (150), 0 from 160.7 deg. Non-unit normals are handled.
- Albedo, no correction, per time sample and orbit average, beta 0, 60 and 75 deg, faces
  nadir, ram, -y, +y, a plate tilted 120 deg toward -y (sees part of the disc), a plate
  tilted 140 deg toward ram and one oblique plate: largest instantaneous difference 1e-5,
  orbit averages within 0.007 percent. Beta 60: -y 0.0572, +y 0.0372, tilt-120 0.0205.
- Earth infrared is view factor times OLR. Direct solar is S max(0, n.s) outside the
  umbra. Eclipse fraction matches the closed form.

Eclipse-edge error. The sunlit flag is sampled, and the grid is symmetric about noon, so
entry and exit round the same way: the eclipse-duration error is up to one full step, not
half a step. Worst case over beta -75 to +75 deg in 0.5 deg steps, orbit-average direct
solar against the closed form:

| Samples per orbit | Step (s) | Eclipse error (s) | Ram, wake | -y, +y | Largest (fraction of S) |
|---|---|---|---|---|---|
| 60 | 92.8 | 93 | 3.4 % | 2.6 % | 0.0154 |
| 90 | 61.8 | 62 | 2.3 % | 1.8 % | 0.0102 |
| 180 | 30.9 | 31 | 1.2 % | 0.9 % | 0.0050 |
| 360 | 15.5 | 15 | 0.59 % | 0.44 % | 0.0025 |
| 720 | 7.7 | 8 | 0.29 % | 0.22 % | 0.0012 |
| 1440 | 3.9 | 4 | 0.15 % | 0.11 % | 0.0006 |

(The nadir face shows 5 percent at 360 samples, but of a very small flux; the absolute
column covers it.) At 360 samples the worst absolute error is 3.5 W/m^2 incident:
0.6 W/m^2 absorbed on a white plate, 2.5 W/m^2 on black anodize, below 0.3 K. Judgment:
sub-step edge handling is not needed for accuracy at 360 or more samples. Do not go below
180. The error is a sawtooth in beta, so beta sweeps carry a jitter of that size; if that
matters, weight the two edge samples by the sunlit fraction of their cell (10 lines), or
let the caller add the exact edge times from `eclipse_fraction` as schedule samples.

Solar-zenith correction. `albedo(t) = env.albedo + c(SZA)`, c from the TM polynomial at
the sub-satellite SZA (0 at 0 deg, 0.081 at 60, 0.162 at 75, 0.314 at 90 and beyond),
one value for the whole visible cap. Orbit-average albedo flux rises by 1.14 (hot) to
1.27 (cold) at beta 0, 1.38 to 1.74 at beta 60, 1.62 to 2.20 at beta 75. The default
(on) is appropriate for both bounding cases, because the tabulated albedos are normalized
to SZA 0 and the TM adds the term back; switching it off would under-state albedo, which
is not conservative for hot and over-cold for cold. Against a per-element SZA (own
integration) the sub-satellite shortcut is within 0.3 percent at beta 0, +5 to +13 percent
on the Sun-side face and -5 to -8 percent on the anti-Sun face at beta 60 to 75. That is
about 2 W/m^2 incident at most and errs hot on the lit face and cold on the shaded face.

## 4. Environment sets (task item 3) -- acceptable

`ENV_HOT` = 1414 W/m^2, albedo 0.31, OLR 274 W/m^2; `ENV_COLD` = 1322, 0.16, 200. Each is
the per-parameter extreme of the three 90-minute paired sets (checked in the test file).
Difference from the worst paired 90-minute set, orbit-average equilibrium of a single
adiabatic-backed face (range over nadir, ram, -y, +y and beta 0, 60, +75, -75 deg; the
largest values are on the nadir face) and of a five-face isothermal box (beta 0, 60, 75):

| Finish (a / e) | Hot, single face | Cold, single face | Hot, box | Cold, box |
|---|---|---|---|---|
| AZ-93 0.16 / 0.91 | +0.2 to +1.5 K | -0.3 to -2.8 K | +0.3 to +1.2 K | -0.4 to -2.1 K |
| Silver Teflon 0.10 / 0.85 | +0.1 to +1.1 K | -0.2 to -1.9 K | +0.2 to +0.8 K | -0.3 to -1.5 K |
| Clear anodize 0.52 / 0.775 | +0.3 to +4.9 K | -0.4 to -5.9 K | +0.6 to +3.2 K | -0.9 to -3.7 K |
| Black anodize 0.70 / 0.855 | +0.3 to +5.7 K | -0.5 to -6.1 K | +0.6 to +3.6 K | -1.0 to -3.6 K |
| Chromate 0.41 / 0.09 | +0.4 to +6.1 K | -0.3 to -5.0 K | +1.1 to +2.9 K | -0.9 to -1.9 K |

Judgment: acceptable as a bounding choice. It over-bounds by 1 to 3 K for the white and
silver candidates and 4 to 6 K for dark or low-emittance faces. The worst paired set is
not the same for all finishes (maximum-OLR pair for white, combined or maximum-albedo
pair for low-emittance metal), so one paired set cannot bound a mixed-finish model; the
envelope can. State in the report that the corners are not physically paired, and run
the `*_90min_*` sets once as a sensitivity. The sets with shorter averaging times exceed
the envelope (for example 332 W/m^2 OLR at 16 s); they apply only to nodes with time
constants of minutes.

## 5. Radiation (task item 5)

Correct:
- Ray generation: start points uniform on the patch, directions cosine-weighted
  (sin^2 uniform), rays shared among the patches of a surface by area.
- First hit, coplanar neighbours (distance 0 rejected), shared edges (no leak in closed
  boxes), convex box inside an enclosure.
- Own Gauss quadrature for a 1 x 2 m floor to two unequal ceiling strips 1 m above:
  0.0816 and 0.2043; ray casting 0.0818 and 0.2044 (400000 rays). Wall to offset strip
  0.1247 against 0.1248.
- `gebhart`: the system is (I - F diag(1 - e)) B = F diag(e), as it should be. Hand case,
  convex body A1 = 1 m^2, e1 = 0.5 inside A2 = 4 m^2, e2 = 0.25: exchange area
  1 / (1/e1 + (A1/A2)(1/e2 - 1)) = 4/11 m^2; code 0.363636, both directions.
- `radiation_links` against the radiosity method (a different formulation) on a 3-4-5
  triangular duct, e = 0.8 / 0.3 / 0.55, T = 350 / 250 / 300 K: 824.350 / -438.989 /
  -385.361 W from both, sum 6e-14 W. Merged surfaces on one node: 918.3155 W from both.
  Links are symmetric and conserve energy by construction.
- `absorbed_fractions` equals the Gebhart row of the opening and sums to 1.

Defects: S1 to S4 above.

## 6. Network and solvers (task item 6)

Correct:
- Analytic against central-difference Jacobian on a random 11-node network with
  radiation and three switches, two of them power-limited and saturated, 20 random
  states: largest relative difference 4e-10. The soft-limit derivative is exact.
- Residuals sum to the loads (links conserve heat to 7e-15 W).
- Variable-step BDF2 coefficients are right; backward Euler is used at the first step,
  after a switch change, after a step failure and when the step ratio exceeds 2.
- Stress case (1e-6 J/K node, radiation-only node, 0.02 W/K link, 500 W step on a 20 J/K
  node that reaches 1509 K) against scipy Radau at 1e-11: converges with step size (N7),
  no failure, under 0.1 s per orbit at 15 s steps.
- Steady solver: radiation-only node to a 3 K sink with 0, 0.001, 5 and 1e4 W all
  converge to the exact value; impossible cases return `converged=False`.
- Schedules: linear interpolation, hold-last, periodic wrap from the last sample to the
  first at `period_s`, breakpoints repeated each period. `steady_loads` is the exact
  mean of the interpolant.
- Energy over a converged cycle (stepped 30 / 5 W load, radiation to space): imbalance
  -0.0053 / -0.0015 / -0.0004 / -0.00004 percent at 60 / 30 / 15 / 5 s.
- Hysteresis and the three sensing modes follow `types.py`.

Defects: S5 and S6 above. Limits: N5 to N10.

## 7. Interface compliance (task item 7)

Every function of the `types.py` contract exists with the stated signature and return
type. Additions that do not break it: `face_fluxes(..., sza_correction=True)`,
`box_patches_split`, the two closed-form view factors, `compile_network`, `validate`,
`loads_at_times`, `schedule_at`, `steady_loads`, `breakpoints`, `node_residual`.

Points the next work package must respect:
1. Do not build a thin plate from two coincident patches, and do not leave a patch whose
   back can be reached by rays (S1, S2). Give plates thickness or keep them on the
   enclosure boundary.
2. `box_patches` returns all six faces. Leave out a face that touches another surface
   and cut its footprint out of that surface (S4).
3. Assert `leak_fraction < 1e-3` after every `view_factors` call until S4 is fixed.
   Openings must be patches (black, mapped to the sink node).
4. Link names from `radiation_links` repeat across enclosures (N8). Rename them.
5. Write load steps 0.01 s wide or wider and keep fixed-temperature bodies as boundary
   nodes (S5).
6. Use `solve_cyclic` with `tol_k` ten times tighter than the wanted accuracy (S6).
7. Use trapezoid weights on `t_s` for averages (N10).
8. Use 360 or more samples per orbit in `face_fluxes` (N1). Fluxes are incident and
   unblocked; blockage, absorptance, emittance and area are the caller's job.
9. `Node.capacitance_j_per_k` must be positive; there are no massless nodes. A value of
   1e-6 J/K works.

Seen in `payload.py`, `boundaries.py` and `tests/test_boundaries.py` by search only: the
cavity is six inward surfaces with openings as patches and one convex box that touches no
wall, and power steps are 2 s wide, so points 1, 2 and 5 are met. No `leak_fraction`
check was found in `payload.py` (point 3). `test_boundaries.py:260` calls `solve_cyclic`
with `tol_k` 0.01 K, which by S6 means about 0.05 to 0.1 K. Points 4 and 7 were not
checked.

## 8. Gates (task item 8)

Run from the repository root on 2026-11-25.

| Gate | First run (15:3x) | Final run (15:44) |
|---|---|---|
| `uv run pytest -c thermal_multi_node_sim/pytest.ini thermal_multi_node_sim/tests -q` | 88 passed | 126 passed, 6 xfailed (the 6 are this review's records) |
| `uv run ruff check thermal_multi_node_sim/tcs thermal_multi_node_sim/tests` | 14 errors, all in `payload.py` and `boundaries.py` (in progress); milestone 1 files clean | All checks passed |
| `uv run ruff format --check ...` | 2 files would be reformatted (`payload.py`, `boundaries.py`); milestone 1 files clean | 17 files already formatted |
| `uv run mypy thermal_multi_node_sim/tcs` | 3 errors in `radiation.py` (float64 typing of `np.bincount` and `np.linalg.solve`) | Success, 9 source files |

The mypy errors were fixed by the author of `radiation.py` at 15:41 (areas now built with
`np.add.at`, lines 270-271; `gebhart` result cast, line 323). The behavior checked in
section 5 was re-run on the changed file by the final test run.

## 9. Files written by this review

- `thermal_multi_node_sim/tests/test_review_m1.py`
- `thermal_multi_node_sim/research/reviews/m1_physics_core_review.md`
