# Case files

A case file says what the tool solves. The environment files describe the places; the
case files name the points to solve in them. You can change what is solved without an
edit of the physical data.

A case file is `cases/<name>.json` with the schema `tcs-cases/1`. Its `name` is equal to
the file name without `.json` (rule S9). The `name` must not be the name of an
environment: `run` refuses such a file, as its run folder `runs/<graph>/<name>/` would be
the folder of that environment's resolved graphs. The file holds `schema`, `name`, an
optional `description` and the list `cases`. Each case is one point: an environment, a
pose, an attitude (station environments) or an orientation (free environments), and the
values its kind needs. The installed set is `baseline.json`. Run `fmt` on a case file
after you edit it.

## The four kinds

- `bound_hot`: a steady state with the largest load of each node over the orbit, the
  betas of `beta_search_deg` (or one `beta_deg`) and both lives. It is solved for each of
  the three flux sets of the `high` side, with the `high` boundary temperatures and the
  constant power of `mode`.
- `bound_cold`: a steady state with Earth infrared only (no direct Sun, no albedo). It is
  solved for each of the three flux sets of the `low` side, with the `low` boundary
  temperatures and the constant power of `mode`. Beta and life have no effect on it.
- `orbit`: the repeating orbit at one beta, one flux set, one schedule, one duty and one
  life. Its peaks are the design numbers.
- `transient`: a run from a start state, orbit by orbit from orbit noon. It stops after a
  set duration, or when it has settled on the peaks of an `orbit` case.

The bounds are a check of the analysis. They are not pass or fail criteria. Rule B1
compares them with the orbit and transient cases (see `../README.md`, "Check rules").

## Fields

| Field | Kinds | Content |
|---|---|---|
| `id`, `title`, `kind` | all | required; `kind` is `bound_hot`, `bound_cold`, `orbit` or `transient` |
| `environment`, `pose` | all | the name of an environment file and a pose of the graph; the pose must be in the `poses` of the environment when it lists them |
| `attitude` | all, station environments | `XVV_POS`, `XVV_NEG`, `YVV_POS` or `YVV_NEG` |
| `orientation` | all, free environments | see "Orientation" |
| `mode` | bounds | a power mode of the graph, or `off` |
| `beta_search_deg` or `beta_deg` | `bound_hot` | a list of betas, or one beta, deg; write one of the two |
| `beta_deg`, `flux`, `schedule`, `life` | `orbit`, `transient` | one value each; `flux` names a flux set of `study.json`, `life` is `bol` or `eol` |
| `duty` | `orbit`, `transient` | optional, 0 to 1; left out, the duty of the schedule. A `constant` schedule takes no duty |
| `like` | `transient` | the id of an `orbit` case of the same file |
| `start` | `transient` | required; see "Start" |
| `duration_h`, `duration_orbits` or `until_settled` | `transient` | the stop; write one of the three |
| `history` | `transient` | `true` writes the full history; default `false` |
| `heatflow` | bounds, `orbit` | `true` asks for a heat-flow page |
| `tag`, `src`, `note` | all | optional provenance |

Beta is in [-90, 90] deg. The tool does not compute a beta history: over the mission
window the largest beta is 51.6 + 23.4 = 75 deg.

## `like`

A transient with `like` takes from that `orbit` case every point field it does not write
itself: environment, pose, attitude or orientation, beta, flux set, schedule, duty and
life. A transient with a set duration can write any of these except `environment` (for
example the schedule `off` for a loss of power). A transient that writes its own
`schedule` does not take `duty` from its `like` case. A transient with `until_settled`
writes none of them: its point is the point of the reference. A transient without `like`
writes every point field.

## Start

Write one of these:

- `{"uniform_c": T}`: every diffusion node at T deg C.
- `{"state_file": PATH, "default_c": T}`: a state file (`tcs-state/2`) of any run. Nodes
  are matched by name; a node that the file does not hold takes `default_c`. A relative
  PATH is relative to the folder of the case file. This is how runs chain across
  environments.
- `{"end_of": CASE}`: the end state of an `orbit` or `transient` case of the same file and
  the same environment.

## Stop

- `duration_h` (above 0) or `duration_orbits` (1 or more): a set duration. The time step
  limit is `transient.dt_s`. The run integrates whole orbits and then the part orbit that
  remains.
- `until_settled`: `{"reference": CASE, "max_orbits": N}`. The reference is an `orbit` case
  with the same point. `max_orbits` is optional (default `transient.default_max_orbits`)
  and must be at least `transient.settle_confirm_orbits` (rule S5). The run uses the time
  step limit `orbit.dt_s`. After each orbit it compares the largest and the smallest
  temperature of every diffusion node with the reference peaks. It stops when every node
  is within `transient.settle_tol_k` in `transient.settle_confirm_orbits` consecutive
  orbits, or at `max_orbits` (a WARN, rule E8, with the distance of each node that is not
  settled).

A reference to a case that does not exist, to a case of another environment, or a cycle
of references is an ERROR (rule S4); nothing is solved. If a referenced case fails or does
not converge, the dependent case is not solved (rule E2).

## Orientation

In a free environment (`transfer`, `worksite`) a case writes
`"orientation": {"x": "ram", "z": "nadir"}`. The two words are the directions in the
local orbital (LVLH) frame to which the +x and the +z axis of the site frame point:
`ram`, `wake`, `starboard`, `port`, `nadir` or `zenith`. The two must be perpendicular;
+y follows from the right-hand rule. The LVLH frame of the tool is +x ram, +y starboard,
+z nadir. The 24 allowed pairs are the 24 axis-aligned orientations; `summary.csv` gives
the index 0 to 23 beside the names. `{"x": "ram", "z": "nadir"}` is index 0, the identity.
The cases of `transfer` and `worksite` in `baseline.json` use it as a placeholder: the
orientations that govern these two environments are not chosen yet.

## Example

```json
{
  "schema": "tcs-cases/1",
  "name": "example",
  "cases": [
    {"id": "imaging_b75", "title": "The payload images at beta 75.", "kind": "orbit", "environment": "on_facility", "pose": "operating", "attitude": "XVV_POS", "beta_deg": 75.0, "flux": "high_combined", "schedule": "imaging", "duty": 0.5, "life": "eol"},
    {"id": "imaging_settle", "title": "Imaging starts from 20 C and runs until it settles.", "kind": "transient", "like": "imaging_b75", "start": {"uniform_c": 20.0}, "until_settled": {"reference": "imaging_b75"}}
  ]
}
```
