# Case files

A case file says what the tool solves. The environment files describe the places; the
case files name the points to solve in them. You can change what is solved without an
edit of the physical data.

A case file is `cases/<name>.json` with the schema `tcs-cases/1`. Its `name` is equal to
the file name without `.json`. It holds a list of cases. Each case is one point: an
environment, a pose, an attitude (station environments) or an orientation (free
environments), and the values its kind needs.

## The four kinds

- `bound_hot`: a steady state with the largest load of each node over the orbit, the
  betas of `beta_search_deg` (or one `beta_deg`) and both lives. It is solved for the
  three flux sets of the `high` side, with the constant power of `mode`.
- `bound_cold`: a steady state with Earth infrared only. It is solved for the three flux
  sets of the `low` side, with the constant power of `mode`.
- `orbit`: the repeating orbit at one beta, one flux set, one schedule, one duty and one
  life. Its peaks are the design numbers.
- `transient`: a run from a start state. The start is `uniform_c`, a `state_file` with
  `default_c`, or the `end_of` another case. It stops after `duration_h` or
  `duration_orbits`, or when it has settled on the peaks of an `orbit` case
  (`until_settled`). With `like` it takes the point of an `orbit` case.

The bounds are a check of the analysis. They are not pass or fail criteria.

## Orientation

In a free environment (`transfer`, `worksite`) a case writes
`"orientation": {"x": "ram", "z": "nadir"}`. The two words are the directions in the
local orbital frame to which the +x and the +z axis of the site frame point: `ram`,
`wake`, `starboard`, `port`, `nadir` or `zenith`. The two must be perpendicular.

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

A relative `state_file` path is relative to the folder of the case file. The installed
set is `baseline.json`. Run `fmt` on a case file after you edit it.
