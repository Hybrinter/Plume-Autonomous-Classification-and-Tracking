# Archive: first thermal coating study (November 2026)

This folder holds the reports of the first thermal coating study:

- `RESULTS.md`: the findings of studies S1 to S7.
- `results/figures/`: the figures, with a README that describes each one.
- `results/tables/README.md`: the column definitions of the result tables.
- `results/summary.json`: the headline numbers of every study.
- `core_breakdown.html`: a review page of the physics core of that study, written before
  the redesign.

The code that produced these files is gone. It was `run_study.py` and the modules
`tcs/payload.py`, `tcs/boundaries.py`, `tcs/finishes.py`, `tcs/studies.py`,
`tcs/duty_cycle.py`, `tcs/design_search.py` and `tcs/plots.py`. The last commit that has
that code is `19ea059` ("Thermal tool redesign: case solvers, state files, run and plot
commands", 2026-12-01). The result tables themselves were removed from the repository in
commit `158f045` before this archive was made; only their README is here.

Paths inside these files are relative to the old layout: `results/` and `INPUTS.md` were
in `thermal_coating_study/`. `INPUTS.md` is still there.

The current tool (`thermal.py`) does not reproduce these numbers and is not compared
against them. Use the files here as a record only.
