# Thermal Coating Study

Standalone lumped-parameter thermal model used to choose the kickplate finish and other
passive thermal measures for the payload. It imports nothing from the rest of the
repository and is not part of the repository gates.

## Read first

- `RESULTS.md` -- the findings, the recommended configuration and the open items.
- `INPUTS.md` -- the single source of truth for every input. Section 8A holds the
  checked values.
- `research/` -- research notes; `research/reviews/` -- independent checks of those notes.
  Read the review before trusting a number from a note.

## Layout

| Path | Content |
|---|---|
| `tcs/types.py` | Shared data types, frames, sign conventions, interface contract |
| `tcs/finishes.py` | Surface finish property bands |
| `tcs/env.py` | Orbit, eclipse and per-face environmental flux |
| `tcs/radiation.py` | View factors and Gebhart exchange factors |
| `tcs/network.py` | Network assembly and heat-flow helpers |
| `tcs/solve.py` | Steady-state, transient and cyclic solvers |
| `tcs/payload.py` | Builds the payload network from a design configuration |
| `tcs/boundaries.py` | On-facility and off-facility boundary models |
| `tcs/studies.py` | Case matrix and sweeps (studies S1 to S5) |
| `tcs/design_search.py` | Design search over the passive levers (S6) |
| `tcs/duty_cycle.py` | Duty-cycle transients, cold-case power, power-on (S7) |
| `tcs/plots.py` | Figures |
| `run_study.py` | Entry point |
| `tests/` | Tests, one file per module |
| `results/tables/` | Generated tables; its README defines every column |
| `results/figures/` | Generated figures; its README describes each one |
| `results/summary.json` | Headline numbers of every study |

## Commands

Run all commands from the repository root.

```powershell
uv run pytest -c thermal_coating_study/pytest.ini thermal_coating_study/tests -q
```

```powershell
uv run ruff check thermal_coating_study/tcs thermal_coating_study/tests
```

```powershell
uv run mypy thermal_coating_study/tcs
```

The scripts under `research/scoping/` are throwaway references and are not linted. Modules
inside `tcs` import each other with relative imports (`from .types import ...`).

```powershell
uv run python thermal_coating_study/run_study.py all
```

The full run takes about 65 minutes on 16 workers. Subcommands run one study each:
`screen`, `matrix`, `maps`, `offfacility`, `transients`, `search`, `duty`, `plots`.
`plots` rebuilds every figure from the tables in under two minutes.

## Conventions

- SI units. Kelvin inside the model, deg C in reports.
- ASCII only. Full type annotations. Docstrings on every function and class.
- Frames and sign conventions are defined in the `tcs/types.py` module docstring.
- No margins are applied. Uncertainty is shown as cold-biased, nominal and hot-biased
  corners.
