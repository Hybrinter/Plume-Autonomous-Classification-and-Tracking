# Design council brief: restructure of the thermal analysis tool

Two agents (`gemini` and `fable`) design, over three rounds, a better structure for the
thermal analysis under `thermal_coating_study/`. An orchestrator merges the result into one
design spec for the payload owner. This is DESIGN ONLY. Do not change, move or delete any
file. The only files you may write are your own round files in
`thermal_coating_study/council/` (named in your task).

## 1. Owner goal (the owner's intent, paraphrased closely)

The owner will use this tool to iteratively refine the payload design until it meets
thermal performance criteria. Each iteration means: modifying the thermal graph, updating
component sizing and placement, and creating or deleting nodes. An agent will make the
edits. The owner will inspect the graph personally to see how everything is related and to
confirm there are no errors in it. The owner reads plain performance charts and does the
interpretation mentally.

## 2. What is wrong today (owner's complaints)

- There is no `.json` (or equivalent) definition of the thermal graph. The network is
  hard-coded in `tcs/payload.py` (module constants, `DesignConfig`, builder functions) and
  `tcs/boundaries.py`. The owner cannot see the nodes and how the connections relate.
- The file structure is poor. `tcs/plots.py` is 5,051 lines, `tcs/studies.py` 3,319,
  `tcs/duty_cycle.py` 1,897, `tcs/payload.py` 1,424, `tcs/boundaries.py` 1,396,
  `run_study.py` 1,171, `tcs/design_search.py` 1,025. A full run takes about 65 minutes.
- The 30 figures try to do analysis (decision matrix, tornado, trade-off maps) instead of
  showing simple standard performance charts.

## 3. Decisions already made by the owner (fixed; do not re-litigate)

1. **Graph as data.** The thermal graph lives in a `.json` file (or an equivalent you can
   justify). One file is one payload configuration. The owner tries different
   configurations, sizes and connections by running different graph files.
2. **No sizing or connection design parameters in code.** Everything in `DesignConfig`
   that sizes a component or toggles/overrides a connection is removed as a parameter
   (strap conductance overrides, exposed plate area, heat pipe, lens strap switch, pad
   contact, lens cover, and so on). Such things are graph content.
3. **Radiation from geometry in the graph file.** Each node lists its surfaces as
   rectangles (position, size, normal). The tool derives view factors and Sun/Earth loads
   from that geometry, then writes a "resolved graph" file that lists every derived link
   so the owner can check it. Resizing or moving a part is editing numbers.
4. **Coatings.** Only three candidates: silver Teflon 5 mil, silver Teflon 10 mil, AZ-93.
   Anodize, polished aluminum and every other finish are dropped as candidates. ONE finish
   covers every exposed radiating surface; the finish is the single swept parameter.
   Default reading: every exposed surface in the model takes the swept finish. Some
   surfaces may not be able to carry a coating in reality (lens glass, a PCB face). Propose
   how the schema handles such an exception so that it is explicit and visible, and list
   it as a question for the owner. Do not silently keep the old per-surface finish fields.
5. **End of life only, single values.** Coating properties are the 6-month (EOL) values:
   one absorptance and one emittance per coating. Each conductor has one value. The
   low/nominal/high bands and the `Corner` machinery are removed. Only the environment
   keeps a hot set and a cold set.
6. **Cases kept:** (a) on-facility powered against solar beta angle (repeating-orbit
   transients, hot and cold environment); (b) duty-cycle sweep; (c) off-facility
   unpowered (cold survival, cooldown, unknown orientation); (d) power-on / startup.
   Removed: design search, sensitivity tornado, lever sweeps, decision matrix.
7. **Charts kept (plain performance charts, no embedded verdicts):** (a) node temperature
   against time with each node's limit lines; (b) per-node orbit minimum and maximum
   against beta, one line per coating; (c) coating comparison bars (per-node worst hot and
   worst cold for the three coatings, limits marked); (d) heat-flow map (watts through
   every link and out of every surface for one case, drawn on the graph and listed in a
   table).
8. **Graph inspection:** an interactive HTML view generated from the graph file. Nodes and
   links are drawn, conductive and radiative links are styled differently, and clicking a
   node or a link shows its values. Plus a validation report (orphan nodes, missing mass,
   unit and range checks, energy balance, and whatever else you find necessary).
9. **Location:** restructure in place in `thermal_coating_study/`. It stays standalone
   (imports nothing from the rest of the repository, not part of the repository gates).
   Keep and reuse the sound physics core (`env.py`, `radiation.py`, `network.py`,
   `solve.py`, as far as they fit). Delete and rebuild the study, design-search,
   duty-cycle and plot layers around the graph file.
10. **Deliverable:** a design spec only. No code changes until the owner approves.

## 4. What the design must cover

- Directory and module layout after the restructure: which existing modules are kept,
  changed, split or deleted, and what each new module owns. Target small, single-purpose
  modules.
- The graph file schema: nodes, heat capacity (or mass and material), surfaces with
  geometry, conductors, heat sources, temperature limits, boundary nodes. State units,
  the body frame, naming rules and how provenance (GIVEN / ASSUMED / DERIVED tags from
  `INPUTS.md`) is carried.
- The current payload written in that schema as the worked example (the full node and
  conductor list; surfaces may be abbreviated if you state the rule). A second graph file
  must be an obvious copy-and-edit of the first.
- What belongs in the graph file and what belongs elsewhere: coatings, environment sets,
  orbit, mission phase (on-facility or off-facility boundary), imaging-assembly pose
  (stowed or operating changes the geometry), power modes and duty-cycle schedules, case
  definitions.
- Nonlinear elements. The old model has thermostatic switched conductors (heat pipe,
  paraffin switch) as design toggles. Decide whether the schema supports a switched
  conductor element or drops it.
- The resolved-graph file: its content and format, and how the owner uses it for checks.
- Validation rules, and when validation runs.
- The interactive HTML graph view: layout approach, what a click shows, how the heat-flow
  map reuses it, dependencies (the tool should stay light: numpy, scipy, matplotlib; a
  self-contained HTML file is preferred over a server).
- The four chart types: exact content, axes, one-file-per-what, naming.
- Output layout per run, so that runs of different graph files stay separate and
  comparable. Run time and caching (view factors by ray tracing are the slow part).
- The command-line interface.
- The agent edit workflow: how an agent adds, resizes, moves or deletes a node safely, and
  how the owner reviews the change (diff of graph file, diff of resolved graph, view).
- Test strategy, and a migration plan with a regression check that the example graph
  reproduces the present model at its nominal corner before the old code is deleted.
- What happens to `INPUTS.md`, `RESULTS.md`, `research/`, `results/` and
  `core_breakdown.html`.
- Open questions for the owner (short list, only those that change the design).

## 5. Reading list

Read: `README.md`, `INPUTS.md`, `tcs/types.py`, `tcs/payload.py`, `tcs/boundaries.py`,
`tcs/network.py`, `tcs/solve.py`, `tcs/radiation.py`, `tcs/env.py`, `tcs/finishes.py`.
Skim: `tcs/studies.py`, `tcs/duty_cycle.py`, `tcs/plots.py`, `run_study.py`, `RESULTS.md`,
`results/figures/README.md`. Do not run the full study (65 minutes). Short experiments
that write nothing into the repository are allowed.

Project conventions that the design must respect: SI units, Kelvin inside the model and
deg C in reports, ASCII only, full type annotations (mypy strict), docstrings on every
function and class, `@dataclass(slots=True)` data types, no `**kwargs`, no callable
dispatch tables, line length 100.

## 6. Round protocol

- **Round 1 (independent).** Write your own complete proposal. Do not read the other
  agent's round-1 file.
- **Round 2 (critique and revise).** Read the other agent's round-1 proposal. Write a
  frank critique of it (what is better than yours, what is wrong or over-built), then
  your revised proposal. Adopt the other design's parts where they are better.
- **Round 3 (converge).** Read the other agent's round-2 file. Write your final design.
  Start with two lists: points now agreed, and points still in dispute with your
  position and reason in one or two sentences each. Then the full final design, complete
  enough to stand alone.

## 7. Output rules

- Markdown, ASCII only. Write for the payload owner (an engineer), not for another agent.
- Be concrete: real file names, real field names, real JSON. Prefer one worked example
  over a paragraph of description.
- Keep it as simple as the goal allows. The owner asked for simplification; every
  feature must earn its place. Say what you deliberately left out.
- Long example files may go in sibling files that start with your round prefix (for
  example `r1_gemini_example_graph.json`).
- End your final chat message with the list of files you wrote and a five-line summary.
