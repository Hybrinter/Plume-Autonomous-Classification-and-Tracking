"""State files: the end state of a case, written by a run and read by a ``state_file``
start (spec 3.3 "Start", 5.8; rule I1).

State file (``cases/<case id>/state.json``, schema ``tcs-state/2``), keys in this order:
``schema, graph, graph_sha256, environment, case, life, temps_c``. ``temps_c`` is a flat
map from node id to deg C for every diffusion node of the network (payload nodes in
graph order, then environment diffusion nodes), rounded to 1e-6 C so that a transient
chained through a file matches the unsplit run to about 1e-6 K. Written with two-space
indentation and a final line end; no time stamp, so the same state gives the same bytes.

Non-obvious behaviour:
    - ``read_state`` raises ValueError for a file that is not JSON, not an object, of
      another schema or with a malformed field. A ``tcs-state/1`` file gets its own
      message: that format has a coating level and must be written again by a new run.
    - Rule I1 (``check_state_starts``), checked before anything is solved, per
      ``state_file`` start: file missing, not valid JSON or not ``tcs-state/2``: ERROR.
      Written for another graph (name or SHA-256): WARN, and then the nodes it holds that
      the network lacks: WARN (they are ignored). A node of the network that the file
      lacks takes ``default_c`` of the start (every such start has it), so it needs no
      finding. Extra nodes of a file of the same graph (an environment node of another
      environment, such as the tray) are ignored silently: that is how runs chain across
      environments.
    - A relative ``state_file`` is relative to the folder of the case file
      (``state_file_path``).

Classes: StateFile. Functions: state_json, write_state, read_state, state_of,
check_state_starts.

Satisfies: spec 3.3 (start from a state file), 5.8 (state files), rule I1.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..inputs.case_schema import CaseDef, CaseFile, StartKind, state_file_path
from ..types import Finding, Severity, k_to_c
from .checks import case_path
from .solve_case import CaseSolution, OrbitSolution, TransientSolution, end_state_k

STATE_SCHEMA = "tcs-state/2"
OLD_SCHEMA = "tcs-state/1"
DECIMALS = 6
STATE_KEYS: tuple[str, ...] = (
    "schema", "graph", "graph_sha256", "environment", "case", "life", "temps_c",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class StateFile:
    """Content of a state file.

    Inputs (fields): graph (str): graph name; graph_sha256 (str): of the graph file;
        environment (str); case (str): case id; life (str): ``bol`` or ``eol``;
        temps_c (dict[str, float]): node id -> deg C, in network order.
    """

    graph: str
    graph_sha256: str
    environment: str
    case: str
    life: str
    temps_c: dict[str, float]


def state_json(state: StateFile) -> str:
    """Text of a state file (see module notes).

    Inputs: state (StateFile). Outputs: str: JSON, two-space indentation, final line end.
    Notes: ``+ 0.0`` turns a rounded ``-0.0`` into ``0.0``.
    """
    temps = {node: round(value, DECIMALS) + 0.0 for node, value in state.temps_c.items()}
    data = {
        "schema": STATE_SCHEMA,
        "graph": state.graph,
        "graph_sha256": state.graph_sha256,
        "environment": state.environment,
        "case": state.case,
        "life": state.life,
        "temps_c": temps,
    }
    return json.dumps(data, indent=2, ensure_ascii=True) + "\n"


def write_state(path: Path, state: StateFile) -> None:
    """Write a state file (UTF-8, ``\\n``), creating folders.

    Inputs: path (Path); state (StateFile). Outputs: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state_json(state), encoding="utf-8", newline="\n")


def _text(data: Mapping[str, object], key: str) -> str:
    """A text field of a state file.

    Inputs: data (Mapping[str, object]); key (str). Outputs: str.
    Notes: raises ValueError when the field is missing or not text.
    """
    value = data.get(key)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' is missing or not text")
    return value


def read_state(path: Path) -> StateFile:
    """Read a ``tcs-state/2`` file.

    Inputs: path (Path). Outputs: StateFile.
    Notes: raises OSError when the file cannot be read and ValueError when it is not
        valid JSON, not ``tcs-state/2`` (a ``tcs-state/1`` file has its own message) or
        has a malformed field.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"the file is not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError("the file is not a JSON object")
    schema = data.get("schema")
    if schema == OLD_SCHEMA:
        raise ValueError(
            f"the file is '{OLD_SCHEMA}', the old format with a coating level; write it "
            f"again with a new run (format '{STATE_SCHEMA}')"
        )
    if schema != STATE_SCHEMA:
        raise ValueError(f"the schema is {schema!r}, not '{STATE_SCHEMA}'")
    raw = data.get("temps_c")
    if not isinstance(raw, dict):
        raise ValueError("'temps_c' is missing or not an object")
    temps: dict[str, float] = {}
    for node, value in raw.items():
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"'temps_c.{node}' is not a number")
        temps[str(node)] = float(value)
    return StateFile(
        _text(data, "graph"),
        _text(data, "graph_sha256"),
        _text(data, "environment"),
        _text(data, "case"),
        _text(data, "life"),
        temps,
    )


def state_of(solution: CaseSolution, graph_name: str, graph_sha256: str) -> StateFile | None:
    """End state of an ``orbit`` or ``transient`` solution as a state file.

    Inputs: solution (CaseSolution); graph_name (str); graph_sha256 (str).
    Outputs: StateFile | None: None for a bound or a failed case.
    Notes: the nodes are ``problem.outputs`` (every diffusion node: payload nodes, then
        environment diffusion nodes); the end state is the last row of the last orbit
        of an orbit and the final state of a transient.
    """
    if not isinstance(solution, OrbitSolution | TransientSolution):
        return None
    end = end_state_k(solution)
    if end is None:
        return None
    nodes = solution.problem.network.nodes
    temps = {nodes[i].name: k_to_c(float(end[i])) for i in solution.problem.outputs}
    point = solution.point
    return StateFile(
        graph_name,
        graph_sha256,
        point.environment,
        solution.case.id,
        point.life.value.lower(),
        temps,
    )


def _check_one(
    case: CaseDef,
    path: Path,
    graph: tuple[str, str],
    nodes: Sequence[str],
    obj: str,
) -> tuple[list[Finding], dict[str, float] | None]:
    """Rule I1 for one ``state_file`` start.

    Inputs: case (CaseDef); path (Path): the resolved file path; graph (tuple[str, str]):
        name and SHA-256 of the graph of this run; nodes (Sequence[str]): diffusion
        nodes of the network of the case's environment; obj (str): object path.
    Outputs: (findings, node -> deg C, or None when the file cannot be used).
    """
    written = case.start.state_file if case.start is not None else str(path)
    try:
        state = read_state(path)
    except FileNotFoundError:
        msg = f"the state file '{written}' ({path}) does not exist; run the case that writes it."
        return [Finding("I1", Severity.ERROR, obj, msg)], None
    except (OSError, ValueError) as exc:
        msg = f"cannot use the state file '{written}': {exc}."
        return [Finding("I1", Severity.ERROR, obj, msg)], None
    out: list[Finding] = []
    if (state.graph, state.graph_sha256) != graph:
        msg = (
            f"the state file was written for graph '{state.graph}' "
            f"(SHA-256 {state.graph_sha256[:12]}), not for this graph '{graph[0]}' "
            f"(SHA-256 {graph[1][:12]}); check that it is the right file."
        )
        out.append(Finding("I1", Severity.WARN, obj, msg))
        extra = [name for name in state.temps_c if name not in set(nodes)]
        if extra:
            msg = f"the state file holds nodes {extra} that this network lacks; they are ignored."
            out.append(Finding("I1", Severity.WARN, obj, msg))
    return out, dict(state.temps_c)


def check_state_starts(
    case_file: CaseFile,
    cases: Sequence[CaseDef],
    graph: tuple[str, str],
    nodes: Mapping[str, Sequence[str]],
) -> tuple[list[Finding], dict[str, dict[str, float]]]:
    """Rule I1 for every ``state_file`` start of a case file (see module notes).

    Inputs: case_file (CaseFile): for the folder of relative paths and the object path;
        cases (Sequence[CaseDef]): resolved cases; graph (tuple[str, str]): name and
        SHA-256 of the graph of this run; nodes (Mapping[str, Sequence[str]]):
        environment name -> diffusion nodes of its network.
    Outputs: (findings, case id -> node -> deg C for every file that can be used).
    """
    findings: list[Finding] = []
    temps: dict[str, dict[str, float]] = {}
    source = case_file.source.name
    for case in cases:
        start = case.start
        if start is None or start.kind is not StartKind.STATE_FILE:
            continue
        obj = case_path(source, case.id) + ".start.state_file"
        path = state_file_path(case_file, start)
        env_nodes = nodes.get(case.environment or "", ())
        found, values = _check_one(case, path, graph, env_nodes, obj)
        findings += found
        if values is not None:
            temps[case.id] = values
    return findings, temps
