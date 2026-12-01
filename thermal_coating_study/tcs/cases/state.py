"""Start conditions of a transient and state files (spec 5.7 ``start`` and "State files";
rule I1).

State file (``states/<case>__<point>.json``, schema ``tcs-state/1``), keys in this order:
``schema, graph, graph_sha256, environment, coating_life, case, point, at, temps_c``;
``temps_c`` maps every coating (study order) to every written node (payload nodes in
graph order, then environment diffusion nodes) in deg C, rounded to 1e-6 C so that a
transient chained through a file matches the unsplit run to 1e-6 K. ``at`` is ``"end of
the last orbit"``, ``"steady state"`` or ``"end of the run"``. Written with two-space
indentation and a final line end; no time stamp (R17).

Rule I1 (checked before anything is solved): the file is missing, does not parse or is
not ``tcs-state/1`` (ERROR); a coating has no entry (ERROR); a node of the network is
missing from a coating's entry and the start gives no ``default_c`` (ERROR); the file
was written for another graph (WARN), and then nodes it holds that the network does not
have (WARN, ignored). Extra nodes of a file of the same graph (an environment node such
as the tray) are ignored silently.

A relative ``state_file`` path is read relative to the tool folder, else to the working
directory.

Classes: StateFile. Functions: state_path, state_json, write_state, read_state,
resolve_state_path, check_state_start, start_vector, uniform_start.

Satisfies: spec 5.7 start, state files; rule I1; notes R17.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..inputs.env_schema import Case, Environment, Start
from ..inputs.study_schema import Study
from ..types import Finding, FloatArray, Severity, c_to_k

STATE_SCHEMA = "tcs-state/1"
STATES_DIR = "states"
DECIMALS = 6


@dataclass(frozen=True, slots=True)
class StateFile:
    """Content of a state file.

    Inputs: graph, graph_sha256, environment, coating_life, case, point, at (str);
        temps_c (dict[str, dict[str, float]]): coating -> node -> deg C.
    """

    graph: str
    graph_sha256: str
    environment: str
    coating_life: str
    case: str
    point: str
    at: str
    temps_c: dict[str, dict[str, float]]


def state_path(life: Path, case: str, point: str) -> Path:
    """``<life_dir>/states/<case>__<point>.json``. Inputs: life; case; point. Outputs: Path."""
    return life / STATES_DIR / f"{case}__{point}.json"


def state_json(state: StateFile) -> str:
    """Text of a state file (see module notes). Inputs: state. Outputs: str."""
    temps = {
        coating: {node: round(value, DECIMALS) + 0.0 for node, value in nodes.items()}
        for coating, nodes in state.temps_c.items()
    }
    data = {
        "schema": STATE_SCHEMA,
        "graph": state.graph,
        "graph_sha256": state.graph_sha256,
        "environment": state.environment,
        "coating_life": state.coating_life,
        "case": state.case,
        "point": state.point,
        "at": state.at,
        "temps_c": temps,
    }
    return json.dumps(data, indent=2, ensure_ascii=True) + "\n"


def write_state(path: Path, state: StateFile) -> None:
    """Write a state file (UTF-8, ``\\n``). Inputs: path; state. Outputs: None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state_json(state), encoding="utf-8", newline="\n")


def _text(data: dict[str, object], key: str) -> str:
    """A string field or ValueError. Inputs: data; key. Outputs: str."""
    value = data.get(key)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' is missing or not text")
    return value


def read_state(path: Path) -> StateFile:
    """Read a state file. Inputs: path. Outputs: StateFile.

    Notes: raises ValueError (or OSError) when the file is unreadable or malformed.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != STATE_SCHEMA:
        raise ValueError(f"not a {STATE_SCHEMA} file")
    raw = data.get("temps_c")
    if not isinstance(raw, dict):
        raise ValueError("'temps_c' is missing")
    temps: dict[str, dict[str, float]] = {}
    for coating, nodes in raw.items():
        if not isinstance(nodes, dict):
            raise ValueError(f"'temps_c.{coating}' is not an object")
        temps[str(coating)] = {}
        for node, value in nodes.items():
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"'temps_c.{coating}.{node}' is not a number")
            temps[str(coating)][str(node)] = float(value)
    return StateFile(
        _text(data, "graph"),
        _text(data, "graph_sha256"),
        _text(data, "environment"),
        _text(data, "coating_life"),
        _text(data, "case"),
        _text(data, "point"),
        _text(data, "at"),
        temps,
    )


def resolve_state_path(text: str, root: Path) -> Path:
    """Path of a ``state_file`` entry. Inputs: text; root (tool folder). Outputs: Path."""
    path = Path(text)
    if path.is_absolute():
        return path
    first = root / path
    return first if first.exists() or not path.exists() else path


def check_state_start(
    env: Environment, case: Case, graph_name: str, study: Study, nodes: tuple[str, ...],
    root: Path,
) -> tuple[list[Finding], StateFile | None]:  # fmt: skip
    """Rule I1 for one transient that starts from a state file.

    Inputs: env; case; graph_name (str); study; nodes (tuple[str, ...]): the written
        nodes of the network; root (Path): tool folder.
    Outputs: (findings, the file or None when it cannot be used).
    """
    start = case.start
    obj = f"{env.source}:cases[{case.id}].start.state_file"
    if start.state_file is None:
        return [], None
    path = resolve_state_path(start.state_file, root)
    try:
        state = read_state(path)
    except (OSError, ValueError) as exc:
        msg = f"cannot read '{start.state_file}' ({exc}); run the case that writes it first."
        return [Finding("I1", Severity.ERROR, obj, msg)], None
    out: list[Finding] = []
    other = state.graph != graph_name
    if other:
        msg = f"the file was written for graph '{state.graph}', not '{graph_name}'; check it."
        out.append(Finding("I1", Severity.WARN, obj, msg))
    for coating in study.coatings:
        entry = state.temps_c.get(coating.id)
        if entry is None:
            msg = f"the file has no entry for coating '{coating.id}'; use a file of this study."
            out.append(Finding("I1", Severity.ERROR, obj, msg))
            continue
        missing = [n for n in nodes if n not in entry]
        if missing and start.default_k is None:
            msg = f"coating '{coating.id}': nodes {missing} are missing; add 'default_c'."
            out.append(Finding("I1", Severity.ERROR, obj, msg))
        extra = sorted(set(entry) - set(nodes))
        if extra and other:
            msg = f"coating '{coating.id}': nodes {extra} are not in this network; ignored."
            out.append(Finding("I1", Severity.WARN, obj, msg))
    usable = not any(f.severity is Severity.ERROR for f in out)
    return out, state if usable else None


def start_vector(
    state: StateFile, coating: str, names: tuple[str, ...], start: Start, default_k: float
) -> FloatArray:
    """Start temperatures of one coating from a state file.

    Inputs: state; coating (str); names (network order); start (Start): its
        ``default_k`` fills missing nodes; default_k (float): for nodes the file does not
        need to hold (boundary nodes, replaced by the solver).
    Outputs: FloatArray, (N,), K.
    """
    entry = state.temps_c.get(coating, {})
    fill = start.default_k if start.default_k is not None else default_k
    out = np.full(len(names), fill, dtype=np.float64)  # np.ndarray[float64, (N,)]
    for i, name in enumerate(names):
        if name in entry:
            out[i] = c_to_k(entry[name])
    return out


def uniform_start(names: tuple[str, ...], temp_k: float) -> FloatArray:
    """Every node at one temperature. Inputs: names; temp_k. Outputs: FloatArray, (N,)."""
    return np.full(len(names), temp_k, dtype=np.float64)
