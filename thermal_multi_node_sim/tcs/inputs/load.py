"""Load graph, environment, study and case files: JSON text to data classes plus findings.

Entry points: ``load_graph``, ``load_environment``, ``load_study``, ``load_cases`` (one
file each),
the ``*_from_text`` variants (used by tests and by ``fmt``-then-check flows) and
``load_inputs`` (everything for one run). ``read_inputs_sections`` reads the section
numbers of ``INPUTS.md`` for rule P2.

Non-obvious behaviour:
    - User errors never raise. A file that cannot be read or parsed gives an S1 ERROR;
      structural errors give S2 ERRORs. When any S1/S2 ERROR occurs, ``Loaded.value``
      is None and ``Loaded.findings`` says why.
    - Rules done here because they need the file itself: S1, S2, S8 (layout differs
      from ``fmt``; WARN) and S9 (``name`` differs from the file stem; graph and
      environment and case files only).
    - ``load_cases`` keeps the full path in ``CaseFile.source`` (a relative
      ``state_file`` is relative to its folder); ``cases_from_text`` keeps the name only.
    - ``*_c`` values become kelvin; ``max_rate_c_per_min`` K/s.

Satisfies: spec 4.1, 5.2, rules S1, S2, S8, S9 (thermal tool redesign).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..types import Finding, Severity
from .case_schema import CaseFile
from .env_schema import Environment
from .fmt import is_canonical
from .graph_schema import Graph
from .load_cases import read_cases
from .load_env import read_environment
from .load_graph import read_graph
from .load_json import Json, parse_json
from .load_reader import Sink
from .load_study import read_study
from .study_schema import Study

INPUTS_MD: Path = Path(__file__).resolve().parents[2] / "INPUTS.md"
_HEADING = re.compile(r"^#{1,6}\s+([0-9]+[A-Z]?(?:\.[0-9]+[A-Z]?)*)\.?\s")


@dataclass(slots=True, frozen=True)
class Loaded[T]:
    """Result of loading one file.

    Inputs: value (T | None): the typed object, None after an S1/S2 ERROR;
        findings (tuple[Finding, ...]): S1, S2, S8 and S9 findings.
    """

    value: T | None
    findings: tuple[Finding, ...]


@dataclass(slots=True, frozen=True)
class Inputs:
    """Everything loaded for one run.

    Inputs: graph (Graph | None); environments (tuple[Environment, ...]): those that
        loaded; study (Study | None); findings (tuple[Finding, ...]): of all files.
    """

    graph: Graph | None
    environments: tuple[Environment, ...]
    study: Study | None
    findings: tuple[Finding, ...]


def _start(text: str, file_name: str) -> tuple[Sink, Json]:
    """Parse text and check layout. Inputs: text; file_name. Outputs: (Sink, Json)."""
    sink = Sink(file_name)
    value, error = parse_json(text)
    if error is not None:
        sink.add("S1", Severity.ERROR, "(file)", f"the file is not valid JSON ({error}); fix it.")
        return sink, None
    if not is_canonical(text):
        sink.add(
            "S8", Severity.WARN, "(file)", "the file is not in canonical layout; run 'fmt' on it."
        )
    return sink, value


def _check_name(sink: Sink, name: str, file_name: str) -> None:
    """Rule S9. Inputs: sink; name (str); file_name (str). Outputs: None."""
    stem = Path(file_name).stem
    if name and name != stem:
        sink.add(
            "S9",
            Severity.ERROR,
            "name",
            f"'name' is '{name}' but the file is '{file_name}'; make them equal.",
        )


def graph_from_text(text: str, file_name: str) -> Loaded[Graph]:
    """Load a graph from its text.

    Inputs: text (str); file_name (str): e.g. ``baseline.json`` (for ids and S9).
    Outputs: Loaded[Graph].
    """
    sink, raw = _start(text, file_name)
    if sink.failed:
        return Loaded(None, tuple(sink.findings))
    graph = read_graph(sink, raw)
    _check_name(sink, graph.name, file_name)
    return Loaded(None if sink.failed else graph, tuple(sink.findings))


def environment_from_text(text: str, file_name: str) -> Loaded[Environment]:
    """Load an environment from its text.

    Inputs: text (str); file_name (str). Outputs: Loaded[Environment].
    """
    sink, raw = _start(text, file_name)
    if sink.failed:
        return Loaded(None, tuple(sink.findings))
    env = read_environment(sink, raw)
    _check_name(sink, env.name, file_name)
    return Loaded(None if sink.failed else env, tuple(sink.findings))


def study_from_text(text: str, file_name: str) -> Loaded[Study]:
    """Load a study file from its text.

    Inputs: text (str); file_name (str). Outputs: Loaded[Study].
    """
    sink, raw = _start(text, file_name)
    if sink.failed:
        return Loaded(None, tuple(sink.findings))
    study = read_study(sink, raw)
    return Loaded(None if sink.failed else study, tuple(sink.findings))


def _cases(text: str, file_name: str, source: Path) -> Loaded[CaseFile]:
    """Load a case file from its text with a given source path.

    Inputs: text (str); file_name (str): for ids and S9; source (Path).
    Outputs: Loaded[CaseFile].
    """
    sink, raw = _start(text, file_name)
    if sink.failed:
        return Loaded(None, tuple(sink.findings))
    case_file = read_cases(sink, raw)
    _check_name(sink, case_file.name, file_name)
    value = None if sink.failed else replace(case_file, source=source)
    return Loaded(value, tuple(sink.findings))


def cases_from_text(text: str, file_name: str) -> Loaded[CaseFile]:
    """Load a case file from its text.

    Inputs: text (str); file_name (str): e.g. ``baseline.json`` (for ids and S9).
    Outputs: Loaded[CaseFile] with ``source`` = ``Path(file_name)``.
    """
    return _cases(text, file_name, Path(file_name))


def _read(path: Path) -> tuple[str | None, Finding | None]:
    """Read a file. Inputs: path (Path). Outputs: (text, None) or (None, S1 finding)."""
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        message = f"the file cannot be read ({exc.strerror}); check the path."
        return None, Finding("S1", Severity.ERROR, f"{path.name}:(file)", message)


def load_graph(path: Path) -> Loaded[Graph]:
    """Load a graph file. Inputs: path (Path). Outputs: Loaded[Graph]."""
    text, finding = _read(path)
    if text is None:
        return Loaded(None, (finding,) if finding is not None else ())
    return graph_from_text(text, path.name)


def load_environment(path: Path) -> Loaded[Environment]:
    """Load an environment file. Inputs: path (Path). Outputs: Loaded[Environment]."""
    text, finding = _read(path)
    if text is None:
        return Loaded(None, (finding,) if finding is not None else ())
    return environment_from_text(text, path.name)


def load_study(path: Path) -> Loaded[Study]:
    """Load a study file. Inputs: path (Path). Outputs: Loaded[Study]."""
    text, finding = _read(path)
    if text is None:
        return Loaded(None, (finding,) if finding is not None else ())
    return study_from_text(text, path.name)


def load_cases(path: Path) -> Loaded[CaseFile]:
    """Load a case file. Inputs: path (Path). Outputs: Loaded[CaseFile] (source = path)."""
    text, finding = _read(path)
    if text is None:
        return Loaded(None, (finding,) if finding is not None else ())
    return _cases(text, path.name, path)


def load_inputs(graph_path: Path, env_paths: Sequence[Path], study_path: Path) -> Inputs:
    """Load the files of one run.

    Inputs: graph_path (Path); env_paths (Sequence[Path]); study_path (Path).
    Outputs: Inputs: the objects that loaded and the findings of every file, in the
    order graph, environments, study.
    """
    graph = load_graph(graph_path)
    envs = [load_environment(path) for path in env_paths]
    study = load_study(study_path)
    findings = list(graph.findings)
    for env in envs:
        findings.extend(env.findings)
    findings.extend(study.findings)
    loaded = tuple(env.value for env in envs if env.value is not None)
    return Inputs(graph.value, loaded, study.value, tuple(findings))


def read_inputs_sections(path: Path = INPUTS_MD) -> frozenset[str]:
    """Section numbers of ``INPUTS.md`` (for rule P2).

    Inputs: path (Path): defaults to ``thermal_multi_node_sim/INPUTS.md``.
    Outputs: frozenset[str]: e.g. ``{"2", "2.1", "5.1A", "8A", "8A.1"}``; empty when
    the file cannot be read.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return frozenset()
    found = (_HEADING.match(line) for line in text.splitlines())
    return frozenset(match.group(1) for match in found if match is not None)
