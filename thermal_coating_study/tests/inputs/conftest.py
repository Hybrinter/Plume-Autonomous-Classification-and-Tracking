"""Shared fixtures for the input tests: the installed examples as raw JSON and a pipeline
that runs a mutated copy through fmt, the loader and every static rule; the same for the
installed case file against the installed graph, environments, study and configs."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tcs.inputs.fmt import format_json
from tcs.inputs.load import (
    Inputs,
    cases_from_text,
    environment_from_text,
    graph_from_text,
    load_inputs,
    read_inputs_sections,
    study_from_text,
)
from tcs.inputs.study_schema import Study
from tcs.inputs.validate import ValidationReport, validate_all
from tcs.inputs.validate_cases import validate_cases
from tcs.settings import Configs
from tcs.types import Finding

ROOT = Path(__file__).resolve().parents[2]
ENV_NAMES = ("on_facility", "transfer", "worksite")
TABLE_RULES = frozenset({"O1", "P1"})
SECTIONS = read_inputs_sections(ROOT / "INPUTS.md")


Example = dict[str, Any]
"""Raw JSON of the example files, free to mutate: keys graph, envs (by name), study."""


def _read(path: Path) -> dict[str, Any]:
    """Parse one example file."""
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return value


_PRISTINE: Example = {
    "graph": _read(ROOT / "graphs" / "baseline.json"),
    "envs": {name: _read(ROOT / "environments" / f"{name}.json") for name in ENV_NAMES},
    "study": _read(ROOT / "study.json"),
}


def run_example(example: Example) -> ValidationReport:
    """Write each raw file canonically, load it and run every static rule."""
    graph = graph_from_text(format_json(example["graph"]), "baseline.json")
    envs = [
        environment_from_text(format_json(raw), f"{name}.json")
        for name, raw in example["envs"].items()
    ]
    study = study_from_text(format_json(example["study"]), "study.json")
    findings = list(graph.findings)
    for env in envs:
        findings.extend(env.findings)
    findings.extend(study.findings)
    loaded = tuple(env.value for env in envs if env.value is not None)
    inputs = Inputs(graph.value, loaded, study.value, tuple(findings))
    return validate_all(inputs, SECTIONS)


_BASELINE = frozenset(run_example(_PRISTINE).findings)


@pytest.fixture
def example() -> Example:
    """A fresh deep copy of the example files."""
    return copy.deepcopy(_PRISTINE)


@pytest.fixture
def new_findings() -> Callable[[Example], list[Finding]]:
    """Findings of a mutated example that the unmutated example does not give."""

    def compute(mutated: Example) -> list[Finding]:
        """Run the pipeline and drop baseline findings and table announcements."""
        report = run_example(mutated)
        return [f for f in report.findings if f not in _BASELINE and f.rule not in TABLE_RULES]

    return compute


def node(raw: dict[str, Any], node_id: str) -> dict[str, Any]:
    """The raw node with this id."""
    found: dict[str, Any] = next(n for n in raw["nodes"] if n["id"] == node_id)
    return found


def by_id(items: list[dict[str, Any]], item_id: str) -> dict[str, Any]:
    """The raw list item with this id."""
    found: dict[str, Any] = next(item for item in items if item.get("id") == item_id)
    return found


@pytest.fixture
def get_node() -> Callable[[dict[str, Any], str], dict[str, Any]]:
    """Accessor for a raw node by id."""
    return node


@pytest.fixture
def get_item() -> Callable[[list[dict[str, Any]], str], dict[str, Any]]:
    """Accessor for a raw list item by id."""
    return by_id


@pytest.fixture
def run() -> Callable[[Example], ValidationReport]:
    """The whole static pipeline: fmt, load, validate."""
    return run_example


_INSTALLED = load_inputs(
    ROOT / "graphs" / "baseline.json",
    [ROOT / "environments" / f"{name}.json" for name in ENV_NAMES],
    ROOT / "study.json",
)
_PRISTINE_CASES: dict[str, Any] = _read(ROOT / "cases" / "baseline.json")

CaseCheck = Callable[..., list[Finding]]
"""Signature: (raw cases, study=None, file_name="baseline.json") -> findings."""


@pytest.fixture
def cases_raw() -> dict[str, Any]:
    """A fresh deep copy of the installed case file."""
    return copy.deepcopy(_PRISTINE_CASES)


@pytest.fixture
def installed() -> Inputs:
    """The installed graph, environments and study, loaded."""
    return _INSTALLED


@pytest.fixture
def check_cases(configs: Configs) -> CaseCheck:
    """Write raw cases canonically, load them and run ``validate_cases``."""

    def compute(
        raw: dict[str, Any], study: Study | None = None, file_name: str = "baseline.json"
    ) -> list[Finding]:
        """Loader findings, then the validation findings when the file loaded."""
        loaded = cases_from_text(format_json(raw), file_name)
        findings = list(loaded.findings)
        graph, used = _INSTALLED.graph, study or _INSTALLED.study
        if loaded.value is not None and graph is not None and used is not None:
            findings += validate_cases(loaded.value, graph, _INSTALLED.environments, used, configs)
        return findings

    return compute
