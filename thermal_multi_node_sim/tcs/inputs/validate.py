"""Static validation of a run's inputs (spec 5.14): one entry point and the report type.

``validate_all`` runs, in order: the loader's findings (S1, S2, S8, S9), then O1 and P1
(their tables announced first), the graph rules, the study rules, the
graph-study modes check, per environment its own rules and the combination rules
(S3, S4, T3), and P2. Geometry rules (G, K4, K5), I1 and E rules are not here.

``validate_with_cases`` runs ``validate_all`` and then the case file: its loader findings
and ``validate_cases``.

The per-file functions are re-exported here: ``validate_graph``, ``validate_env``,
``validate_study``, ``validate_graph_study``, ``validate_combination``,
``validate_cases``.

Non-obvious behaviour:
    - A file that did not load (None) is skipped; its S1/S2 findings stand alone.
    - P2 is skipped when ``sections`` is None (no ``INPUTS.md`` available).
    - ``validate_cases`` runs only when the case file, the graph and the study loaded.

Satisfies: spec 5.14 rules S1-S9, T1-T4, M1-M3, K1-K3, O1, O3, P1, P2.
"""

from dataclasses import dataclass

from ..settings import Configs
from ..types import Finding, Severity
from .case_schema import CaseFile
from .load import Inputs, Loaded
from .validate_cases import validate_cases
from .validate_cross import validate_combination
from .validate_env import validate_env
from .validate_graph import validate_graph
from .validate_study import validate_graph_study, validate_study
from .validate_tables import (
    FinishRow,
    ProvenanceTable,
    check_sources,
    finish_table,
    provenance_table,
    table_findings,
)

__all__ = [
    "ValidationReport",
    "has_error",
    "validate_all",
    "validate_cases",
    "validate_combination",
    "validate_env",
    "validate_graph",
    "validate_graph_study",
    "validate_study",
    "validate_with_cases",
]


@dataclass(slots=True, frozen=True)
class ValidationReport:
    """Findings and the tables of rules O1 and P1.

    Inputs: findings (tuple[Finding, ...]); finishes (tuple[FinishRow, ...]): one row
        per payload surface; provenance (ProvenanceTable).
    """

    findings: tuple[Finding, ...]
    finishes: tuple[FinishRow, ...]
    provenance: ProvenanceTable


def has_error(findings: tuple[Finding, ...] | list[Finding]) -> bool:
    """True if any finding is an ERROR. Inputs: findings. Outputs: bool."""
    return any(f.severity is Severity.ERROR for f in findings)


def validate_all(inputs: Inputs, sections: frozenset[str] | None) -> ValidationReport:
    """Run every static rule on the loaded inputs of one run.

    Inputs: inputs (Inputs): from ``load_inputs``; sections (frozenset[str] | None):
        ``read_inputs_sections()``, or None to skip P2.
    Outputs: ValidationReport.
    """
    graph, envs, study = inputs.graph, inputs.environments, inputs.study
    findings: list[Finding] = list(inputs.findings)
    finishes = finish_table(graph) if graph is not None else ()
    prov = provenance_table(graph, envs, study)
    graph_source = graph.source if graph is not None else "graph"
    study_source = study.source if study is not None else "study.json"
    findings += table_findings(finishes, prov, graph_source, study_source)
    if graph is not None:
        findings += validate_graph(graph)
    if study is not None:
        findings += validate_study(study)
        if graph is not None:
            findings += validate_graph_study(graph, study)
    for env in envs:
        findings += validate_env(env)
        if graph is not None and study is not None:
            findings += validate_combination(graph, env, study)
    if sections is not None:
        findings += check_sources(graph, envs, study, sections)
    return ValidationReport(tuple(findings), finishes, prov)


def validate_with_cases(
    inputs: Inputs,
    sections: frozenset[str] | None,
    cases: Loaded[CaseFile],
    configs: Configs,
) -> ValidationReport:
    """Run every static rule on the inputs of one run and on its case file.

    Inputs: inputs (Inputs): from ``load_inputs``, with the environments the cases name;
        sections (frozenset[str] | None): as for ``validate_all``; cases
        (Loaded[CaseFile]): from ``load_cases``; configs (Configs).
    Outputs: ValidationReport: the report of ``validate_all`` with the case file's loader
        findings and the ``validate_cases`` findings after its own.
    """
    report = validate_all(inputs, sections)
    findings = list(report.findings) + list(cases.findings)
    if cases.value is not None and inputs.graph is not None and inputs.study is not None:
        findings += validate_cases(
            cases.value, inputs.graph, inputs.environments, inputs.study, configs
        )
    return ValidationReport(tuple(findings), report.finishes, report.provenance)
