"""Static validation of a run's inputs (spec 5.14): one entry point and the report type.

``validate_all`` runs, in order: the loader's findings (S1, S2, S8, S9), then O1, O4
and P1 (their tables announced first), the graph rules, the study rules, the
graph-study modes check, per environment its own rules and the combination rules
(S3, S4, T3), and P2. Geometry rules (G, K4, K5), I1 and E rules are not here.

The per-file functions are re-exported here: ``validate_graph``, ``validate_env``,
``validate_study``, ``validate_graph_study``, ``validate_combination``.

Non-obvious behaviour:
    - A file that did not load (None) is skipped; its S1/S2 findings stand alone.
    - P2 is skipped when ``sections`` is None (no ``INPUTS.md`` available).

Satisfies: spec 5.14 rules S1-S9, T1-T4, M1-M3, K1-K3, O1-O4, P1, P2.
"""

from dataclasses import dataclass

from ..types import Finding, Severity
from .load import Inputs
from .validate_cross import validate_combination
from .validate_env import validate_env
from .validate_graph import validate_graph
from .validate_study import validate_graph_study, validate_study
from .validate_tables import (
    CoatingRow,
    FixedFinishRow,
    ProvenanceTable,
    check_sources,
    coating_table,
    fixed_finish_table,
    provenance_table,
    table_findings,
)

__all__ = [
    "ValidationReport",
    "has_error",
    "validate_all",
    "validate_combination",
    "validate_env",
    "validate_graph",
    "validate_graph_study",
    "validate_study",
]


@dataclass(slots=True, frozen=True)
class ValidationReport:
    """Findings and the tables of rules O1, O4 and P1.

    Inputs: findings (tuple[Finding, ...]); fixed_finishes (tuple[FixedFinishRow, ...]);
        coatings (tuple[CoatingRow, ...]); provenance (ProvenanceTable).
    """

    findings: tuple[Finding, ...]
    fixed_finishes: tuple[FixedFinishRow, ...]
    coatings: tuple[CoatingRow, ...]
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
    fixed = fixed_finish_table(graph) if graph is not None else ()
    coatings = coating_table(study) if study is not None else ()
    prov = provenance_table(graph, envs, study)
    graph_source = graph.source if graph is not None else "graph"
    study_source = study.source if study is not None else "study.json"
    findings += table_findings(fixed, coatings, prov, graph_source, study_source)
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
    return ValidationReport(tuple(findings), fixed, coatings, prov)
