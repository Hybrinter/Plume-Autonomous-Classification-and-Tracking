"""Report tables and provenance rules: O1, O4, P1 (structured rows) and P2.

Non-obvious behaviour:
    - The tables are data (``FixedFinishRow``, ``CoatingRow``, ``ProvenanceTable``) so the
      validation report and the viewer render them; each also gives one INFO finding
      that summarises it.
    - O1 areas are net areas (holes subtracted, ``derive.net_area_m2``); the share is of
      the summed net area of every payload surface.
    - P1 counts every record that has a tag, lists every ASSUMED and OPEN record, and
      puts every record whose ``note`` contains "Waits for Aegis" (any letter case,
      with or without a tag) in a table of its own.
    - P2 reads ``src`` texts of the form ``INPUTS <section>[, <section>...]`` (any number
      of such groups in one text) and reports a section that is not a heading of
      ``INPUTS.md``. Other text in ``src`` is ignored.

Satisfies: spec 5.14 rules O1, O4, P1, P2.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..types import Finding, k_to_c
from .derive import footprint_area_m2, net_area_m2, shape_area_m2
from .env_schema import Environment
from .graph_schema import Graph
from .study_schema import Study
from .validate_common import FOOTPRINT_ID, Out, ProvRecord, env_prov, graph_prov, study_prov

_TOKEN = r"[0-9]+[A-Z]?(?:\.[0-9]+[A-Z]?)*"
_INPUTS_REF = re.compile(rf"INPUTS\s+({_TOKEN}(?:\s*,\s*{_TOKEN})*)")
_AEGIS = "waits for aegis"


@dataclass(slots=True, frozen=True)
class FixedFinishRow:
    """One payload surface with a fixed finish (rule O1).

    Inputs: surface, node, finish (str); area_m2 (float): net area;
        share (float): of the total net payload surface area.
    """

    surface: str
    node: str
    finish: str
    area_m2: float
    share: float


@dataclass(slots=True, frozen=True)
class CoatingRow:
    """One coating (rule O4).

    Inputs: id (str); label (str | None); absorptance_bol, absorptance_eol (float | None);
        emittance (float); min_temp_c (float | None); note (str | None).
    """

    id: str
    label: str | None
    absorptance_bol: float | None
    absorptance_eol: float | None
    emittance: float
    min_temp_c: float | None
    note: str | None


@dataclass(slots=True, frozen=True)
class ProvenanceRow:
    """One ASSUMED or OPEN record, or one record that waits for Aegis (rule P1).

    Inputs: obj (str): ``<file>:<path>``; tag (str | None); src, note (str | None).
    Notes: ``tag`` is None only in the Aegis table, for a record (such as a boundary
    node) whose note says "Waits for Aegis" while its tag sits on a sub-record.
    """

    obj: str
    tag: str | None
    src: str | None
    note: str | None


@dataclass(slots=True, frozen=True)
class ProvenanceTable:
    """Rule P1 tables.

    Inputs: counts (dict[str, int]): records per tag, in tag order of first use;
        assumed_open (tuple[ProvenanceRow, ...]); waits_for_aegis
        (tuple[ProvenanceRow, ...]): the subset whose note says "Waits for Aegis".
    """

    counts: dict[str, int]
    assumed_open: tuple[ProvenanceRow, ...]
    waits_for_aegis: tuple[ProvenanceRow, ...]


def fixed_finish_table(graph: Graph) -> tuple[FixedFinishRow, ...]:
    """Rows of rule O1. Inputs: graph (Graph). Outputs: tuple[FixedFinishRow, ...]."""
    holes = {s.id: shape_area_m2(s.shape) for node in graph.nodes for s in node.surfaces}
    if graph.mount is not None and graph.mount.footprint is not None:
        holes[FOOTPRINT_ID] = footprint_area_m2(graph.mount.footprint)
    areas = [(node.id, s, net_area_m2(s, holes)) for node in graph.nodes for s in node.surfaces]
    total = sum(area for _node, _s, area in areas)
    return tuple(
        FixedFinishRow(s.id, node, s.finish, area, area / total if total > 0.0 else 0.0)
        for node, s, area in areas
        if s.finish is not None
    )


def coating_table(study: Study) -> tuple[CoatingRow, ...]:
    """Rows of rule O4. Inputs: study (Study). Outputs: tuple[CoatingRow, ...]."""
    return tuple(
        CoatingRow(
            c.id,
            c.label,
            c.absorptance_bol,
            c.absorptance_eol,
            c.emittance,
            None if c.min_temp_k is None else k_to_c(c.min_temp_k),
            c.prov.note,
        )
        for c in study.coatings
    )


def _all_records(
    graph: Graph | None, envs: Sequence[Environment], study: Study | None
) -> list[tuple[str, ProvRecord]]:
    """Every provenance record with its file. Outputs: list[tuple[str, ProvRecord]]."""
    records: list[tuple[str, ProvRecord]] = []
    if graph is not None:
        records += [(graph.source, r) for r in graph_prov(graph)]
    for env in envs:
        records += [(env.source, r) for r in env_prov(env)]
    if study is not None:
        records += [(study.source, r) for r in study_prov(study)]
    return records


def provenance_table(
    graph: Graph | None, envs: Sequence[Environment], study: Study | None
) -> ProvenanceTable:
    """Rule P1 tables over all files of a run.

    Inputs: graph (Graph | None); envs (Sequence[Environment]); study (Study | None).
    Outputs: ProvenanceTable.
    """
    counts: dict[str, int] = {}
    rows: list[ProvenanceRow] = []
    aegis: list[ProvenanceRow] = []
    for source, record in _all_records(graph, envs, study):
        tag, note = record.prov.tag, record.prov.note
        row = ProvenanceRow(f"{source}:{record.path}", tag, record.prov.src, note)
        if note is not None and _AEGIS in note.lower():
            aegis.append(row)
        if tag is None:
            continue
        counts[tag] = counts.get(tag, 0) + 1
        if tag in ("ASSUMED", "OPEN"):
            rows.append(row)
    return ProvenanceTable(counts, tuple(rows), tuple(aegis))


def src_sections(src: str) -> list[str]:
    """Sections named by ``INPUTS <section>, ...`` groups of a ``src`` text.

    Inputs: src (str). Outputs: list[str], e.g. ``["4", "8A.3"]``.
    """
    sections: list[str] = []
    for match in _INPUTS_REF.finditer(src):
        sections += [token.strip() for token in match.group(1).split(",")]
    return sections


def check_sources(
    graph: Graph | None,
    envs: Sequence[Environment],
    study: Study | None,
    sections: frozenset[str],
) -> list[Finding]:
    """Rule P2 over all files of a run.

    Inputs: graph; envs; study; sections (frozenset[str]): headings of ``INPUTS.md``.
    Outputs: list[Finding].
    """
    findings: list[Finding] = []
    for source, record in _all_records(graph, envs, study):
        src = record.prov.src
        if src is None:
            continue
        for section in src_sections(src):
            if section not in sections:
                out = Out(source)
                out.add(
                    "P2",
                    f"{record.path}.src",
                    f"INPUTS.md has no section {section}; correct the reference.",
                )
                findings += out.findings
    return findings


def table_findings(
    fixed: Sequence[FixedFinishRow],
    coatings: Sequence[CoatingRow],
    prov: ProvenanceTable,
    graph_source: str,
    study_source: str,
) -> list[Finding]:
    """The INFO findings that announce the O1, O4 and P1 tables.

    Inputs: fixed; coatings; prov; graph_source, study_source (str): file names.
    Outputs: list[Finding] in the order O1, O4, P1.
    """
    out = Out(graph_source)
    share = sum(row.share for row in fixed)
    out.add(
        "O1",
        "(table)",
        f"{len(fixed)} payload surfaces keep a fixed finish "
        f"({share:.1%} of the payload surface area); see the fixed-finish table.",
    )
    study_out = Out(study_source)
    study_out.add(
        "O4",
        "(table)",
        f"{len(coatings)} coatings; see the coating table for "
        "absorptance at each life, emittance, minimum temperature and limitations.",
    )
    counts = ", ".join(f"{tag} {n}" for tag, n in prov.counts.items())
    study_out.add(
        "P1",
        "(table)",
        f"values by tag: {counts}. {len(prov.assumed_open)} are "
        f"ASSUMED or OPEN, {len(prov.waits_for_aegis)} wait for Aegis; see the "
        "provenance tables.",
    )
    return out.findings + study_out.findings
