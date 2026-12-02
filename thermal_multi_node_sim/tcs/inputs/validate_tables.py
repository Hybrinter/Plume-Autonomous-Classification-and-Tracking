"""Report tables and provenance rules: O1, P1 (structured rows) and P2.

Non-obvious behaviour:
    - The tables are data (``FinishRow``, ``ProvenanceTable``) so the validation report
      and the viewer render them; each also gives one INFO finding that summarises it.
    - O1 lists every payload surface with its finish, both absorptances, the emittance
      and the minimum temperature of the finish (None when the finish is not defined;
      S4 reports that). Areas are net areas (holes subtracted, ``derive.net_area_m2``);
      the share is of the summed net area of every payload surface. The O1 finding
      gives the share of each finish.
    - P1 counts every record that has a tag, lists every ASSUMED and OPEN record, and
      puts every record whose ``note`` contains "Waits for Aegis" (any letter case,
      with or without a tag) in a table of its own.
    - P2 reads ``src`` texts of the form ``INPUTS <section>[, <section>...]`` (any number
      of such groups in one text) and reports a section that is not a heading of
      ``INPUTS.md``. Other text in ``src`` is ignored.

Satisfies: spec 4.3, 5.14 rules O1, P1, P2.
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
class FinishRow:
    """One payload surface with its finish (rule O1).

    Inputs: surface, node, finish (str); area_m2 (float): net area;
        share (float): of the total net payload surface area;
        absorptance_bol, absorptance_eol, emittance (float | None): optics of the
        finish; min_temp_c (float | None): minimum temperature of the finish in deg C.
    Notes: the optics are None when the finish is not in the graph's ``finishes``.
    """

    surface: str
    node: str
    finish: str
    area_m2: float
    share: float
    absorptance_bol: float | None
    absorptance_eol: float | None
    emittance: float | None
    min_temp_c: float | None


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


def finish_table(graph: Graph) -> tuple[FinishRow, ...]:
    """Rows of rule O1. Inputs: graph (Graph). Outputs: tuple[FinishRow, ...]."""
    holes = {s.id: shape_area_m2(s.shape) for node in graph.nodes for s in node.surfaces}
    if graph.mount is not None and graph.mount.footprint is not None:
        holes[FOOTPRINT_ID] = footprint_area_m2(graph.mount.footprint)
    areas = [(node.id, s, net_area_m2(s, holes)) for node in graph.nodes for s in node.surfaces]
    total = sum(area for _node, _s, area in areas)
    rows: list[FinishRow] = []
    for node, s, area in areas:
        share = area / total if total > 0.0 else 0.0
        finish = graph.finishes.get(s.finish)
        if finish is None:
            rows.append(FinishRow(s.id, node, s.finish, area, share, None, None, None, None))
            continue
        min_c = None if finish.min_temp_k is None else k_to_c(finish.min_temp_k)
        rows.append(
            FinishRow(
                s.id,
                node,
                s.finish,
                area,
                share,
                finish.absorptance_bol,
                finish.absorptance_eol,
                finish.emittance,
                min_c,
            )
        )
    return tuple(rows)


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
    finishes: Sequence[FinishRow],
    prov: ProvenanceTable,
    graph_source: str,
    study_source: str,
) -> list[Finding]:
    """The INFO findings that announce the O1 and P1 tables.

    Inputs: finishes (Sequence[FinishRow]); prov (ProvenanceTable);
        graph_source, study_source (str): file names.
    Outputs: list[Finding] in the order O1, P1.
    Notes: the O1 message gives the share of the payload surface area of each finish,
    largest first.
    """
    out = Out(graph_source)
    shares: dict[str, float] = {}
    for row in finishes:
        shares[row.finish] = shares.get(row.finish, 0.0) + row.share
    ranked = sorted(shares.items(), key=lambda item: -item[1])
    by_finish = ", ".join(f"{fid} {share:.1%}" for fid, share in ranked)
    out.add(
        "O1",
        "(table)",
        f"{len(finishes)} payload surfaces, {len(shares)} finishes (share of the payload "
        f"surface area: {by_finish or 'none'}); see the finish table.",
    )
    study_out = Out(study_source)
    counts = ", ".join(f"{tag} {n}" for tag, n in prov.counts.items())
    study_out.add(
        "P1",
        "(table)",
        f"values by tag: {counts}. {len(prov.assumed_open)} are "
        f"ASSUMED or OPEN, {len(prov.waits_for_aegis)} wait for Aegis; see the "
        "provenance tables.",
    )
    return out.findings + study_out.findings
