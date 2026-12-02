"""The validation report ``runs/<graph>/validation.md`` (spec 5.14).

Order of the page: a heading with the counts by severity; the finish table (rule O1:
every payload surface with its finish, the absorptance at ``bol`` and ``eol``, the
emittance and the minimum temperature of the finish); the findings, ERROR first, then
WARN, then INFO, each in the order they were raised; the provenance tables (rule P1:
counts by tag, every ASSUMED and OPEN value, the values that wait for Aegis).

Non-obvious behaviour:
    - The text is pure ASCII with ``\\n`` line ends and no time stamp, so the same inputs
      give the same bytes. A ``|`` inside a cell is written ``\\|`` and a line break as a
      space, so a message cannot break the Markdown table.
    - Findings that are exactly equal (same rule, severity, object and message) are listed
      once; ``check`` raises the per-graph geometry rules once per environment.

Functions: render_validation_md, count_by_severity, unique_findings.

Satisfies: spec 5.14 (validation report), 6 (``validation.md``), rules O1, P1 (tables
printed).
"""

from collections.abc import Sequence

from ..inputs.validate_tables import FinishRow, ProvenanceRow, ProvenanceTable
from ..types import Finding, Severity

ORDER: tuple[Severity, ...] = (Severity.ERROR, Severity.WARN, Severity.INFO)


def _cell(value: str | None) -> str:
    """Escape one table cell. Inputs: value (str | None). Outputs: str."""
    if value is None:
        return ""
    text = value.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return text.encode("ascii", "replace").decode("ascii")


def _num(value: float | None, digits: int) -> str:
    """Number cell with fixed decimals; empty for None. Outputs: str."""
    return "" if value is None else f"{value:.{digits}f}"


def unique_findings(findings: Sequence[Finding]) -> list[Finding]:
    """Findings with exact duplicates removed, first occurrence kept.

    Inputs: findings (Sequence[Finding]). Outputs: list[Finding].
    """
    seen: set[Finding] = set()
    out: list[Finding] = []
    for f in findings:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def count_by_severity(findings: Sequence[Finding]) -> dict[Severity, int]:
    """Counts per severity. Inputs: findings. Outputs: dict[Severity, int] in ERROR, WARN,
    INFO order.
    """
    return {s: sum(1 for f in findings if f.severity is s) for s in ORDER}


def _finish_table(rows: Sequence[FinishRow]) -> list[str]:
    """Lines of the O1 table.

    Inputs: rows (Sequence[FinishRow]). Outputs: list[str].
    Notes: optics cells are empty for a finish that is not defined (rule S4 reports it).
    """
    lines = ["## Payload surfaces and their finishes (O1)", ""]
    if not rows:
        return [*lines, "None.", ""]
    lines += [
        "| Surface | Node | Finish | Area (m^2) | Share of payload area | Absorptance bol "
        "| Absorptance eol | Emittance | Min temp (C) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {_cell(r.surface)} | {_cell(r.node)} | {_cell(r.finish)} | "
            f"{r.area_m2:.6f} | {100.0 * r.share:.2f} % | {_num(r.absorptance_bol, 3)} | "
            f"{_num(r.absorptance_eol, 3)} | {_num(r.emittance, 3)} | {_num(r.min_temp_c, 1)} |"
        )
    total = sum(r.share for r in rows)
    area = sum(r.area_m2 for r in rows)
    lines.append(f"| total | | | {area:.6f} | {100.0 * total:.2f} % | | | | |")
    return [*lines, ""]


def _findings(findings: Sequence[Finding]) -> list[str]:
    """Lines of the findings section. Inputs: findings. Outputs: list[str]."""
    lines = ["## Findings", ""]
    for severity in ORDER:
        group = [f for f in findings if f.severity is severity]
        lines += [f"### {severity.value} ({len(group)})", ""]
        if not group:
            lines += ["None.", ""]
            continue
        lines += ["| Rule | Object | Message |", "|---|---|---|"]
        lines += [f"| {f.rule} | {_cell(f.obj)} | {_cell(f.message)} |" for f in group]
        lines.append("")
    return lines


def _prov_rows(title: str, rows: Sequence[ProvenanceRow]) -> list[str]:
    """Lines of one provenance list. Inputs: title; rows. Outputs: list[str]."""
    lines = [f"### {title} ({len(rows)})", ""]
    if not rows:
        return [*lines, "None.", ""]
    lines += ["| Object | Tag | Source | Note |", "|---|---|---|---|"]
    lines += [
        f"| {_cell(r.obj)} | {_cell(r.tag)} | {_cell(r.src)} | {_cell(r.note)} |" for r in rows
    ]
    return [*lines, ""]


def _provenance(table: ProvenanceTable) -> list[str]:
    """Lines of the P1 tables. Inputs: table. Outputs: list[str]."""
    lines = ["## Provenance (P1)", "", "| Tag | Values |", "|---|---|"]
    lines += [f"| {_cell(tag)} | {n} |" for tag, n in table.counts.items()]
    lines.append("")
    lines += _prov_rows("Values that wait for Aegis", table.waits_for_aegis)
    lines += _prov_rows("ASSUMED and OPEN values", table.assumed_open)
    return lines


def render_validation_md(
    title: str,
    finishes: Sequence[FinishRow],
    findings: Sequence[Finding],
    provenance: ProvenanceTable,
    environments: Sequence[str],
) -> str:
    """Text of ``validation.md``.

    Inputs: title (str): the graph name; finishes (Sequence[FinishRow]): O1 rows; findings
    (Sequence[Finding]): static and geometry findings in raised order; provenance
    (ProvenanceTable); environments (Sequence[str]): names of the environments checked.
    Outputs: str (ASCII, ``\\n`` line ends, trailing newline).
    """
    unique = unique_findings(findings)
    counts = count_by_severity(unique)
    summary = ", ".join(f"{n} {s.value}" for s, n in counts.items())
    lines = [
        f"# Validation of {_cell(title)}",
        "",
        f"Environments: {', '.join(_cell(e) for e in environments) or 'none'}.",
        "",
        f"Findings: {summary}.",
        "",
    ]
    lines += _finish_table(finishes)
    lines += _findings(unique)
    lines += _provenance(provenance)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
