"""The validation report ``runs/<graph>/validation.md`` (spec 5.14).

Order of the page: a heading with the counts by severity; the fixed-finish table (rule
O1); the coating table (rule O4); the findings, ERROR first, then WARN, then INFO, each
in the order they were raised; the provenance tables (rule P1: counts by tag, every
ASSUMED and OPEN value, the values that wait for Aegis).

Non-obvious behaviour:
    - The text is pure ASCII with ``\\n`` line ends and no time stamp, so the same inputs
      give the same bytes. A ``|`` inside a cell is written ``\\|`` and a line break as a
      space, so a message cannot break the Markdown table.
    - Findings that are exactly equal (same rule, severity, object and message) are listed
      once; ``check`` raises the per-graph geometry rules once per environment.

Functions: render_validation_md, count_by_severity, unique_findings.

Satisfies: spec 5.14 (validation report), rules O1, O4, P1 (tables printed).
"""

from collections.abc import Sequence

from ..inputs.validate_tables import CoatingRow, FixedFinishRow, ProvenanceRow, ProvenanceTable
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


def _fixed_table(rows: Sequence[FixedFinishRow]) -> list[str]:
    """Lines of the O1 table. Inputs: rows. Outputs: list[str]."""
    lines = [
        "## Payload surfaces with a fixed finish (O1)",
        "",
        "Every other payload surface takes the swept coating.",
        "",
    ]
    if not rows:
        return [*lines, "None.", ""]
    lines += [
        "| Surface | Node | Finish | Area (m^2) | Share of payload area |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {_cell(r.surface)} | {_cell(r.node)} | {_cell(r.finish)} | "
            f"{r.area_m2:.6f} | {100.0 * r.share:.2f} % |"
        )
    total = sum(r.share for r in rows)
    lines.append(f"| total | | | {sum(r.area_m2 for r in rows):.6f} | {100.0 * total:.2f} % |")
    return [*lines, ""]


def _coating_table(rows: Sequence[CoatingRow]) -> list[str]:
    """Lines of the O4 table. Inputs: rows. Outputs: list[str]."""
    lines = ["## Coatings (O4)", ""]
    if not rows:
        return [*lines, "None.", ""]
    lines += [
        "| Coating | Label | Absorptance bol | Absorptance eol | Emittance | Min temp (C) "
        "| Limitations |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {_cell(r.id)} | {_cell(r.label)} | {_num(r.absorptance_bol, 3)} | "
            f"{_num(r.absorptance_eol, 3)} | {r.emittance:.3f} | {_num(r.min_temp_c, 1)} | "
            f"{_cell(r.note)} |"
        )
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
    fixed: Sequence[FixedFinishRow],
    coatings: Sequence[CoatingRow],
    findings: Sequence[Finding],
    provenance: ProvenanceTable,
    environments: Sequence[str],
) -> str:
    """Text of ``validation.md``.

    Inputs: title (str): the graph name; fixed (O1 rows); coatings (O4 rows); findings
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
    lines += _fixed_table(fixed)
    lines += _coating_table(coatings)
    lines += _findings(unique)
    lines += _provenance(provenance)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
