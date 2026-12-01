"""Data embedded in the interactive view ``runs/<graph>/view.html`` (spec 5.10).

The page data is one JSON object (top-level keys, in this order): ``schema``
(``tcs-view/1``), ``title`` (graph name), ``coatings`` (id, label, color, optics),
``lives`` (``bol``, ``eol``), ``meta`` (``graph`` and ``environments``: what the resolved
graph does not carry: grid cells, mass items, conductor parts, provenance, fixed finish
values, sky region shapes), ``scenes`` (one per environment and pose: the resolved graph
as written to ``resolved/<pose>.json`` plus ``pairs``), ``validation`` (counts, the
fixed-finish table, the coating table, findings, provenance) and, on a heat-flow page
only, ``flows`` (see ``html_view.flows_block``).

Non-obvious behaviour:
    - ``meta`` needs the loaded inputs. Without them (the plain ``check`` hook) ``meta``
      holds ``{"graph": null, "environments": {}}`` and the page falls back to an
      automatic grid and says that mass items and parts are not available.
    - ``pairs`` (coating -> link id -> up to ``PAIRS_PER_LINK`` ``[surface a, surface b
      or sink, ea_m2]``) are the surface pairs that contribute most to each infrared link.
      They are recomputed from the exchange matrix exactly as ``exchange.ir_links`` sums
      them (symmetric part between real surfaces, one-sided to a sink), so the entries of
      one link add up to at most its ``ea_m2``. They need the fixed finish values and the
      coatings, so they are empty without the inputs.
    - Every float that is not already rounded by the resolved graph is rounded with
      ``sig`` (6 significant digits), so the same inputs give the same bytes.

Functions: prov_record, coating_records, graph_meta, env_meta, link_pairs, scene_record,
validation_record.

Satisfies: spec 5.10 (data of the view), 5.14 (findings and tables in the viewer).
"""

from collections.abc import Sequence

import numpy as np

from ..inputs.derive import item_mass_kg, part_g_w_per_k
from ..inputs.env_schema import AttitudeKind, Environment, EnvNodeKind, SkyCap
from ..inputs.graph_schema import ConductorDef, FixedFinish, Graph, Material, Provenance, Surface
from ..inputs.study_schema import Study
from ..inputs.validate import ValidationReport
from ..inputs.validate_tables import ProvenanceRow
from ..resolve.build import BuildResult
from ..resolve.exchange import Exchange, Life, gebhart_full, surface_optics
from ..resolve.resolved import JsonValue, resolved_dict, sig
from ..types import Finding, FloatArray, k_to_c
from .validation_md import count_by_severity, unique_findings

PAIRS_PER_LINK: int = 3
LIVES: tuple[str, ...] = ("bol", "eol")

type JsonObj = dict[str, JsonValue]


def _opt(value: float | None) -> JsonValue:
    """Rounded float or None. Inputs: value (float | None). Outputs: JsonValue."""
    return None if value is None else sig(value)


def prov_record(prov: Provenance) -> JsonObj:
    """Provenance as JSON; absent fields are left out.

    Inputs: prov (Provenance). Outputs: dict with any of ``tag``, ``src``, ``note``.
    """
    out: JsonObj = {}
    if prov.tag is not None:
        out["tag"] = prov.tag
    if prov.src is not None:
        out["src"] = prov.src
    if prov.note is not None:
        out["note"] = prov.note
    return out


def coating_records(study: Study | None, report: ValidationReport) -> list[JsonValue]:
    """The coatings in study order.

    Inputs: study (Study | None); report (ValidationReport): its O4 rows are used when
    there is no study. Outputs: list of {id, label, color, absorptance {bol, eol},
    emittance, min_temp_c}; ``color`` is None without the study.
    """
    out: list[JsonValue] = []
    if study is not None:
        for c in study.coatings:
            min_c = None if c.min_temp_k is None else k_to_c(c.min_temp_k)
            out.append(
                {
                    "id": c.id,
                    "label": c.label,
                    "color": c.color,
                    "absorptance": {"bol": _opt(c.absorptance_bol), "eol": _opt(c.absorptance_eol)},
                    "emittance": sig(c.emittance),
                    "min_temp_c": _opt(min_c),
                }
            )
        return out
    for r in report.coatings:
        out.append(
            {
                "id": r.id,
                "label": r.label,
                "color": None,
                "absorptance": {"bol": _opt(r.absorptance_bol), "eol": _opt(r.absorptance_eol)},
                "emittance": sig(r.emittance),
                "min_temp_c": _opt(r.min_temp_c),
            }
        )
    return out


def _finishes(finishes: dict[str, FixedFinish]) -> JsonObj:
    """Fixed finishes as JSON. Inputs: finishes. Outputs: dict id -> record."""
    out: JsonObj = {}
    for fid, f in finishes.items():
        rec: JsonObj = {"absorptance": sig(f.absorptance), "emittance": sig(f.emittance)}
        rec.update(prov_record(f.prov))
        out[fid] = rec
    return out


def _surfaces(surfaces: Sequence[Surface]) -> JsonObj:
    """Surface provenance and holes as written. Inputs: surfaces. Outputs: dict id -> record."""
    out: JsonObj = {}
    for s in surfaces:
        rec: JsonObj = {"masked_by": list(s.masked_by)}
        rec.update(prov_record(s.prov))
        out[s.id] = rec
    return out


def _conductor(cond: ConductorDef, materials: dict[str, Material]) -> JsonObj:
    """Parts of a conductor as written, with each part's conductance.

    Inputs: cond (ConductorDef); materials. Outputs: dict; a part whose conductance cannot
    be derived (unknown material) has ``g_w_per_k`` None.
    """
    parts: list[JsonValue] = []
    for p in cond.parts:
        try:
            g: float | None = part_g_w_per_k(p, materials)
        except ValueError, KeyError:
            g = None
        rec: JsonObj = {"what": p.what, "material": p.material, "g_w_per_k": _opt(g)}
        rec["section_m"] = None if p.section_m is None else [sig(v) for v in p.section_m]
        rec["length_m"] = _opt(p.length_m)
        rec["count"] = p.count
        rec.update(prov_record(p.prov))
        parts.append(rec)
    out: JsonObj = {"parts": parts}
    out.update(prov_record(cond.prov))
    if cond.switch is not None:
        out["switch_prov"] = prov_record(cond.switch.prov)
    return out


def graph_meta(graph: Graph) -> JsonObj:
    """What the viewer needs from the graph file beyond the resolved graph.

    Inputs: graph (Graph). Outputs: dict with ``nodes`` (label, group, view_xy, mass items
    with mass and provenance, limits and power provenance), ``conductors`` (parts),
    ``surfaces`` (holes, provenance), ``finishes``, ``mount``.
    Notes: a mass item whose mass cannot be derived has ``mass_kg`` None.
    """
    nodes: JsonObj = {}
    for n in graph.nodes:
        mass: list[JsonValue] = []
        for item in n.mass:
            try:
                kg: float | None = item_mass_kg(item, graph.materials)
            except ValueError, KeyError:
                kg = None
            rec: JsonObj = {"what": item.what, "material": item.material, "mass_kg": _opt(kg)}
            rec["size_m"] = None if item.size_m is None else [sig(v) for v in item.size_m]
            rec.update(prov_record(item.prov))
            mass.append(rec)
        power = [prov_record(row.prov) for row in graph.power if row.node == n.id]
        nodes[n.id] = {
            "label": n.label,
            "group": n.group,
            "view_xy": None if n.view_xy is None else list(n.view_xy),
            "mass": mass,
            "limits_prov": None if n.limits is None else prov_record(n.limits.prov),
            "power_prov": power[0] if power else None,
            "prov": prov_record(n.prov),
        }
    surfaces = _surfaces([s for n in graph.nodes for s in n.surfaces])
    mount: JsonValue = None
    if graph.mount is not None:
        mount = {"node": graph.mount.node}
    return {
        "nodes": nodes,
        "conductors": {c.id: _conductor(c, graph.materials) for c in graph.conductors},
        "surfaces": surfaces,
        "finishes": _finishes(graph.finishes),
        "mount": mount,
    }


def _sky(env: Environment) -> list[JsonValue]:
    """Sky regions as written. Inputs: env. Outputs: list of records."""
    out: list[JsonValue] = []
    for r in env.sky:
        rec: JsonObj = {"id": r.id, "node": r.node}
        if isinstance(r.region, SkyCap):
            rec["shape"] = "cap"
            rec["toward"] = [sig(v) for v in r.region.toward.vector]
            rec["half_angle_deg"] = sig(r.region.half_angle_deg)
        else:
            rec["shape"] = "patch"
            rec["az_deg"] = [sig(v) for v in r.region.az_deg]
            rec["el_deg"] = [sig(v) for v in r.region.el_deg]
        rec.update(prov_record(r.prov))
        out.append(rec)
    return out


def env_meta(env: Environment, materials: dict[str, Material]) -> JsonObj:
    """What the viewer needs from an environment file beyond the resolved graph.

    Inputs: env (Environment); materials (of the graph, for bar parts of environment
    conductors). Outputs: dict with ``description``, ``attitude`` (``station`` | ``free``),
    ``nodes``, ``conductors``, ``surfaces``, ``finishes``, ``sky``, ``mount``.
    """
    nodes: JsonObj = {}
    for e in env.nodes:
        nodes[e.id] = {
            "label": e.label,
            "kind": "boundary" if e.kind is EnvNodeKind.BOUNDARY else "diffusion",
            "view_xy": None if e.view_xy is None else list(e.view_xy),
            "temp_prov": None if e.temp is None else prov_record(e.temp.prov),
            "prov": prov_record(e.prov),
        }
    mount: JsonValue = None
    if env.mount is not None:
        mount = {"to": env.mount.to, "g_w_per_k": sig(env.mount.g_w_per_k)}
        mount.update(prov_record(env.mount.prov))
    return {
        "description": env.description,
        "attitude": "free" if env.attitude.kind is AttitudeKind.FREE else "station",
        "nodes": nodes,
        "conductors": {c.id: _conductor(c, materials) for c in env.conductors},
        "surfaces": _surfaces([s for n in env.nodes for s in n.surfaces]),
        "finishes": _finishes(env.finishes),
        "sky": _sky(env),
        "mount": mount,
    }


def link_pairs(ex: Exchange, emittance: FloatArray) -> JsonObj:
    """Surface pairs that contribute most to each infrared node link.

    Inputs: ex (Exchange); emittance (FloatArray, (S,)) of every real surface.
    Outputs: dict link id (``rad:<a>:<b>``) -> list of ``[surface, surface or sink,
    ea_m2]``, largest first, at most ``PAIRS_PER_LINK``; ties by name.
    Notes: same terms as ``exchange.ir_links``: ``(g_ij + g_ji) / 2`` between real
    surfaces of different nodes and ``g_i,sink`` to a sink, ``g = eps A B``.
    """
    eps = np.asarray(emittance, dtype=np.float64)  # np.ndarray[float64, (S,)]
    n_s = len(ex.ids)
    g = (eps * ex.areas_m2)[:, None] * gebhart_full(ex, eps)  # np.ndarray[float64, (S, S+K)]
    terms: dict[str, list[tuple[float, str, str]]] = {}

    def add(na: str, nb: str, sa: str, sb: str, value: float) -> None:
        """Record one term. Inputs: node and surface names, value. Outputs: None."""
        if na == nb or value <= 0.0:
            return
        lo, hi = sorted((na, nb))
        first, second = (sa, sb) if na == lo else (sb, sa)
        terms.setdefault(f"rad:{lo}:{hi}", []).append((value, first, second))

    for i in range(n_s):
        for j in range(i + 1, n_s):
            add(ex.nodes[i], ex.nodes[j], ex.ids[i], ex.ids[j], 0.5 * float(g[i, j] + g[j, i]))
        for k, sink in enumerate(ex.sinks):
            add(ex.nodes[i], sink, ex.ids[i], sink, float(g[i, n_s + k]))
    out: JsonObj = {}
    for name in sorted(terms):
        best = sorted(terms[name], key=lambda t: (-t[0], t[1], t[2]))[:PAIRS_PER_LINK]
        out[name] = [[a, b, sig(v)] for v, a, b in best]
    return out


def scene_record(
    environment: str,
    result: BuildResult,
    fixed: dict[str, FixedFinish] | None,
    study: Study | None,
) -> JsonObj:
    """One scene: an environment and pose with its resolved graph and link pairs.

    Inputs: environment (str); result (BuildResult); fixed (dict[str, FixedFinish] |
    None): graph and environment finishes merged; study (Study | None).
    Outputs: dict with ``environment``, ``pose``, ``resolved``, ``pairs`` (empty without
    ``fixed`` and ``study``).
    """
    r = result.resolved
    pairs: JsonObj = {}
    if fixed is not None and study is not None:
        finishes = [None if s.finish == "swept" else s.finish for s in r.surfaces]
        for coating in study.coatings:
            _, eps = surface_optics(finishes, fixed, coating, Life.BOL)
            pairs[coating.id] = link_pairs(result.exchange, eps)
    return {
        "environment": environment,
        "pose": r.pose,
        "resolved": resolved_dict(r),
        "pairs": pairs,
    }


def validation_record(report: ValidationReport, findings: Sequence[Finding]) -> JsonObj:
    """Findings and the tables of rules O1, O4 and P1 for the Validation tab.

    Inputs: report (ValidationReport); findings (Sequence[Finding]): every finding in
    raised order (duplicates are removed here).
    Outputs: dict with ``counts``, ``fixed_finishes``, ``coatings``, ``findings``,
    ``provenance``.
    """
    unique = unique_findings(findings)
    counts = count_by_severity(unique)
    prov = report.provenance

    def prov_rows(rows: Sequence[ProvenanceRow]) -> list[JsonValue]:
        """Provenance rows as JSON. Inputs: rows. Outputs: list."""
        return [{"obj": r.obj, "tag": r.tag, "src": r.src, "note": r.note} for r in rows]

    return {
        "counts": {s.value: n for s, n in counts.items()},
        "fixed_finishes": [
            {
                "surface": r.surface,
                "node": r.node,
                "finish": r.finish,
                "area_m2": sig(r.area_m2),
                "share": sig(r.share),
            }
            for r in report.fixed_finishes
        ],
        "coatings": [
            {
                "id": r.id,
                "label": r.label,
                "absorptance_bol": _opt(r.absorptance_bol),
                "absorptance_eol": _opt(r.absorptance_eol),
                "emittance": sig(r.emittance),
                "min_temp_c": _opt(r.min_temp_c),
                "note": r.note,
            }
            for r in report.coatings
        ],
        "findings": [
            {"rule": f.rule, "severity": f.severity.value, "obj": f.obj, "message": f.message}
            for f in unique
        ],
        "provenance": {
            "counts": dict(prov.counts),
            "waits_for_aegis": prov_rows(prov.waits_for_aegis),
            "assumed_open": prov_rows(prov.assumed_open),
        },
    }
