"""The interactive view ``runs/<graph>/view.html`` and the page renderer that the heat-flow
page reuses (spec 5.10, 6).

One self-contained HTML file: the template ``view_template.html`` (plain HTML, CSS,
inline SVG, dependency-free JavaScript) with the page data (``html_view_data``) embedded
as JSON in a ``<script type="application/json">`` element. No network access of any kind.

Entry points:
    - ``write_view_html(run_dir, results, report)``: a reduced page without the loaded
      inputs: no grid cells (automatic grid), no mass items, no conductor parts, no
      finish values and no surface pairs of the links; only the findings of ``report``
      and of ``results``.
    - ``write_view_html_full(run_dir, results, report, inputs, findings)``: the complete
      page; ``check`` calls this one with its ``Inputs`` and every finding.
    - ``write_view_page(path, data)`` / ``render_view_html(data)``: any page from data
      built by ``view_data``; the heat-flow step adds ``flows_block(...)`` as ``flows``.

``flows`` layout (heat-flow page; absent on ``view.html``)::

    {"environment": str, "pose": str, "life": "bol" | "eol" | null, "case": str,
     "flux": str,
     "temps_c": {<node id>: [mean, min, max]},
     "rows": [[kind, id, a, b, mean_w, min_w, max_w], ...]}

``kind`` is the flow-table word (``conductor``, ``radiation``, ``power``, ``env_solar``,
``env_albedo``, ``env_earth_ir``, ``surface_net_to_space``); ``a``/``b`` as in the flow
table (positive from ``a`` to ``b``; a load has only ``a``, the node it enters; for the
per-surface kinds ``id`` is the surface). ``life`` is null for a case without one (a
bound). The page then fixes environment, pose and life to the block's values.

Non-obvious behaviour:
    - Output is deterministic: no time stamp, fixed key order, floats rounded upstream,
      ``\\n`` line ends, UTF-8 (ASCII in practice: the JSON is written with
      ``ensure_ascii``). ``</`` in the JSON is written ``<\\/`` so a text cannot end the
      script element.

Functions: view_data, flows_block, render_view_html, write_view_page, write_view_html,
write_view_html_full.

Satisfies: spec 5.4 (page reuse), 5.10, 6 (``view.html`` without a finish selector).
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..inputs.graph_schema import Finish
from ..inputs.load import Inputs
from ..inputs.validate import ValidationReport
from ..resolve.build import BuildResult, finish_table
from ..resolve.resolved import JsonValue, sig
from ..types import Finding
from .flow_rows import FlowRow, flow_kind_word
from .html_view_data import (
    LIVES,
    JsonObj,
    env_meta,
    graph_meta,
    scene_record,
    validation_record,
)

SCHEMA = "tcs-view/2"
TEMPLATE: Path = Path(__file__).with_name("view_template.html")
PLACEHOLDER = "/*__VIEW_DATA__*/"


def view_data(
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs | None,
    findings: Sequence[Finding] | None,
    title: str,
) -> JsonObj:
    """The page data (see ``html_view_data`` for the keys).

    Inputs: results (Sequence[(environment name, BuildResult)]): one per environment and
    pose, in the order ``check`` resolved them; report (ValidationReport); inputs
    (Inputs | None): the loaded files, None for the reduced page; findings
    (Sequence[Finding] | None): every finding of the command, None to use the report's
    plus those of ``results``; title (str): graph name.
    Outputs: dict (JSON values), without ``flows``.
    """
    graph = inputs.graph if inputs is not None else None
    envs = {e.name: e for e in inputs.environments} if inputs is not None else {}
    materials = graph.materials if graph is not None else {}
    scenes: list[JsonValue] = []
    for name, result in results:
        table: dict[str, Finish] | None = None
        if graph is not None and name in envs:
            table = finish_table(graph, envs[name])
        scenes.append(scene_record(name, result, table))
    if findings is None:
        findings = [*report.findings, *(f for _, r in results for f in r.findings)]
    meta_envs: JsonObj = {name: env_meta(e, materials) for name, e in envs.items()}
    return {
        "schema": SCHEMA,
        "title": title,
        "lives": list(LIVES),
        "meta": {
            "graph": None if graph is None else graph_meta(graph),
            "environments": meta_envs,
        },
        "scenes": scenes,
        "validation": validation_record(report, findings),
    }


def flows_block(
    scene: tuple[str, str, str | None],
    case_flux: tuple[str, str],
    rows: Sequence[FlowRow],
    temps_c: Mapping[str, tuple[float, float, float]],
) -> JsonObj:
    """The ``flows`` block of a heat-flow page (layout in the module docstring).

    Inputs: scene (environment, pose, life or None); case_flux (case id, flux set id);
    rows (Sequence[FlowRow]): the flow table in resolved-graph order; temps_c (node ->
    (mean, min, max) deg C; the three are equal for a steady point).
    Outputs: dict.
    """
    environment, pose, life = scene
    case, flux = case_flux
    return {
        "environment": environment,
        "pose": pose,
        "life": life,
        "case": case,
        "flux": flux,
        "temps_c": {n: [sig(v) for v in t] for n, t in temps_c.items()},
        "rows": [
            [flow_kind_word(r.kind), r.id, r.a, r.b, sig(r.mean_w), sig(r.min_w), sig(r.max_w)]
            for r in rows
        ],
    }


def render_view_html(data: JsonObj) -> str:
    """The page text: the template with the data embedded.

    Inputs: data (dict of JSON values, from ``view_data``, optionally with ``flows``).
    Outputs: str with ``\\n`` line ends.
    Notes: raises ValueError if the data holds NaN or infinity, or the template has no
    placeholder.
    """
    template = TEMPLATE.read_text(encoding="utf-8").replace("\r\n", "\n")
    if PLACEHOLDER not in template:
        raise ValueError(f"{TEMPLATE.name}: placeholder {PLACEHOLDER} missing; restore it")
    text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return template.replace(PLACEHOLDER, text.replace("</", "<\\/"))


def write_view_page(path: Path, data: JsonObj) -> Path:
    """Write a page (UTF-8, ``\\n``), creating folders.

    Inputs: path (Path); data (JsonObj). Outputs: Path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_view_html(data), encoding="utf-8", newline="\n")
    return path


def _title(run_dir: Path, results: Sequence[tuple[str, BuildResult]]) -> str:
    """Graph name from the results, else the run folder name. Outputs: str."""
    return results[0][1].resolved.graph.name if results else run_dir.name


def write_view_html(
    run_dir: Path, results: Sequence[tuple[str, BuildResult]], report: ValidationReport
) -> Path:
    """Write ``run_dir/view.html`` from what the ``check`` hook passes (reduced page).

    Inputs: run_dir (Path): ``runs/<graph>``; results (Sequence[(environment name,
    BuildResult)]); report (ValidationReport). Outputs: Path of the page.
    Notes: see the module docstring for what is missing without the inputs.
    """
    data = view_data(results, report, None, None, _title(run_dir, results))
    return write_view_page(run_dir / "view.html", data)


def write_view_html_full(
    run_dir: Path,
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs,
    findings: Sequence[Finding],
) -> Path:
    """Write ``run_dir/view.html`` with everything spec 5.10 lists.

    Inputs: run_dir (Path); results (Sequence[(environment name, BuildResult)]); report
    (ValidationReport); inputs (Inputs): the loaded graph, environments and study;
    findings (Sequence[Finding]): every finding of the command in raised order.
    Outputs: Path of the page.
    """
    data = view_data(results, report, inputs, findings, _title(run_dir, results))
    return write_view_page(run_dir / "view.html", data)
