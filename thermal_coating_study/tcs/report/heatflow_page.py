"""Heat-flow page and flow table of one case and flux set:
``cases/<case id>/heatflow.html`` + ``flows.csv`` (an ``orbit`` case) or
``heatflow_<flux>.html`` + ``flows_<flux>.csv`` (a bound case) (spec 5.4, 6).

A heat-flow page is the view page (``html_view``) of the (environment, pose) of the case
with a ``flows`` block: the flow rows and the node temperatures of one solved case and
flux set. ``run`` writes the pages of the cases with ``"heatflow": true``; the
``heatflow`` command writes those of one case on demand.

Non-obvious behaviour:
    - ``PageSource.base`` builds the view data of one environment (the costly part); the
      caller keeps one base per environment and ``write_flow_files`` copies it per page.
      The base holds that environment's scenes, its ``meta`` entry and every finding
      given (the Validation tab of the page).
    - A page keeps only the scene of the case's pose. If no scene has that pose, every
      scene of the environment is kept.
    - ``life`` of the block is ``bol`` / ``eol`` for an ``orbit`` case and null for a bound
      (a hot bound takes each node's load at its own life).
    - Same inputs give the same bytes (no time stamp; ``flows_block`` rounds to 6
      significant digits).

Classes: FlowPage, PageSource. Functions: page_base, heatflow_data, write_flow_files.

Satisfies: spec 5.4 (``heatflow`` page in the case folder), 6 (``flows.csv``,
``heatflow*.html``).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..inputs.load import Inputs
from ..inputs.validate import ValidationReport
from ..resolve.build import BuildResult
from ..resolve.resolved import JsonValue
from ..types import Finding
from .flow_rows import FlowRow
from .html_view import flows_block, view_data, write_view_page
from .html_view_data import JsonObj
from .tables import flows_path, heatflow_page_path, write_flows


@dataclass(frozen=True, slots=True)
class FlowPage:
    """The flows of one case and flux set, ready for a page.

    Inputs (fields): case (str): case id; flux (str): flux set id (shown on the page);
        file_flux (str | None): the flux id in the file names, None for an ``orbit`` case
        (``flows.csv``, ``heatflow.html``); scene (tuple[str, str, str | None]):
        environment, pose, life word (``bol`` / ``eol``) or None for a bound; rows
        (tuple[FlowRow, ...]); temps_c (Mapping[str, tuple[float, float, float]]): node
        -> (mean, min, max) deg C.
    """

    case: str
    flux: str
    file_flux: str | None
    scene: tuple[str, str, str | None]
    rows: tuple[FlowRow, ...]
    temps_c: Mapping[str, tuple[float, float, float]]


def page_base(
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs,
    findings: Sequence[Finding],
    environment: str,
) -> JsonObj:
    """View data of one environment, without ``flows``.

    Inputs: results (Sequence[(environment name, BuildResult)]): every resolved scene of
        the command (other environments are dropped here); report (ValidationReport);
        inputs (Inputs); findings (Sequence[Finding]): every finding of the command;
        environment (str). Outputs: dict (JSON values).
    """
    mine = [(name, r) for name, r in results if name == environment]
    envs = tuple(e for e in inputs.environments if e.name == environment)
    title = inputs.graph.name if inputs.graph is not None else environment
    return view_data(mine, report, replace(inputs, environments=envs), findings, title)


@dataclass(frozen=True, slots=True, eq=False)
class PageSource:
    """What the pages of a command are built from.

    Inputs (fields): results (tuple[(environment name, BuildResult), ...]): the resolved
        scenes (``GeometryRun.results``); report (ValidationReport); inputs (Inputs);
        findings (tuple[Finding, ...]): every finding of the command.
    """

    results: tuple[tuple[str, BuildResult], ...]
    report: ValidationReport
    inputs: Inputs
    findings: tuple[Finding, ...]

    def base(self, environment: str) -> JsonObj:
        """View data of one environment (``page_base``).

        Inputs: environment (str). Outputs: dict (JSON values).
        """
        return page_base(self.results, self.report, self.inputs, self.findings, environment)


def _scene_pose(scene: JsonValue) -> str | None:
    """Pose of a scene record. Inputs: scene (JsonValue). Outputs: str | None."""
    if isinstance(scene, dict):
        pose = scene.get("pose")
        return pose if isinstance(pose, str) else None
    return None


def heatflow_data(base: JsonObj, page: FlowPage) -> JsonObj:
    """Page data: the base with the scene of the case's pose and the ``flows`` block.

    Inputs: base (JsonObj): from ``page_base``; page (FlowPage).
    Outputs: dict (a shallow copy; ``base`` is unchanged).
    """
    data = dict(base)
    pose = page.scene[1]
    scenes = base.get("scenes")
    if isinstance(scenes, list):
        kept = [s for s in scenes if _scene_pose(s) == pose]
        data["scenes"] = kept if kept else list(scenes)
    data["flows"] = flows_block(page.scene, (page.case, page.flux), page.rows, page.temps_c)
    return data


def write_flow_files(case_folder: Path, base: JsonObj, page: FlowPage) -> list[Path]:
    """Write the flow table and the heat-flow page of one case and flux set.

    Inputs: case_folder (Path): ``<run>/cases/<case id>`` (created); base (JsonObj): the
        view data of the case's environment; page (FlowPage).
    Outputs: list[Path]: the table, then the page.
    """
    table = flows_path(case_folder, page.file_flux)
    table.parent.mkdir(parents=True, exist_ok=True)
    write_flows(table, page.rows)
    html = write_view_page(
        heatflow_page_path(case_folder, page.file_flux), heatflow_data(base, page)
    )
    return [table, html]
