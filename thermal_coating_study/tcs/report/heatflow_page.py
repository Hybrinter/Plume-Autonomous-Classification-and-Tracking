"""Heat-flow pages ``<run>/<environment>/<life>/heatflow/<case>__<point>.html`` (spec 5.10,
5.11 (d), 5.12).

A heat-flow page is the viewer page (``html_view``) with a ``flows`` block: the flow rows
and node temperatures of every coating solved at one point. ``run`` writes one page per
``heatflow`` entry and coating life; the ``heatflow`` command writes one on demand.

Non-obvious behaviour:
    - ``page_base`` builds the viewer data once per environment (the link pairs per
      coating are the costly part) and ``write_heatflow_page`` copies it per page. The
      base holds only that environment: its scenes, its ``meta`` entry and every finding
      of the command (the Validation tab is the same as on ``view.html``).
    - Each page keeps only the scene of the point's pose (the page fixes environment,
      pose and life to the ``flows`` block), which keeps a page at roughly the size of
      one scene of ``view.html``. If no scene has that pose, every scene of the
      environment is kept.
    - The ``env_*`` rows hold the power each surface absorbs (its own incident load and
      the reflections it receives); the page sums them per node into the Q label, so P,
      Q and the arrows into a diffusion node balance.
    - Same inputs give the same bytes (no time stamp; ``flows_block`` rounds to 6
      significant digits).

Classes: FlowPoint, LifeFlows. Functions: heatflow_page_path, page_base, heatflow_data,
write_heatflow_page, write_run_pages.

Satisfies: spec 5.10 (heat-flow map), 5.11 (d), 5.12 (``heatflow/*.html``).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..inputs.load import Inputs
from ..inputs.validate import ValidationReport
from ..resolve.build import BuildResult
from ..resolve.resolved import JsonValue
from ..types import Finding
from .html_view import flows_block, view_data, write_view_page
from .html_view_data import JsonObj
from .table_rows import FlowRow

HEATFLOW_DIR = "heatflow"


@dataclass(frozen=True, slots=True)
class FlowPoint:
    """Flows of one point of a case, every coating solved there.

    Inputs: case (str); point (str): point name (R23); pose (str); rows
        (tuple[FlowRow, ...]): coating (study order), then resolved-graph order; temps_c
        (dict[str, dict[str, tuple[float, float, float]]]): coating -> node -> (mean, min,
        max) deg C.
    """

    case: str
    point: str
    pose: str
    rows: tuple[FlowRow, ...]
    temps_c: dict[str, dict[str, tuple[float, float, float]]]


def heatflow_page_path(life_path: Path, case: str, point: str) -> Path:
    """``<life>/heatflow/<case>__<point>.html``.

    Inputs: life_path (Path): ``<run>/<environment>/<life>``; case, point (str).
    Outputs: Path.
    """
    return life_path / HEATFLOW_DIR / f"{case}__{point}.html"


def page_base(
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs,
    findings: Sequence[Finding],
    environment: str,
) -> JsonObj:
    """Viewer data of one environment, without ``flows``.

    Inputs: results (Sequence[(environment name, BuildResult)]): every resolved scene of
        the command (other environments are dropped here); report (ValidationReport);
        inputs (Inputs); findings (Sequence[Finding]): every finding of the command;
        environment (str). Outputs: dict (JSON values).
    """
    mine = [(name, r) for name, r in results if name == environment]
    envs = tuple(e for e in inputs.environments if e.name == environment)
    title = inputs.graph.name if inputs.graph is not None else environment
    return view_data(mine, report, replace(inputs, environments=envs), findings, title)


def _scene_pose(scene: JsonValue) -> str | None:
    """Pose of a scene record. Inputs: scene (JsonValue). Outputs: str | None."""
    if isinstance(scene, dict):
        pose = scene.get("pose")
        return pose if isinstance(pose, str) else None
    return None


def heatflow_data(base: JsonObj, environment: str, life: str, fp: FlowPoint) -> JsonObj:
    """Page data of one point: the base with the point's scene and the ``flows`` block.

    Inputs: base (JsonObj): from ``page_base``; environment (str); life (str): ``bol`` or
        ``eol``; fp (FlowPoint). Outputs: dict (a shallow copy; ``base`` is unchanged).
    """
    data = dict(base)
    scenes = base.get("scenes")
    if isinstance(scenes, list):
        kept = [s for s in scenes if _scene_pose(s) == fp.pose]
        data["scenes"] = kept if kept else list(scenes)
    data["flows"] = flows_block(
        (environment, fp.pose, life), (fp.case, fp.point), fp.rows, fp.temps_c
    )
    return data


def write_heatflow_page(
    life_path: Path, base: JsonObj, environment: str, life: str, fp: FlowPoint
) -> Path:
    """Write the heat-flow page of one point.

    Inputs: life_path (Path): ``<run>/<environment>/<life>``; base (JsonObj); environment
        (str); life (str); fp (FlowPoint). Outputs: Path written.
    """
    path = heatflow_page_path(life_path, fp.case, fp.point)
    return write_view_page(path, heatflow_data(base, environment, life, fp))


@dataclass(frozen=True, slots=True)
class LifeFlows:
    """The heat-flow points of one environment and coating life.

    Inputs: environment (str); life (str): ``bol`` or ``eol``; life_path (Path):
        ``<run>/<environment>/<life>``; points (tuple[FlowPoint, ...]).
    """

    environment: str
    life: str
    life_path: Path
    points: tuple[FlowPoint, ...]


def write_run_pages(
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs,
    findings: Sequence[Finding],
    lives: Sequence[LifeFlows],
) -> list[Path]:
    """Write the heat-flow pages of a run (one ``page_base`` per environment).

    Inputs: results, report, inputs, findings: as for ``page_base``; lives
        (Sequence[LifeFlows]). Outputs: list[Path] of the pages written.
    """
    bases: dict[str, JsonObj] = {}
    out: list[Path] = []
    for lf in lives:
        if not lf.points:
            continue
        if lf.environment not in bases:
            bases[lf.environment] = page_base(results, report, inputs, findings, lf.environment)
        base = bases[lf.environment]
        for fp in lf.points:
            out.append(write_heatflow_page(lf.life_path, base, lf.environment, lf.life, fp))
    return out
