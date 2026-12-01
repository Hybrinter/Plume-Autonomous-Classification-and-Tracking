"""Rules on a graph run in one environment with the study: S3, S4 across files, and T3.

Non-obvious behaviour:
    - S3: node, surface, conductor, footprint and sky-region ids of the graph and of the
      environment form one namespace; a clash is reported on the environment file.
    - S4: case poses (graph), flux sets and schedules (study), ``reference_loads.flux``,
      one boundary temperature per flux set and no other key, ``mount_footprint`` holes
      need a graph footprint, an environment ``mount`` needs a graph ``mount``.
    - T3 is static: a node reaches a sink if it is a boundary node, has a surface (it
      radiates, at least to space), or is joined through conductors with positive
      conductance (a switch counts if ``g_on`` or ``g_off`` is positive) or through the
      mount to such a node. Each unreached diffusion node (payload or environment) is
      one ERROR.

Satisfies: spec 5.14 rules S3, S4, T3 on the combination.
"""

from collections import deque

from ..types import Finding
from .derive import conductor_g_w_per_k
from .env_schema import Environment, EnvNodeKind
from .graph_schema import ConductorDef, Graph, Material
from .study_schema import Study
from .validate_common import FOOTPRINT_ID, Out
from .validate_graph import conductor_usable


def _carries(cond: ConductorDef, materials: dict[str, Material]) -> bool:
    """True if a conductor carries heat. Inputs: cond; materials. Outputs: bool.

    Notes: a conductor whose parts cannot be evaluated counts as carrying (its fault is
    reported by S4, not again by T3).
    """
    if cond.switch is not None:
        return max(cond.switch.g_on_w_per_k, cond.switch.g_off_w_per_k) > 0.0
    if not cond.parts or not conductor_usable(cond, materials):
        return True
    return (conductor_g_w_per_k(cond, materials) or 0.0) > 0.0


def _graph_ids(graph: Graph) -> set[str]:
    """Ids of the graph's shared namespace. Inputs: graph. Outputs: set[str]."""
    ids = {node.id for node in graph.nodes}
    ids |= {s.id for node in graph.nodes for s in node.surfaces}
    ids |= {cond.id for cond in graph.conductors}
    if graph.mount is not None and graph.mount.footprint is not None:
        ids.add(graph.mount.footprint.id)
    return ids


def _check_t3(out_graph: Out, out_env: Out, graph: Graph, env: Environment) -> None:
    """Rule T3. Inputs: two collectors; graph; env. Outputs: None."""
    neighbours: dict[str, set[str]] = {}

    def link(a: str, b: str) -> None:
        """Add an undirected edge. Inputs: a, b (str). Outputs: None."""
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)

    for cond in graph.conductors:
        if _carries(cond, graph.materials):
            link(cond.a, cond.b)
    for cond in env.conductors:
        if _carries(cond, {}):
            link(cond.a, cond.b)
    if env.mount is not None and graph.mount is not None and env.mount.g_w_per_k > 0.0:
        link(graph.mount.node, env.mount.to)
    reached = {node.id for node in graph.nodes if node.surfaces}
    reached |= {n.id for n in env.nodes if n.surfaces or n.kind is EnvNodeKind.BOUNDARY}
    queue = deque(reached)
    while queue:
        for other in neighbours.get(queue.popleft(), set()):
            if other not in reached:
                reached.add(other)
                queue.append(other)
    message = (
        f"in environment '{env.name}' the node reaches no boundary node and no radiating "
        "surface; add a conductor or a surface."
    )
    for node in graph.nodes:
        if node.id not in reached:
            out_graph.add("T3", f"nodes[{node.id}]", message)
    for env_node in env.nodes:
        if env_node.kind is EnvNodeKind.DIFFUSION and env_node.id not in reached:
            out_env.add("T3", f"nodes[{env_node.id}]", message)


def _check_cases(out: Out, graph: Graph, env: Environment, study: Study) -> None:
    """S4 of case references into the graph and the study. Outputs: None."""
    for case in env.cases:
        path = f"cases[{case.id}]"
        if case.pose is not None and case.pose not in graph.poses:
            out.add("S4", f"{path}.pose", f"pose '{case.pose}' is not in '{graph.source}'.")
        if case.flux is not None and case.flux not in study.flux_sets:
            out.add("S4", f"{path}.flux", f"flux set '{case.flux}' is not in '{study.source}'.")
        if case.schedule is not None and case.schedule not in study.schedules:
            out.add(
                "S4", f"{path}.schedule", f"schedule '{case.schedule}' is not in '{study.source}'."
            )
    reference = env.reference_loads
    if reference is not None and reference.flux not in study.flux_sets:
        out.add(
            "S4", "reference_loads.flux", f"flux set '{reference.flux}' is not in '{study.source}'."
        )
    for node in env.nodes:
        if node.temp is None:
            continue
        for flux in study.flux_sets:
            if flux not in node.temp.temps_k:
                out.add(
                    "S4",
                    f"nodes[{node.id}].temp_c",
                    f"no temperature for flux set '{flux}'; add it.",
                )
        for key in node.temp.temps_k:
            if key not in study.flux_sets:
                out.add(
                    "S4",
                    f"nodes[{node.id}].temp_c.{key}",
                    f"'{key}' is not a flux set of '{study.source}'; correct it.",
                )


def validate_combination(graph: Graph, env: Environment, study: Study) -> list[Finding]:
    """Rules across a graph, one environment and the study.

    Inputs: graph (Graph); env (Environment); study (Study).
    Outputs: list[Finding] of rules S3, S4 and T3.
    """
    out_graph = Out(graph.source)
    out = Out(env.source)
    graph_ids = _graph_ids(graph)
    env_entries = [(n.id, f"nodes[{n.id}]") for n in env.nodes]
    env_entries += [
        (s.id, f"nodes[{n.id}].surfaces[{s.id}]") for n in env.nodes for s in n.surfaces
    ]
    env_entries += [(c.id, f"conductors[{c.id}]") for c in env.conductors]
    env_entries += [(r.id, f"sky[{r.id}]") for r in env.sky]
    for value, path in env_entries:
        if value in graph_ids:
            out.add("S3", path, f"id '{value}' is also used in '{graph.source}'; rename one.")
    has_footprint = graph.mount is not None and graph.mount.footprint is not None
    for node in env.nodes:
        for surface in node.surfaces:
            if FOOTPRINT_ID in surface.masked_by and not has_footprint:
                out.add(
                    "S4",
                    f"nodes[{node.id}].surfaces[{surface.id}].masked_by",
                    f"'{graph.source}' has no mount footprint; add 'mount.footprint' "
                    "to the graph or remove the hole.",
                )
    if env.mount is not None and graph.mount is None:
        out.add("S4", "mount", f"'{graph.source}' has no 'mount' node to bolt down; add one.")
    _check_cases(out, graph, env, study)
    _check_t3(out_graph, out, graph, env)
    return out_graph.findings + out.findings
