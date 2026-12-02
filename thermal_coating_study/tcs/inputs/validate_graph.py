"""Static rules on one graph file: S3 to S7, T1, T2, T4, M1 to M3, O3.

Non-obvious behaviour:
    - Node, surface, conductor and footprint ids share one namespace (S3). The footprint
      id must be ``mount_footprint`` (environments refer to it by that name); no other
      id may use it.
    - ``masked_by`` of a payload surface names another payload surface (S4).
    - Limits order (S5): ``cold_survival <= cold_operating < hot_operating <=
      hot_survival`` over the limits present; a cold limit must be below any hot one.
    - S7 compares the series conductance (or ``g_on`` of a switch) with 100 W/K and
      reports two conductors between the same unordered pair of nodes.
    - M3 only checks nodes that have rectangular surfaces: a node without surfaces
      (an internal part) cannot be compared and T4 already reports it.
    - Conductances are derived only when every part is usable, so a broken reference is
      reported once (S4), not again as a crash.

Satisfies: spec 5.14 rules S3-S7, T1, T2, T4, M1-M3, O3 for graph files.
"""

from collections.abc import Sequence

from ..types import Finding
from .derive import aligned_spans_m, conductor_g_w_per_k, mode_power_w, node_mass_kg
from .graph_schema import TAGS, ConductorDef, Finish, Graph, Limits, Material
from .shape_schema import AlignedRect, TiltedRect
from .validate_common import FOOTPRINT_ID, OFF_MODE, Out, check_id, check_unique, graph_prov

G_LIMIT_W_PER_K = 100.0
SHARE_TOLERANCE = 0.01
SIZE_TOLERANCE = 1e-3


def check_finishes(out: Out, finishes: dict[str, Finish]) -> None:
    """S3 ids and S5 ranges of a finish table (graph or environment).

    Inputs: out (Out); finishes (dict[str, Finish]). Outputs: None.
    Notes: both absorptances and the emittance must be in [0, 1]; ``min_temp_c`` above
    -273.15 C. Equal absorptances (the number form) are reported once, on
    ``absorptance``.
    """
    for fid, finish in finishes.items():
        path = f"finishes.{fid}"
        check_id(out, path, fid, "finish id")
        values = [("emittance", finish.emittance)]
        if finish.absorptance_bol == finish.absorptance_eol:
            values.insert(0, ("absorptance", finish.absorptance_bol))
        else:
            values[:0] = [
                ("absorptance.bol", finish.absorptance_bol),
                ("absorptance.eol", finish.absorptance_eol),
            ]
        for name, value in values:
            if not 0.0 <= value <= 1.0:
                out.add("S5", f"{path}.{name}", f"{name} {value} must be in [0, 1].")
        if finish.min_temp_k is not None and finish.min_temp_k <= 0.0:
            out.add("S5", f"{path}.min_temp_c", "min_temp_c must be above -273.15 C.")


def check_tags(out: Out, records: Sequence[tuple[str, str | None, bool]]) -> None:
    """Rule S6 over (path, tag, required) triples. Outputs: None."""
    allowed = ", ".join(sorted(TAGS))
    for path, tag, required in records:
        if tag is None:
            if required:
                out.add("S6", path, f"the record has no 'tag'; add one of {allowed}.")
        elif tag not in TAGS:
            out.add("S6", f"{path}.tag", f"tag '{tag}' is not valid; use one of {allowed}.")


def conductor_usable(cond: ConductorDef, materials: dict[str, Material]) -> bool:
    """True if every bar part names a material with a conductivity. Outputs: bool."""
    for part in cond.parts:
        if part.g_w_per_k is None:
            material = materials.get(part.material or "")
            if material is None or material.k_w_per_m_k is None:
                return False
    return True


def check_conductors(
    out: Out, conds: Sequence[ConductorDef], nodes: set[str], materials: dict[str, Material]
) -> None:
    """S4, S5 and S7 of a conductor list (graph or environment).

    Inputs: out; conds; nodes (set[str]): valid end nodes; materials (may be empty).
    Outputs: None.
    """
    pairs: set[frozenset[str]] = set()
    for cond in conds:
        path = f"conductors[{cond.id}]"
        for end, node in (("a", cond.a), ("b", cond.b)):
            if node not in nodes:
                out.add("S4", f"{path}.{end}", f"node '{node}' does not exist; correct the name.")
        if cond.a == cond.b:
            out.add("S4", path, "'a' and 'b' are the same node; connect two different nodes.")
        pair = frozenset((cond.a, cond.b))
        if pair in pairs:
            out.add("S7", path, f"a second conductor joins {cond.a} and {cond.b}; merge them.")
        pairs.add(pair)
        for i, part in enumerate(cond.parts):
            ppath = f"{path}.parts[{i}]"
            if part.count < 1:
                out.add("S5", f"{ppath}.count", "count must be 1 or more.")
            values = [("g_w_per_k", part.g_w_per_k), ("length_m", part.length_m)]
            if part.section_m is not None:
                values += [("section_m", min(part.section_m))]
            for name, value in values:
                if value is not None and value <= 0.0:
                    out.add("S5", f"{ppath}.{name}", f"{name} must be above 0.")
            if part.g_w_per_k is None:
                material = materials.get(part.material or "")
                if material is None:
                    out.add(
                        "S4",
                        f"{ppath}.material",
                        f"material '{part.material}' is not "
                        "defined; add it to 'materials' or correct the name.",
                    )
                elif material.k_w_per_m_k is None:
                    out.add(
                        "S4",
                        f"{ppath}.material",
                        f"material '{part.material}' has no "
                        "k_w_per_m_k; add it or give the part a g_w_per_k.",
                    )
        if cond.switch is not None:
            sw = cond.switch
            spath = f"{path}.switch"
            if sw.g_on_w_per_k <= 0.0 or sw.g_off_w_per_k < 0.0:
                out.add("S5", spath, "g_on_w_per_k must be above 0 and g_off_w_per_k 0 or more.")
            if sw.off_below_k > sw.on_above_k or min(sw.off_below_k, sw.on_above_k) <= 0.0:
                out.add(
                    "S5",
                    spath,
                    "off_below_c must not be above on_above_c (and both "
                    "above -273.15 C); swap or correct them.",
                )
            if sw.q_max_w is not None and sw.q_max_w <= 0.0:
                out.add("S5", f"{spath}.q_max_w", "q_max_w must be above 0, or null.")
            if sw.g_on_w_per_k > G_LIMIT_W_PER_K:
                out.add("S7", spath, f"g_on {sw.g_on_w_per_k} W/K is above 100 W/K; check units.")
        elif conductor_usable(cond, materials) and cond.parts:
            g = conductor_g_w_per_k(cond, materials) or 0.0
            if g > G_LIMIT_W_PER_K:
                out.add("S7", path, f"conductance {g:.6g} W/K is above 100 W/K; check units.")


def _check_limits(out: Out, path: str, limits: Limits) -> None:
    """S5 of a limits record. Inputs: out; path; limits. Outputs: None."""
    named = [
        ("cold_survival_c", limits.cold_survival_k, True),
        ("cold_operating_c", limits.cold_operating_k, True),
        ("hot_operating_c", limits.hot_operating_k, False),
        ("hot_survival_c", limits.hot_survival_k, False),
    ]
    present = [(name, value, cold) for name, value, cold in named if value is not None]
    for name, value, _cold in present:
        if value <= 0.0:
            out.add("S5", f"{path}.{name}", f"{name} must be above -273.15 C.")
    for i, (name_a, value_a, cold_a) in enumerate(present):
        for name_b, value_b, cold_b in present[i + 1 :]:
            strict = cold_a and not cold_b
            if value_a > value_b or (strict and value_a == value_b):
                out.add("S5", path, f"{name_a} must be below {name_b}; correct the order.")
    if limits.max_rate_k_per_s is not None and limits.max_rate_k_per_s <= 0.0:
        out.add("S5", f"{path}.max_rate_c_per_min", "max_rate_c_per_min must be above 0.")


def _check_m3(out: Out, graph: Graph) -> None:
    """Rule M3. Inputs: out; graph. Outputs: None."""
    for node in graph.nodes:
        faces: list[tuple[float, float]] = []
        for surface in node.surfaces:
            shape = surface.shape
            if isinstance(shape, AlignedRect):
                spans = sorted(aligned_spans_m(shape.x_m, shape.y_m, shape.z_m))
                if len(spans) == 2:
                    faces.append((spans[1], spans[0]))
            elif isinstance(shape, TiltedRect):
                u = sum(c * c for c in shape.edge_u_m) ** 0.5
                v = sum(c * c for c in shape.edge_v_m) ** 0.5
                faces.append((max(u, v), min(u, v)))
        if not faces:
            continue
        for i, item in enumerate(node.mass):
            if item.size_m is None:
                continue
            dims = sorted(item.size_m, reverse=True)
            if not any(
                abs(a - dims[0]) <= SIZE_TOLERANCE * dims[0]
                and abs(b - dims[1]) <= SIZE_TOLERANCE * dims[1]
                for a, b in faces
            ):
                out.add(
                    "M3",
                    f"nodes[{node.id}].mass[{i}].size_m",
                    f"the two largest sizes "
                    f"{dims[0]} x {dims[1]} m match no surface of '{node.id}'; resize the "
                    "surfaces or the mass item.",
                )


def _check_totals(out: Out, graph: Graph) -> None:
    """Rules M1 and M2. Inputs: out; graph. Outputs: None."""
    if graph.totals is None:
        return
    usable = all(
        item.mass_kg is not None
        or (
            graph.materials.get(item.material) is not None
            and graph.materials[item.material].rho_kg_per_m3 is not None
        )
        for node in graph.nodes
        for item in node.mass
    )
    stated = graph.totals.mass_kg
    if stated is not None and usable:
        total = sum(node_mass_kg(node, graph.materials) for node in graph.nodes)
        if abs(total - stated) > SHARE_TOLERANCE * abs(stated):
            out.add(
                "M1",
                "totals.mass_kg",
                f"the masses sum to {total:.4f} kg, not "
                f"{stated} kg; correct a mass item or the total.",
            )
    power = mode_power_w(graph)
    for mode, stated_w in graph.totals.power_w.items():
        if mode not in power:
            out.add("S4", f"totals.power_w.{mode}", f"mode '{mode}' is in no power row.")
        elif abs(power[mode] - stated_w) > SHARE_TOLERANCE * abs(stated_w):
            out.add(
                "M2",
                f"totals.power_w.{mode}",
                f"power rows sum to {power[mode]:.4f} W "
                f"in mode '{mode}', not {stated_w} W; correct a row or the total.",
            )


def validate_graph(graph: Graph) -> list[Finding]:
    """Static rules on one graph (no environment, no study).

    Inputs: graph (Graph). Outputs: list[Finding] of rules S3-S7, T1, T2, T4, M1-M3, O3.
    Notes: S1, S2, S8 and S9 come from the loader; P2 from ``validate_tables``.
    """
    out = Out(graph.source)
    node_ids = {node.id for node in graph.nodes}
    surface_ids = {s.id for node in graph.nodes for s in node.surfaces}
    space: list[tuple[str, str]] = []
    for mid, material in graph.materials.items():
        check_id(out, f"materials.{mid}", mid, "material id")
        values = [
            ("cp_j_per_kg_k", material.cp_j_per_kg_k),
            ("k_w_per_m_k", material.k_w_per_m_k),
            ("rho_kg_per_m3", material.rho_kg_per_m3),
        ]
        for name, value in values:
            if value is not None and value <= 0.0:
                out.add("S5", f"materials.{mid}.{name}", f"{name} must be above 0.")
    check_finishes(out, graph.finishes)
    groups = {node.group for node in graph.nodes if node.group is not None}
    for pid, pose in graph.poses.items():
        check_id(out, f"poses.{pid}", pid, "pose id")
        for move in pose.moves:
            if move.group not in groups:
                out.add("S4", f"poses.{pid}", f"group '{move.group}' is no node's group.")
    for row in graph.power:
        path = f"power[{row.node}]"
        if row.node not in node_ids:
            out.add("S4", f"{path}.node", f"node '{row.node}' does not exist; correct the name.")
        for mode, watts in row.w.items():
            if mode == OFF_MODE:
                out.add("S3", f"{path}.w.off", "mode 'off' is reserved (no power); remove it.")
            else:
                check_id(out, f"{path}.w.{mode}", mode, "mode name")
            if watts < 0.0:
                out.add("S5", f"{path}.w.{mode}", "power must be 0 W or more.")
    mount_node = None
    if graph.mount is not None:
        mount_node = graph.mount.node
        if mount_node not in node_ids:
            out.add("S4", "mount.node", f"node '{mount_node}' does not exist; correct it.")
        footprint = graph.mount.footprint
        if footprint is not None:
            if footprint.id != FOOTPRINT_ID:
                out.add("S3", "mount.footprint.id", f"the footprint id must be '{FOOTPRINT_ID}'.")
            space.append((footprint.id, "mount.footprint"))
    connected = {cond.a for cond in graph.conductors} | {cond.b for cond in graph.conductors}
    for node in graph.nodes:
        base = f"nodes[{node.id}]"
        check_id(out, base, node.id, "node id")
        space.append((node.id, base))
        if not node.mass:
            out.add("T2", base, "the node has no mass items; add at least one.")
        for i, item in enumerate(node.mass):
            ipath = f"{base}.mass[{i}]"
            item_material = graph.materials.get(item.material)
            if item_material is None:
                out.add(
                    "S4",
                    f"{ipath}.material",
                    f"material '{item.material}' is not defined; "
                    "add it to 'materials' or correct the name.",
                )
            elif item.size_m is not None and item_material.rho_kg_per_m3 is None:
                out.add(
                    "S4",
                    f"{ipath}.material",
                    f"material '{item.material}' has no rho_kg_per_m3; add it or give mass_kg.",
                )
            sizes = [item.mass_kg] if item.mass_kg is not None else list(item.size_m or ())
            if any(value <= 0.0 for value in sizes):
                out.add("S5", ipath, "mass_kg and every size_m value must be above 0.")
        if node.limits is not None:
            _check_limits(out, f"{base}.limits", node.limits)
        for surface in node.surfaces:
            spath = f"{base}.surfaces[{surface.id}]"
            check_id(out, spath, surface.id, "surface id")
            space.append((surface.id, spath))
            if surface.finish not in graph.finishes:
                out.add(
                    "S4",
                    f"{spath}.finish",
                    f"finish '{surface.finish}' is not in 'finishes'; add it or correct the name.",
                )
            for hole in surface.masked_by:
                if hole == surface.id or hole not in surface_ids:
                    out.add(
                        "S4",
                        f"{spath}.masked_by",
                        f"'{hole}' is not another payload surface; correct the name.",
                    )
        is_linked = node.id in connected or node.id == mount_node
        if not is_linked and not node.surfaces:
            out.add(
                "T1", base, "the node has no conductor and no surface; connect it or remove it."
            )
        elif not node.surfaces:
            out.add("T4", base, "the node has no surface; it exchanges heat by conduction only.")
        elif not is_linked:
            out.add("T4", base, "the node is tied to the rest by radiation only.")
    for cond in graph.conductors:
        check_id(out, f"conductors[{cond.id}]", cond.id, "conductor id")
        space.append((cond.id, f"conductors[{cond.id}]"))
    check_unique(out, space, "id")
    check_conductors(out, graph.conductors, node_ids, graph.materials)
    _check_totals(out, graph)
    _check_m3(out, graph)
    used = {s.finish for node in graph.nodes for s in node.surfaces}
    for fid in graph.finishes:
        if fid not in used:
            out.add("O3", f"finishes.{fid}", f"finish '{fid}' is used by no surface.")
    check_tags(out, [(r.path, r.prov.tag, r.required) for r in graph_prov(graph)])
    return out.findings
