"""Static rules on one environment file: S3 to S7, T1, T4, K1 to K3, O2, O3.

Non-obvious behaviour:
    - Node, surface, conductor and sky-region ids share one namespace (S3); case ids and
      bar ids are unique among themselves.
    - ``masked_by`` of a near surface names another near surface or ``mount_footprint``
      (whether the graph has a footprint is checked on the combination).
    - Cases (S4): ``at``, ``bars`` and ``heatflow`` name cases of this file; ``at``
      chains must not loop; every case must state or inherit (through ``at``) a pose,
      a flux set, a schedule and, in a ``station`` environment, an attitude.
    - K3 estimates the overlap of two regions with a Fibonacci set of directions
      (``K3_DIRECTIONS``); the share is of the full sphere, the region listed first
      owns the overlap. Directions use station axes: azimuth from +x toward +y,
      elevation positive toward -z.

Satisfies: spec 5.14 rules S3-S7, T1, T4, K1-K3, O2, O3 for environment files.
"""

import math

import numpy as np

from ..types import Finding
from .env_schema import (
    AttitudeKind,
    Case,
    CaseKind,
    Environment,
    EnvNodeKind,
    PointWhere,
    SkyCap,
    SkyPatch,
    SkyShape,
    StartKind,
)
from .validate_common import FOOTPRINT_ID, Out, check_id, check_unique, env_prov
from .validate_graph import G_LIMIT_W_PER_K, check_conductors, check_finishes, check_tags

K3_DIRECTIONS = 20000
K3_SHARE = 0.01
ORIENTATIONS = 24


def directions(count: int) -> np.ndarray:
    """Fibonacci sphere of unit directions (equal solid angle each).

    Inputs: count (int). Outputs: np.ndarray[float64, (count, 3)].
    """
    i = np.arange(count, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / count  # np.ndarray[float64, (count,)]
    r = np.sqrt(1.0 - z * z)
    phi = math.pi * (3.0 - math.sqrt(5.0)) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def inside(region: SkyShape, dirs: np.ndarray) -> np.ndarray:
    """Which directions lie in a region.

    Inputs: region (SkyShape); dirs (np.ndarray[float64, (N, 3)]) in station axes.
    Outputs: np.ndarray[bool, (N,)].
    """
    if isinstance(region, SkyCap):
        toward = np.asarray(region.toward.vector, dtype=np.float64)
        norm = float(np.linalg.norm(toward))
        if norm == 0.0:
            return np.zeros(len(dirs), dtype=bool)
        cos_half = math.cos(math.radians(region.half_angle_deg))
        result: np.ndarray = dirs @ (toward / norm) >= cos_half
        return result
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))  # np.ndarray[float64, (N,)]
    el = np.degrees(np.arcsin(np.clip(-dirs[:, 2], -1.0, 1.0)))
    lo, hi = region.az_deg
    in_az = np.mod(az - lo, 360.0) <= (hi - lo)
    in_el = (el >= region.el_deg[0]) & (el <= region.el_deg[1])
    combined: np.ndarray = in_az & in_el
    return combined


def _check_region_shape(out: Out, path: str, region: SkyShape) -> None:
    """Rule K1. Inputs: out; path; region. Outputs: None."""
    if isinstance(region, SkyCap):
        if not 0.0 < region.half_angle_deg <= 180.0:
            out.add("K1", f"{path}.half_angle_deg", "half_angle_deg must be in (0, 180].")
        if all(c == 0.0 for c in region.toward.vector):
            out.add("K1", f"{path}.toward", "toward must be a direction, not a zero vector.")
    elif isinstance(region, SkyPatch):
        az_lo, az_hi = region.az_deg
        el_lo, el_hi = region.el_deg
        if not az_lo < az_hi <= az_lo + 360.0:
            out.add("K1", f"{path}.az_deg", "az_deg must be [lo, hi] with lo < hi <= lo + 360.")
        if not -90.0 <= el_lo < el_hi <= 90.0:
            out.add("K1", f"{path}.el_deg", "el_deg must be [lo, hi] with -90 <= lo < hi <= 90.")


def _check_where(out: Out, path: str, where: PointWhere) -> None:
    """S5 of a point named by value. Inputs: out; path; where. Outputs: None."""
    if where.beta_deg is not None and not -90.0 <= where.beta_deg <= 90.0:
        out.add("S5", f"{path}.beta_deg", "beta_deg must be in [-90, 90].")
    if where.duty is not None and not 0.0 <= where.duty <= 1.0:
        out.add("S5", f"{path}.duty", "duty must be in [0, 1].")
    if where.orientation is not None and not 0 <= where.orientation < ORIENTATIONS:
        out.add("S5", f"{path}.orientation", "orientation must be in 0 to 23.")


def _check_case_values(out: Out, path: str, case: Case, free: bool) -> None:
    """S5 of a case's own values. Inputs: out; path; case; free (bool). Outputs: None."""
    if any(not -90.0 <= b <= 90.0 for b in case.beta_deg):
        out.add("S5", f"{path}.beta_deg", "every beta_deg must be in [-90, 90].")
    if any(not 0.0 <= d <= 1.0 for d in case.duty):
        out.add("S5", f"{path}.duty", "every duty must be in [0, 1].")
    if any(not 0 <= o < ORIENTATIONS for o in case.orientations):
        out.add("S5", f"{path}.orientations", "every orientation must be in 0 to 23.")
    if case.orientations and not free:
        out.add("S5", f"{path}.orientations", "orientations apply only to a free environment.")
    if case.duration_s is not None and case.duration_s <= 0.0:
        out.add("S5", f"{path}.duration_h", "duration_h must be above 0.")
    if case.duration_orbits is not None and case.duration_orbits < 1:
        out.add("S5", f"{path}.duration_orbits", "duration_orbits must be 1 or more.")
    for name, value in (("uniform_c", case.start.uniform_k), ("default_c", case.start.default_k)):
        if value is not None and value <= 0.0:
            out.add("S5", f"{path}.start.{name}", f"{name} must be above -273.15 C.")
    for i, ref in enumerate(case.at):
        if ref.sel.where is not None:
            _check_where(out, f"{path}.at[{i}].where", ref.sel.where)
    for i, chart in enumerate(case.time_charts):
        if chart.where is not None:
            _check_where(out, f"{path}.time_charts[{i}]", chart.where)


def _check_cases(out: Out, env: Environment) -> None:
    """S3, S4 and S5 of cases, bars and heatflow. Inputs: out; env. Outputs: None."""
    by_id = {case.id: case for case in env.cases}
    free = env.attitude.kind is AttitudeKind.FREE
    check_unique(out, [(c.id, f"cases[{c.id}]") for c in env.cases], "case id")
    check_unique(out, [(b.id, f"bars[{b.id}]") for b in env.bars], "bar id")
    for case in env.cases:
        path = f"cases[{case.id}]"
        check_id(out, path, case.id, "case id")
        _check_case_values(out, path, case, free)
        for i, ref in enumerate(case.at):
            if ref.case not in by_id or ref.case == case.id:
                out.add(
                    "S4",
                    f"{path}.at[{i}].case",
                    f"'{ref.case}' is not another case of this file; correct the name.",
                )
        if (
            case.kind is CaseKind.TRANSIENT
            and case.start.kind is StartKind.END_OF_AT
            and not case.at
        ):
            out.add("S4", f"{path}.start", "start 'end_of_at' needs an 'at' point; add one.")
        chain: list[str] = []
        current: Case | None = case
        needs = {"pose": True, "flux": True, "schedule": True, "attitude": not free}
        while current is not None and current.id not in chain:
            chain.append(current.id)
            stated = {
                "pose": current.pose,
                "flux": current.flux,
                "schedule": current.schedule,
                "attitude": current.attitude,
            }
            for key, value in stated.items():
                if value is not None:
                    needs[key] = False
            current = by_id.get(current.at[0].case) if current.at else None
        if current is not None:
            out.add(
                "S4", f"{path}.at", f"the 'at' chain loops back to '{current.id}'; break the loop."
            )
        for key, missing in needs.items():
            if missing:
                out.add(
                    "S4",
                    path,
                    f"the case states no '{key}' and inherits none through 'at'; add it.",
                )
    for bar in env.bars:
        check_id(out, f"bars[{bar.id}]", bar.id, "bar id")
        for key, names in (("hot_cases", bar.hot_cases), ("cold_cases", bar.cold_cases)):
            for name in names:
                if name not in by_id:
                    out.add("S4", f"bars[{bar.id}].{key}", f"case '{name}' does not exist.")
    for i, ref in enumerate(env.heatflow):
        if ref.case not in by_id:
            out.add("S4", f"heatflow[{i}].case", f"case '{ref.case}' does not exist.")
        if ref.sel.where is not None:
            _check_where(out, f"heatflow[{i}].where", ref.sel.where)
    reference = env.reference_loads
    if reference is not None:
        if free and reference.attitude is not None:
            out.add(
                "S4",
                "reference_loads.attitude",
                "a free environment names an orientation number here, not a station attitude.",
            )
        if not free and reference.orientation is not None:
            out.add(
                "S4",
                "reference_loads.attitude",
                "a station environment names a station attitude here (XVV_POS, ...), not a number.",
            )
        if reference.orientation is not None and not 0 <= reference.orientation < ORIENTATIONS:
            out.add("S5", "reference_loads.attitude", "the orientation must be in 0 to 23.")
        if any(not -90.0 <= b <= 90.0 for b in reference.beta_deg):
            out.add("S5", "reference_loads.beta_deg", "every beta_deg must be in [-90, 90].")


def _check_sky(out: Out, env: Environment, kinds: dict[str, EnvNodeKind]) -> None:
    """K1, K2, K3 and the S4 of region nodes. Inputs: out; env; kinds. Outputs: None."""
    dirs = directions(K3_DIRECTIONS)
    masks = []
    for region in env.sky:
        path = f"sky[{region.id}]"
        if region.node not in kinds:
            out.add("S4", f"{path}.node", f"node '{region.node}' does not exist.")
        elif kinds[region.node] is not EnvNodeKind.BOUNDARY:
            out.add(
                "K2",
                f"{path}.node",
                f"node '{region.node}' is not a boundary node; tie the region to a boundary node.",
            )
        _check_region_shape(out, path, region.region)
        masks.append(inside(region.region, dirs))
    for j in range(len(env.sky)):
        for i in range(j):
            share = float(np.count_nonzero(masks[i] & masks[j])) / K3_DIRECTIONS
            if share > K3_SHARE:
                out.add(
                    "K3",
                    f"sky[{env.sky[j].id}]",
                    f"overlaps '{env.sky[i].id}' on "
                    f"{share:.3f} of the sphere; '{env.sky[i].id}' (listed first) owns "
                    "those directions.",
                )


def validate_env(env: Environment) -> list[Finding]:
    """Static rules on one environment (no graph, no study).

    Inputs: env (Environment).
    Outputs: list[Finding] of rules S3-S7, T1, T4, K1-K3, O2, O3.
    """
    out = Out(env.source)
    kinds = {node.id: node.kind for node in env.nodes}
    surface_ids = {s.id for node in env.nodes for s in node.surfaces}
    space: list[tuple[str, str]] = []
    check_finishes(out, env.finishes)
    if env.mount is not None:
        if env.mount.to not in kinds:
            out.add("S4", "mount.to", f"node '{env.mount.to}' does not exist; correct it.")
        if env.mount.g_w_per_k <= 0.0:
            out.add(
                "S5",
                "mount.g_w_per_k",
                "g_w_per_k must be above 0 (leave 'mount' out for an adiabatic mount).",
            )
        elif env.mount.g_w_per_k > G_LIMIT_W_PER_K:
            out.add("S7", "mount.g_w_per_k", "the mount conductance is above 100 W/K; check units.")
    linked = {c.a for c in env.conductors} | {c.b for c in env.conductors}
    linked |= {r.node for r in env.sky}
    if env.mount is not None:
        linked.add(env.mount.to)
    for node in env.nodes:
        base = f"nodes[{node.id}]"
        check_id(out, base, node.id, "node id")
        space.append((node.id, base))
        if node.temp is not None and any(t <= 0.0 for t in node.temp.temps_k.values()):
            out.add("S5", f"{base}.temp_c", "every temperature must be above -273.15 C.")
        if node.heat_capacity_j_per_k is not None and node.heat_capacity_j_per_k <= 0.0:
            out.add("S5", f"{base}.heat_capacity_j_per_k", "heat capacity must be above 0.")
        for surface in node.surfaces:
            spath = f"{base}.surfaces[{surface.id}]"
            check_id(out, spath, surface.id, "surface id")
            space.append((surface.id, spath))
            if surface.finish is None:
                out.add(
                    "O2",
                    spath,
                    "a near surface needs a 'finish' from this file's 'finishes'; add one.",
                )
            elif surface.finish not in env.finishes:
                out.add(
                    "S4",
                    f"{spath}.finish",
                    f"finish '{surface.finish}' is not in 'finishes'; add it or correct the name.",
                )
            for hole in surface.masked_by:
                if hole != FOOTPRINT_ID and (hole == surface.id or hole not in surface_ids):
                    out.add(
                        "S4",
                        f"{spath}.masked_by",
                        f"'{hole}' is not another near surface "
                        f"or '{FOOTPRINT_ID}'; correct the name.",
                    )
        if node.id not in linked and not node.surfaces:
            out.add(
                "T1",
                base,
                "the node has no conductor, no surface and no sky region; connect it or remove it.",
            )
        elif node.kind is EnvNodeKind.DIFFUSION and not node.surfaces:
            out.add("T4", base, "the node has no surface; it exchanges heat by conduction only.")
    for cond in env.conductors:
        check_id(out, f"conductors[{cond.id}]", cond.id, "conductor id")
        space.append((cond.id, f"conductors[{cond.id}]"))
    for region in env.sky:
        check_id(out, f"sky[{region.id}]", region.id, "sky region id")
        space.append((region.id, f"sky[{region.id}]"))
    check_unique(out, space, "id")
    check_conductors(out, env.conductors, set(kinds), {})
    _check_sky(out, env, kinds)
    _check_cases(out, env)
    used = {s.finish for node in env.nodes for s in node.surfaces}
    for fid in env.finishes:
        if fid not in used:
            out.add("O3", f"finishes.{fid}", f"finish '{fid}' is used by no surface.")
    check_tags(out, [(r.path, r.prov.tag, r.required) for r in env_prov(env)])
    return out.findings
