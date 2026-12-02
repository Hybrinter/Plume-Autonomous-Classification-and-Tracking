"""Static rules on one environment file: S3 to S7, T1, T4, K1 to K3, O3.

Non-obvious behaviour:
    - Node, surface, conductor and sky-region ids share one namespace (S3).
    - ``masked_by`` of a near surface names another near surface or ``mount_footprint``
      (whether the graph has a footprint is checked on the combination).
    - ``temp_c`` of a boundary node has exactly the keys ``high`` and ``low`` (S4).
    - ``poses``, when written, is not empty and names no pose twice (S5); whether each
      is a pose of the graph is checked on the combination.
    - A near surface without ``finish`` is an S2 ERROR of the loader; here S4 checks
      that the finish is in this file's ``finishes``.
    - K3 estimates the overlap of two regions with a Fibonacci set of directions
      (``K3_DIRECTIONS``); the share is of the full sphere, the region listed first
      owns the overlap. Directions use station axes: azimuth from +x toward +y,
      elevation positive toward -z.

Functions: directions, inside, validate_env.

Satisfies: spec 5.1, 5.14 rules S3-S7, T1, T4, K1-K3, O3 for environment files.
"""

import math

import numpy as np

from ..types import Finding, Side
from .env_schema import AttitudeKind, Environment, EnvNode, EnvNodeKind, SkyCap, SkyPatch, SkyShape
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


def _check_reference(out: Out, env: Environment) -> None:
    """S4 and S5 of ``reference_loads``. Inputs: out; env. Outputs: None."""
    free = env.attitude.kind is AttitudeKind.FREE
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


def _check_poses(out: Out, env: Environment) -> None:
    """S5 of ``poses``: not empty, no pose twice. Inputs: out; env. Outputs: None."""
    if env.poses is None:
        return
    if not env.poses:
        out.add("S5", "poses", "poses is empty; name at least one pose or leave the key out.")
    seen: set[str] = set()
    for pose in env.poses:
        if pose in seen:
            out.add("S5", "poses", f"pose '{pose}' is named twice; name each pose once.")
        seen.add(pose)


def _check_temps(out: Out, base: str, node: EnvNode) -> None:
    """S4 and S5 of ``temp_c`` of a boundary node. Inputs: out; base; node. Outputs: None.

    Notes: both sides must be present and no other key; every value above 0 K.
    """
    if node.temp is None:
        return
    if any(t <= 0.0 for t in node.temp.temps_k.values()):
        out.add("S5", f"{base}.temp_c", "every temperature must be above -273.15 C.")
    for side in Side:
        if side not in node.temp.temps_k:
            word = side.value.lower()
            out.add("S4", f"{base}.temp_c", f"no temperature for side '{word}'; add it.")
    for key in node.temp.other_keys:
        out.add(
            "S4",
            f"{base}.temp_c.{key}",
            f"'{key}' is not a side; temp_c has exactly the keys 'high' and 'low'.",
        )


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
    Outputs: list[Finding] of rules S3-S7, T1, T4, K1-K3, O3.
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
        _check_temps(out, base, node)
        if node.heat_capacity_j_per_k is not None and node.heat_capacity_j_per_k <= 0.0:
            out.add("S5", f"{base}.heat_capacity_j_per_k", "heat capacity must be above 0.")
        for surface in node.surfaces:
            spath = f"{base}.surfaces[{surface.id}]"
            check_id(out, spath, surface.id, "surface id")
            space.append((surface.id, spath))
            if surface.finish not in env.finishes:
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
    _check_reference(out, env)
    _check_poses(out, env)
    used = {s.finish for node in env.nodes for s in node.surfaces}
    for fid in env.finishes:
        if fid not in used:
            out.add("O3", f"finishes.{fid}", f"finish '{fid}' is used by no surface.")
    check_tags(out, [(r.path, r.prov.tag, r.required) for r in env_prov(env)])
    return out.findings
