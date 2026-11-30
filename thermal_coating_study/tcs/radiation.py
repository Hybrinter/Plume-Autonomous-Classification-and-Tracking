"""Radiation exchange inside an enclosure of flat, diffuse, gray surfaces.

The module builds rectangular patches, computes surface-to-surface view factors by Monte
Carlo ray casting, turns them into Gebhart absorption factors, and condenses those into
node-to-node radiation links for the thermal network. All functions are pure: no I/O, no
global state. Random numbers come only from ``numpy.random.default_rng(seed)``.

Functions
---------
rect_patch
    One flat rectangle. Validates perpendicular, non-zero edges.
box_patches, box_patches_split
    The six outward-facing faces of an axis-aligned box. The split variant gives one face
    its own surface name (for example the lens fronts of the imaging assembly).
view_factors
    Monte Carlo view factors. Every patch is opaque from both sides, but only its front
    (emitting) side can receive: a ray whose first hit is the back side of a patch ends
    there and is counted as a miss. Where two patches are hit at the same distance
    (coincident back-to-back patches of a zero-thickness plate) the front-side hit wins,
    so the result does not depend on patch order. Rays that hit nothing or a back side
    are reported as the leak fraction; a leak above ``max_leak`` raises ValueError,
    otherwise the misses are removed by row normalization. An open enclosure must model
    its openings as surfaces (black, eps = 1) to be physical. Reciprocity is imposed
    afterwards by alternating symmetrization and row normalization; failure to converge
    raises ValueError.
gebhart
    Gebhart absorption factors from one dense linear solve.
radiation_links
    Node-to-node area factors from the symmetric part of ``eps_i A_i B_ij``. Surfaces that
    share a node are merged and self terms are dropped.
absorbed_fractions
    Where diffuse flux entering through one opening is finally absorbed.
parallel_rect_view_factor, perpendicular_rect_view_factor
    Closed-form references for checking the Monte Carlo result.
"""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from .types import FloatArray, Patch, RadLink, ViewFactors

IntArray = npt.NDArray[np.int64]

_PERP_TOL: float = 1e-9
_EDGE_SLACK: float = 1e-12
_T_MIN_REL: float = 1e-9
_CHUNK_RAYS: int = 1 << 15
_RECIP_TOL: float = 1e-9
_RECIP_MAX_ITER: int = 10000
_AXIS_LABELS: tuple[str, str, str] = ("x", "y", "z")


def _vec3(value: FloatArray, label: str) -> FloatArray:
    """Return a finite float64 copy of a 3-vector.

    Inputs: value (FloatArray), the vector; label (str), name used in error messages.
    Outputs: FloatArray, shape (3,).
    Notes: raises ValueError if the shape is not (3,) or any entry is not finite.
    """
    out = np.array(value, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (3,)]
    if out.shape != (3,) or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{label} must be a finite 3-vector")
    return out


def rect_patch(
    name: str, surface: str, origin: FloatArray, edge_u: FloatArray, edge_v: FloatArray
) -> Patch:
    """Build one flat one-sided rectangle.

    Inputs:
        name (str): unique patch label.
        surface (str): radiating surface the patch belongs to.
        origin (FloatArray, (3,)): one corner, body frame, m.
        edge_u, edge_v (FloatArray, (3,)): edge vectors from the corner, m.
    Outputs: Patch.
    Notes: the emitting side is the side of ``edge_u x edge_v``. Raises ValueError if an
    edge is zero or the edges are not perpendicular to a relative tolerance of 1e-9.
    """
    o = _vec3(origin, "origin")
    u = _vec3(edge_u, "edge_u")
    v = _vec3(edge_v, "edge_v")
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 0.0 or nv <= 0.0:
        raise ValueError(f"patch {name}: edges must be non-zero")
    if abs(float(np.dot(u, v))) > _PERP_TOL * nu * nv:
        raise ValueError(f"patch {name}: edges must be perpendicular")
    return Patch(name=name, surface=surface, origin=o, edge_u=u, edge_v=v)


def box_patches_split(
    surface: str,
    face_surface: str,
    face_axis: int,
    face_sign: int,
    center: FloatArray,
    size: FloatArray,
) -> tuple[Patch, ...]:
    """Build the six outward-facing faces of an axis-aligned box, one face renamed.

    Inputs:
        surface (str): surface name of five faces.
        face_surface (str): surface name of the face at ``face_axis`` / ``face_sign``.
        face_axis (int): 0, 1 or 2 for x, y or z.
        face_sign (int): +1 or -1, the side of that face.
        center (FloatArray, (3,)): box center, body frame, m.
        size (FloatArray, (3,)): full edge lengths along x, y, z, m, all positive.
    Outputs: tuple[Patch, ...], six patches in the order -x, +x, -y, +y, -z, +z.
    Notes: patch names are ``"<surface>:<sign><axis>"`` with the surface name of that
    face, for example ``"lens:+x"``. Every normal points out of the box, so a convex box
    has a zero self view factor.
    """
    c = _vec3(center, "center")
    s = _vec3(size, "size")
    if not bool(np.all(s > 0.0)):
        raise ValueError("box size must be positive")
    if face_axis not in (0, 1, 2) or face_sign not in (-1, 1):
        raise ValueError("face_axis must be 0, 1 or 2 and face_sign must be -1 or +1")
    half = 0.5 * s  # np.ndarray[float64, (3,)]
    basis = np.eye(3, dtype=np.float64)  # np.ndarray[float64, (3, 3)]
    out: list[Patch] = []
    for k in range(3):
        i = (k + 1) % 3
        j = (k + 2) % 3
        for sign in (-1, 1):
            vec_i = s[i] * basis[i]  # np.ndarray[float64, (3,)]
            vec_j = s[j] * basis[j]  # np.ndarray[float64, (3,)]
            origin = c + sign * half[k] * basis[k] - half[i] * basis[i] - half[j] * basis[j]
            edge_u, edge_v = (vec_i, vec_j) if sign > 0 else (vec_j, vec_i)
            surf = face_surface if (k == face_axis and sign == face_sign) else surface
            label = f"{surf}:{'+' if sign > 0 else '-'}{_AXIS_LABELS[k]}"
            out.append(rect_patch(label, surf, origin, edge_u, edge_v))
    return tuple(out)


def box_patches(surface: str, center: FloatArray, size: FloatArray) -> tuple[Patch, ...]:
    """Build the six outward-facing faces of an axis-aligned box as one surface.

    Inputs:
        surface (str): surface name of all six faces.
        center (FloatArray, (3,)): box center, body frame, m.
        size (FloatArray, (3,)): full edge lengths along x, y, z, m.
    Outputs: tuple[Patch, ...], six patches in the order -x, +x, -y, +y, -z, +z.
    Notes: same as ``box_patches_split`` with every face on ``surface``.
    """
    return box_patches_split(surface, surface, 0, 1, center, size)


def _allocate(n_rays: int, areas: FloatArray) -> IntArray:
    """Split a ray budget among patches in proportion to area.

    Inputs: n_rays (int), total rays; areas (FloatArray, (P,)), patch areas, m^2.
    Outputs: IntArray, shape (P,), rays per patch, summing to ``n_rays``.
    Notes: largest-remainder rounding; ties go to the earlier patch.
    """
    exact = n_rays * areas / float(np.sum(areas))  # np.ndarray[float64, (P,)]
    base: IntArray = np.floor(exact).astype(np.int64)  # np.ndarray[int64, (P,)]
    rest = n_rays - int(np.sum(base))
    order = np.argsort(-(exact - base), kind="stable")  # np.ndarray[int64, (P,)]
    base[order[:rest]] += 1
    return base


def _cast(
    points: FloatArray,
    dirs: FloatArray,
    emitter: int,
    geom: tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray],
    t_min: float,
) -> IntArray:
    """Find the first patch hit by each ray and the side it is struck on.

    Inputs:
        points (FloatArray, (M, 3)): ray starts, m.
        dirs (FloatArray, (M, 3)): unit ray directions.
        emitter (int): index of the emitting patch, excluded from the search.
        geom: per-patch arrays (origins (K, 3), edge_u (K, 3), edge_v (K, 3), unit
            normals (K, 3), |edge_u|^2 (K,), |edge_v|^2 (K,)).
        t_min (float): smallest accepted hit distance, m.
    Outputs: IntArray, shape (M,): index of the patch hit on its front side, -1 for a
    miss, or -2 when the nearest hit is the back side of a patch.
    Notes: a back-side hit (ray travelling along the patch normal) gets ``t_min`` added
    to its distance before the nearest hit is chosen, so of two coincident back-to-back
    patches the one struck on its front side always wins, independent of patch order and
    of round-off in the distances. A back-side hit that is still nearest blocks the ray
    (the patch is opaque) and is reported as -2. ``t_min`` also rejects hits at the start
    point on coplanar neighbours; edge coordinates get a 1e-12 slack so rays do not slip
    between patches that share an edge.
    """
    origins, eu, ev, normals, uu, vv = geom
    denom = dirs @ normals.T  # np.ndarray[float64, (M, K)]
    num = np.sum(origins * normals, axis=1)[None, :] - points @ normals.T  # (M, K)
    nonzero = denom != 0.0  # np.ndarray[bool, (M, K)]
    t = np.where(nonzero, num / np.where(nonzero, denom, 1.0), 0.0)  # (M, K)
    valid = nonzero & (t > t_min)  # np.ndarray[bool, (M, K)]
    su = (points @ eu.T - np.sum(origins * eu, axis=1)[None, :] + t * (dirs @ eu.T)) / uu
    sv = (points @ ev.T - np.sum(origins * ev, axis=1)[None, :] + t * (dirs @ ev.T)) / vv
    lo = -_EDGE_SLACK
    hi = 1.0 + _EDGE_SLACK
    valid &= (su >= lo) & (su <= hi) & (sv >= lo) & (sv <= hi)
    valid[:, emitter] = False
    back = denom > 0.0  # np.ndarray[bool, (M, K)]
    t_key = np.where(valid, t + np.where(back, t_min, 0.0), np.inf)  # (M, K)
    first = np.argmin(t_key, axis=1)  # np.ndarray[int64, (M,)]
    rows = np.arange(t_key.shape[0])  # np.ndarray[int64, (M,)]
    hit = np.isfinite(t_key[rows, first])  # np.ndarray[bool, (M,)]
    front = hit & ~back[rows, first]  # np.ndarray[bool, (M,)]
    out: IntArray = np.where(front, first, np.where(hit, -2, -1)).astype(np.int64)
    return out


def _impose_reciprocity(f: FloatArray, areas: FloatArray) -> FloatArray:
    """Make a view-factor matrix reciprocal with unit row sums.

    Inputs: f (FloatArray, (S, S)), raw row-normalized factors; areas (FloatArray, (S,)).
    Outputs: FloatArray, shape (S, S).
    Notes: alternates ``F_ij = (A_i F_ij + A_j F_ji) / (2 A_i)`` and row normalization
    until both hold to 1e-9 (reciprocity error relative to ``max(A_i, A_j)``). A closed
    enclosure converges; raises ValueError with both residuals if 10000 rounds do not
    reach the tolerance, which points to bad geometry (an unclosed enclosure or surfaces
    that see each other from one side only).
    """
    a_col = areas[:, None]  # np.ndarray[float64, (S, 1)]
    a_max = np.maximum(areas[:, None], areas[None, :])  # np.ndarray[float64, (S, S)]
    out: FloatArray = f.copy()  # np.ndarray[float64, (S, S)]
    recip_err = math.inf
    row_err = math.inf
    for _ in range(_RECIP_MAX_ITER):
        g = a_col * out  # np.ndarray[float64, (S, S)]
        out = (g + g.T) / (2.0 * a_col)
        out = out / np.sum(out, axis=1, keepdims=True)
        g = a_col * out
        recip_err = float(np.max(np.abs(g - g.T) / a_max))
        row_err = float(np.max(np.abs(np.sum(out, axis=1) - 1.0)))
        if recip_err <= _RECIP_TOL and row_err <= _RECIP_TOL:
            return out
    raise ValueError(
        f"view factors could not be made reciprocal with unit row sums after "
        f"{_RECIP_MAX_ITER} rounds (reciprocity error {recip_err:.3g}, row-sum error "
        f"{row_err:.3g}); check that the enclosure is closed and that no surface is seen "
        f"from one side only"
    )


def view_factors(
    patches: Sequence[Patch], n_rays: int, seed: int, max_leak: float = 0.01
) -> ViewFactors:
    """Compute surface-to-surface view factors by Monte Carlo ray casting.

    Inputs:
        patches (Sequence[Patch]): all patches of the enclosure, unique names.
        n_rays (int): rays emitted per surface, at least 1.
        seed (int): seed for ``numpy.random.default_rng``.
        max_leak (float): largest accepted leak fraction of any surface, 0 to 1. Default
            0.01; pass a larger value only for a deliberately open enclosure.
    Outputs: ViewFactors with surfaces in order of first appearance in ``patches``.
    Notes:
        - The rays of a surface are shared among its patches in proportion to area.
          Start points are uniform on the patch; directions are cosine-weighted about
          the emitting normal (diffuse emission).
        - The first patch hit ends the ray. A front-side hit is tallied to the surface
          of that patch, so a surface whose patches face each other gets a non-zero
          self factor; a flat or convex surface gets zero. A back-side hit is tallied
          as a miss, because the struck patch never emits toward that side and
          crediting it would break reciprocity. Of two patches hit at the same
          distance the front-side one wins (see ``_cast``). A back side that is
          really exposed must be modelled as its own patch facing the other way.
        - ``leak_fraction`` is the largest fraction of missed and back-side rays over
          the surfaces. Raises ValueError naming the worst surface if it exceeds
          ``max_leak``; otherwise misses are dropped by row normalization. Raises
          ValueError if every ray of some surface misses.
        - Reciprocity and unit row sums are then imposed together (see
          ``_impose_reciprocity``, which raises ValueError if they do not converge).
          The result is deterministic for a given seed.
    """
    if n_rays < 1:
        raise ValueError("n_rays must be at least 1")
    if not 0.0 <= max_leak <= 1.0:
        raise ValueError("max_leak must be between 0 and 1")
    if len(patches) == 0:
        raise ValueError("no patches")
    if len({p.name for p in patches}) != len(patches):
        raise ValueError("patch names must be unique")
    names: list[str] = []
    for p in patches:
        if p.surface not in names:
            names.append(p.surface)
    n_surf = len(names)
    surf_of = np.array([names.index(p.surface) for p in patches], dtype=np.int64)  # (K,)
    origins = np.array([p.origin for p in patches], dtype=np.float64)  # (K, 3)
    eu = np.array([p.edge_u for p in patches], dtype=np.float64)  # (K, 3)
    ev = np.array([p.edge_v for p in patches], dtype=np.float64)  # (K, 3)
    raw_n = np.cross(eu, ev)  # np.ndarray[float64, (K, 3)]
    patch_area = np.linalg.norm(raw_n, axis=1)  # np.ndarray[float64, (K,)]
    normals = raw_n / patch_area[:, None]  # np.ndarray[float64, (K, 3)]
    uu = np.sum(eu * eu, axis=1)  # np.ndarray[float64, (K,)]
    vv = np.sum(ev * ev, axis=1)  # np.ndarray[float64, (K,)]
    t1 = eu / np.sqrt(uu)[:, None]  # np.ndarray[float64, (K, 3)]
    t2 = ev / np.sqrt(vv)[:, None]  # np.ndarray[float64, (K, 3)]
    t_min = _T_MIN_REL * float(np.max(np.sqrt(uu + vv)))
    geom = (origins, eu, ev, normals, uu, vv)
    areas = np.zeros(n_surf, dtype=np.float64)  # np.ndarray[float64, (S,)]
    np.add.at(areas, surf_of, patch_area)

    rng = np.random.default_rng(seed)
    counts = np.zeros((n_surf, n_surf + 1), dtype=np.float64)  # (S, S + 1), last = miss
    back_hits = np.zeros(n_surf, dtype=np.float64)  # np.ndarray[float64, (S,)]
    for s in range(n_surf):
        members = np.flatnonzero(surf_of == s)  # np.ndarray[int64, (P,)]
        alloc = _allocate(n_rays, patch_area[members])  # np.ndarray[int64, (P,)]
        for k_raw, n_k_raw in zip(members, alloc, strict=True):
            k = int(k_raw)
            n_k = int(n_k_raw)
            for start in range(0, n_k, _CHUNK_RAYS):
                m = min(_CHUNK_RAYS, n_k - start)
                r = rng.random((m, 4))  # np.ndarray[float64, (M, 4)]
                points = origins[k] + r[:, 0:1] * eu[k] + r[:, 1:2] * ev[k]  # (M, 3)
                sin_t = np.sqrt(r[:, 2:3])  # np.ndarray[float64, (M, 1)]
                cos_t = np.sqrt(1.0 - r[:, 2:3])  # np.ndarray[float64, (M, 1)]
                phi = 2.0 * math.pi * r[:, 3:4]  # np.ndarray[float64, (M, 1)]
                dirs = (
                    sin_t * np.cos(phi) * t1[k] + sin_t * np.sin(phi) * t2[k] + cos_t * normals[k]
                )  # np.ndarray[float64, (M, 3)]
                hit = _cast(points, dirs, k, geom, t_min)  # np.ndarray[int64, (M,)]
                target = np.where(hit >= 0, surf_of[np.maximum(hit, 0)], n_surf)  # (M,)
                counts[s] += np.bincount(target, minlength=n_surf + 1)
                back_hits[s] += float(np.count_nonzero(hit == -2))
    hits = np.sum(counts[:, :n_surf], axis=1)  # np.ndarray[float64, (S,)]
    if bool(np.any(hits <= 0.0)):
        raise ValueError("every ray of some surface missed the enclosure")
    totals = np.sum(counts, axis=1)  # np.ndarray[float64, (S,)]
    leaks = counts[:, n_surf] / totals  # np.ndarray[float64, (S,)]
    worst = int(np.argmax(leaks))
    leak = float(leaks[worst])
    if leak > max_leak:
        raise ValueError(
            f"surface {names[worst]}: leak fraction {leak:.4f} exceeds max_leak {max_leak:g} "
            f"(back-side hits {back_hits[worst] / totals[worst]:.4f}); close the enclosure "
            f"with opening surfaces, leave out contact faces, and give thin plates "
            f"thickness or a patch for each side"
        )
    f = _impose_reciprocity(counts[:, :n_surf] / hits[:, None], areas)
    return ViewFactors(names=tuple(names), areas_m2=areas, f=f, leak_fraction=leak)


def gebhart(f: FloatArray, eps: FloatArray) -> FloatArray:
    """Compute Gebhart absorption factors of a diffuse gray enclosure.

    Inputs:
        f (FloatArray, (n, n)): view factors, rows summing to 1.
        eps (FloatArray, (n,)): emittance (or absorptivity) of each surface, 0 to 1.
    Outputs: FloatArray, shape (n, n). ``B[i, j]`` is the fraction of energy leaving
    surface i by emission that is finally absorbed by surface j.
    Notes: solves ``(I - F diag(1 - eps)) B = F diag(eps)``. Rows of B sum to 1 when the
    rows of F do. An opening is a black surface (eps = 1). The system is singular for a
    closed enclosure in which every surface has eps = 0.
    """
    f_arr = np.asarray(f, dtype=np.float64)  # np.ndarray[float64, (n, n)]
    e = np.asarray(eps, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (n,)]
    n = e.shape[0]
    if f_arr.shape != (n, n):
        raise ValueError("f must be square and match eps")
    if bool(np.any(e < 0.0)) or bool(np.any(e > 1.0)):
        raise ValueError("eps must be between 0 and 1")
    lhs = np.eye(n) - f_arr * (1.0 - e)[None, :]  # np.ndarray[float64, (n, n)]
    rhs = f_arr * e[None, :]  # np.ndarray[float64, (n, n)]
    out = np.asarray(np.linalg.solve(lhs, rhs), dtype=np.float64)  # (n, n)
    return out


def radiation_links(vf: ViewFactors, eps: FloatArray, nodes: Sequence[str]) -> tuple[RadLink, ...]:
    """Condense an enclosure into node-to-node radiation links.

    Inputs:
        vf (ViewFactors): enclosure view factors.
        eps (FloatArray, (S,)): infrared emittance of each surface.
        nodes (Sequence[str]): thermal node of each surface, in ``vf.names`` order.
    Outputs: tuple[RadLink, ...], one link per unordered pair of different nodes, sorted
    by link name ``"rad:<node_a>:<node_b>"`` with ``node_a < node_b``.
    Notes: ``area_factor_m2`` sums ``0.5 (eps_i A_i B_ij + eps_j A_j B_ji)`` over the
    surface pairs of the two nodes. Using the symmetric part means equal temperatures
    give exactly zero net flow. Pairs with a zero factor are kept so the link set depends
    only on the node list. Exchange between surfaces of one node is dropped.
    """
    e = np.asarray(eps, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (S,)]
    n_surf = len(vf.names)
    if e.shape[0] != n_surf or len(nodes) != n_surf:
        raise ValueError("eps and nodes must have one entry per surface")
    b = gebhart(vf.f, e)  # np.ndarray[float64, (S, S)]
    g = (e * vf.areas_m2)[:, None] * b  # np.ndarray[float64, (S, S)]
    sym = 0.5 * (g + g.T)  # np.ndarray[float64, (S, S)]
    node_names = sorted(set(nodes))
    member = np.zeros((n_surf, len(node_names)), dtype=np.float64)  # (S, N)
    for i, node in enumerate(nodes):
        member[i, node_names.index(node)] = 1.0
    g_nodes = member.T @ sym @ member  # np.ndarray[float64, (N, N)]
    links: list[RadLink] = []
    for a in range(len(node_names)):
        for c in range(a + 1, len(node_names)):
            links.append(
                RadLink(
                    name=f"rad:{node_names[a]}:{node_names[c]}",
                    node_a=node_names[a],
                    node_b=node_names[c],
                    area_factor_m2=float(g_nodes[a, c]),
                )
            )
    return tuple(links)


def absorbed_fractions(vf: ViewFactors, absorptivity: FloatArray, source: str) -> FloatArray:
    """Split diffuse flux entering through an opening among the absorbing surfaces.

    Inputs:
        vf (ViewFactors): enclosure view factors.
        absorptivity (FloatArray, (S,)): absorptivity of each surface for the band of
            the incoming flux (solar absorptance or infrared emittance). Openings are 1.
        source (str): surface name of the opening the flux enters through.
    Outputs: FloatArray, shape (S,), fraction absorbed by each surface; the entries of
    openings are the fractions that escape again. Sums to 1.
    Notes: equal to the Gebhart row of ``source`` computed with ``absorptivity``. The
    flux is treated as diffuse as it enters, as if emitted by the opening surface.
    """
    if source not in vf.names:
        raise ValueError(f"unknown surface: {source}")
    b = gebhart(vf.f, absorptivity)  # np.ndarray[float64, (S, S)]
    row: FloatArray = b[vf.names.index(source)].copy()
    return row


def parallel_rect_view_factor(width_m: float, height_m: float, gap_m: float) -> float:
    """View factor between two identical, directly opposed parallel rectangles.

    Inputs: width_m, height_m (float), rectangle edge lengths, m; gap_m (float),
        separation, m. All positive.
    Outputs: float, the view factor from one rectangle to the other.
    Notes: source Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass
    Transfer, Table 13.2 (aligned parallel rectangles); same as Howell catalog C-11.
    A unit cube gives 0.19982.
    """
    x = width_m / gap_m
    y = height_m / gap_m
    x2 = x * x
    y2 = y * y
    term = (
        0.5 * math.log((1.0 + x2) * (1.0 + y2) / (1.0 + x2 + y2))
        + x * math.sqrt(1.0 + y2) * math.atan(x / math.sqrt(1.0 + y2))
        + y * math.sqrt(1.0 + x2) * math.atan(y / math.sqrt(1.0 + x2))
        - x * math.atan(x)
        - y * math.atan(y)
    )
    return 2.0 / (math.pi * x * y) * term


def perpendicular_rect_view_factor(common_m: float, width_i_m: float, width_j_m: float) -> float:
    """View factor between two perpendicular rectangles that share a common edge.

    Inputs:
        common_m (float): length of the common edge, m.
        width_i_m (float): width of the emitting rectangle i, normal to the edge, m.
        width_j_m (float): width of the receiving rectangle j, normal to the edge, m.
    Outputs: float, the view factor from i to j.
    Notes: source Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass
    Transfer, Table 13.2 (perpendicular rectangles with a common edge), with
    ``H = width_j / common`` and ``W = width_i / common``; same as Howell catalog C-14.
    A unit cube gives 0.20004.
    """
    h = width_j_m / common_m
    w = width_i_m / common_m
    h2 = h * h
    w2 = w * w
    hw2 = h2 + w2
    log_arg = (
        (1.0 + w2)
        * (1.0 + h2)
        / (1.0 + hw2)
        * (w2 * (1.0 + hw2) / ((1.0 + w2) * hw2)) ** w2
        * (h2 * (1.0 + hw2) / ((1.0 + h2) * hw2)) ** h2
    )
    term = (
        w * math.atan(1.0 / w)
        + h * math.atan(1.0 / h)
        - math.sqrt(hw2) * math.atan(1.0 / math.sqrt(hw2))
        + 0.25 * math.log(log_arg)
    )
    return term / (math.pi * w)
