"""Packed scene and candidate lists for the compiled ray kernels.

Classes
-------
PackedScene
    The surfaces and holes of a ``Scene`` as a few contiguous float64, int64 and bool
    arrays, one row per surface in surface order (not per kind), so that a compiled
    kernel reads them by surface index.

Functions
---------
pack_scene
    Builds a PackedScene from a Scene.
candidate_lists
    Per surface, the surfaces its rays can strike, in ascending index.

Non-obvious behaviour:
- Values computed by numpy, not by the kernel. The unit normals are those of
  ``build_scene`` (``rect_n``), and the per-surface dot products (``anchor . normal``,
  ``corner . u``, ``u . u``, ``center . center``, ...) are computed here with the same
  numpy expressions that ``raycast.py`` evaluates on every call, so the kernel reads
  bit-identical values instead of recomputing them in another order.
- Dot-product order. numpy evaluates ``rays @ vectors.T`` through BLAS, which uses fused
  multiply-adds in an order that depends on the matrix shape: with two or more rays and
  two or more surfaces of a kind (general matrix product) the order is
  ``fma(x2, y2, fma(x1, y1, x0 y0))``; with one surface of a kind (matrix-vector product)
  it is ``fma(x2, y2, fma(x0, y0, x1 y1))``. ``first`` holds 0 or 1, the index of the
  plain product, per surface, so that the kernel reproduces the order of the block its
  surface sits in. A hole test (``rel @ edge``, a matrix-vector product) always uses
  the second order. On their exact path the kernels emulate the fused multiply-add with the
  error-free products and sums of Dekker and Knuth; ``hi`` and ``lo`` are the Dekker
  halves of every packed vector, computed here once.
- Candidate lists. For a flat surface the list holds the surfaces with a point at a
  signed distance of at least ``-1e-9`` times the largest surface size from its plane
  (the side of its normal), the surface itself excluded. Rays of a flat surface leave on
  that side only, so the other surfaces cannot be struck. The extent of a disc or a
  cylinder is bounded by its radius plus its half length (conservative). A cylinder
  takes every surface, and itself when its side is IN. A surface wrongly left out would
  change a result; a surface wrongly kept only costs time.

Satisfies: speed-up spec 4.2 items 2, 3 and 6.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..types import BoolArray, FloatArray
from .raycast import Scene
from .shapes import CylinderSide, ShapeKind, Surface, shape_size

IntArray = npt.NDArray[np.int64]

KIND_RECT: int = 0
KIND_DISC: int = 1
KIND_CYL: int = 2

SLOT_ANCHOR: int = 0
SLOT_NORMAL: int = 1
SLOT_U: int = 2
SLOT_V: int = 3

SC_AN: int = 0
SC_CU: int = 1
SC_CV: int = 2
SC_UU: int = 3
SC_VV: int = 4
SC_CC: int = 5
SC_CA: int = 6
SC_R2: int = 7
SC_LIM: int = 8
SC_UA: int = 9
SC_VA: int = 10
SC_IUU: int = 11
SC_IVV: int = 12
N_SCALARS: int = 13

HSC_UU: int = 0
HSC_VV: int = 1
HSC_R2: int = 2

_SPLIT: float = 134217729.0  # 2**27 + 1, Dekker's splitting constant
_CANDIDATE_SLACK_REL: float = 1e-9
_EDGE_SLACK: float = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class PackedScene:
    """Scene arrays for the compiled kernels, one row per surface in surface order.

    Fields:
        kind (IntArray, (S,)): KIND_RECT, KIND_DISC or KIND_CYL.
        first (IntArray, (S,)): index (0 or 1) of the plain product of a dot product.
        vec, hi, lo (FloatArray, (S, 4, 3)): slots SLOT_ANCHOR (rectangle corner or
            centre), SLOT_NORMAL (unit normal, or the cylinder axis), SLOT_U, SLOT_V
            (rectangle edges, zero otherwise); ``hi`` and ``lo`` are the Dekker halves.
        sc (FloatArray, (S, 13)): scalars SC_AN (anchor . normal), SC_CU, SC_CV (corner .
            edge), SC_UU, SC_VV (edge . edge), SC_CC (centre . centre), SC_CA (centre .
            axis), SC_R2 (disc: ``r^2 (1 + 2e-12)``; cylinder: ``r^2``), SC_LIM
            (cylinder: ``half length (1 + 1e-12)``), SC_UA, SC_VA (sum of the absolute
            components of each edge) and SC_IUU, SC_IVV (``1 / (edge . edge)``), for the
            plain-arithmetic decisions and their error bounds; unused entries are zero.
        self_hit (BoolArray, (S,)): the surface can strike itself (cylinder IN).
        inner (BoolArray, (S,)): cylinder of side IN.
        hole_start (IntArray, (S + 1,)): holes of surface i are
            ``hole_start[i]:hole_start[i + 1]``.
        hole_kind (IntArray, (H,)): KIND_RECT or KIND_DISC.
        hole_vec, hole_hi, hole_lo (FloatArray, (H, 4, 3)): slots SLOT_ANCHOR (corner or
            centre), SLOT_NORMAL (disc normal), SLOT_U, SLOT_V (rectangle edges).
        hole_sc (FloatArray, (H, 3)): HSC_UU, HSC_VV (``np.dot`` of the edges), HSC_R2
            (``radius ** 2``).
        t_min (float): smallest accepted hit distance, m.
    """

    kind: IntArray  # np.ndarray[int64, (S,)]
    first: IntArray  # np.ndarray[int64, (S,)]
    vec: FloatArray  # np.ndarray[float64, (S, 4, 3)]
    hi: FloatArray  # np.ndarray[float64, (S, 4, 3)]
    lo: FloatArray  # np.ndarray[float64, (S, 4, 3)]
    sc: FloatArray  # np.ndarray[float64, (S, 13)]
    self_hit: BoolArray  # np.ndarray[bool, (S,)]
    inner: BoolArray  # np.ndarray[bool, (S,)]
    hole_start: IntArray  # np.ndarray[int64, (S + 1,)]
    hole_kind: IntArray  # np.ndarray[int64, (H,)]
    hole_vec: FloatArray  # np.ndarray[float64, (H, 4, 3)]
    hole_hi: FloatArray  # np.ndarray[float64, (H, 4, 3)]
    hole_lo: FloatArray  # np.ndarray[float64, (H, 4, 3)]
    hole_sc: FloatArray  # np.ndarray[float64, (H, 3)]
    t_min: float


def _split(values: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Dekker split of every value into a high and a low half.

    Inputs: values (FloatArray, any shape).
    Outputs: (hi, lo), FloatArrays of the same shape, ``hi + lo == values`` exactly and
    each half with at most 26 significant bits.
    Notes: the kernels use the halves for error-free products (exact for |x| < 1e290).
    """
    c = _SPLIT * values
    hi: FloatArray = c - (c - values)
    lo: FloatArray = values - hi
    return hi, lo


def pack_scene(scene: Scene) -> PackedScene:
    """Pack a Scene into the arrays of the compiled kernels.

    Inputs: scene (Scene), from ``build_scene``.
    Outputs: PackedScene.
    Notes: the scalars are evaluated with the numpy expressions of ``raycast.py`` on the
    per-kind blocks of the scene, then scattered to surface order; see the module notes.
    """
    n_s = scene.n_surfaces
    kind = np.zeros(n_s, dtype=np.int64)  # np.ndarray[int64, (S,)]
    first = np.zeros(n_s, dtype=np.int64)  # np.ndarray[int64, (S,)]
    vec = np.zeros((n_s, 4, 3), dtype=np.float64)  # np.ndarray[float64, (S, 4, 3)]
    sc = np.zeros((n_s, N_SCALARS), dtype=np.float64)  # np.ndarray[float64, (S, 13)]
    inner = np.zeros(n_s, dtype=np.bool_)  # np.ndarray[bool, (S,)]
    r_idx, d_idx, c_idx = scene.rect_idx, scene.disc_idx, scene.cyl_idx
    if r_idx.size:
        c, u, v, n = scene.rect_corner, scene.rect_u, scene.rect_v, scene.rect_n
        kind[r_idx] = KIND_RECT
        first[r_idx] = 1 if r_idx.size == 1 else 0
        vec[r_idx, SLOT_ANCHOR] = c
        vec[r_idx, SLOT_NORMAL] = n
        vec[r_idx, SLOT_U] = u
        vec[r_idx, SLOT_V] = v
        sc[r_idx, SC_AN] = np.sum(c * n, axis=1)
        sc[r_idx, SC_CU] = np.sum(c * u, axis=1)
        sc[r_idx, SC_CV] = np.sum(c * v, axis=1)
        sc[r_idx, SC_UU] = np.sum(u * u, axis=1)
        sc[r_idx, SC_VV] = np.sum(v * v, axis=1)
        sc[r_idx, SC_UA] = np.sum(np.abs(u), axis=1)
        sc[r_idx, SC_VA] = np.sum(np.abs(v), axis=1)
        sc[r_idx, SC_IUU] = 1.0 / sc[r_idx, SC_UU]
        sc[r_idx, SC_IVV] = 1.0 / sc[r_idx, SC_VV]
    if d_idx.size:
        c, n = scene.disc_center, scene.disc_n
        kind[d_idx] = KIND_DISC
        first[d_idx] = 1 if d_idx.size == 1 else 0
        vec[d_idx, SLOT_ANCHOR] = c
        vec[d_idx, SLOT_NORMAL] = n
        sc[d_idx, SC_AN] = np.sum(c * n, axis=1)
        sc[d_idx, SC_CC] = np.sum(c * c, axis=1)
        sc[d_idx, SC_R2] = scene.disc_r2 * (1.0 + 2.0 * _EDGE_SLACK)
    if c_idx.size:
        c, a = scene.cyl_center, scene.cyl_axis
        kind[c_idx] = KIND_CYL
        first[c_idx] = 1 if c_idx.size == 1 else 0
        vec[c_idx, SLOT_ANCHOR] = c
        vec[c_idx, SLOT_NORMAL] = a
        sc[c_idx, SC_CC] = np.sum(c * c, axis=1)
        sc[c_idx, SC_CA] = np.sum(c * a, axis=1)
        sc[c_idx, SC_R2] = scene.cyl_r2
        sc[c_idx, SC_LIM] = scene.cyl_half * (1.0 + _EDGE_SLACK)
        inner[c_idx] = scene.cyl_inner
    hi, lo = _split(vec)
    n_h = len(scene.holes)
    hole_kind = np.zeros(n_h, dtype=np.int64)  # np.ndarray[int64, (H,)]
    hole_vec = np.zeros((n_h, 4, 3), dtype=np.float64)  # np.ndarray[float64, (H, 4, 3)]
    hole_sc = np.zeros((n_h, 3), dtype=np.float64)  # np.ndarray[float64, (H, 3)]
    for k, hole in enumerate(scene.holes):
        if hole.kind is ShapeKind.RECT:
            hole_kind[k] = KIND_RECT
            hole_vec[k, SLOT_ANCHOR] = hole.corner
            hole_vec[k, SLOT_U] = hole.edge_u
            hole_vec[k, SLOT_V] = hole.edge_v
            hole_sc[k, HSC_UU] = float(np.dot(hole.edge_u, hole.edge_u))
            hole_sc[k, HSC_VV] = float(np.dot(hole.edge_v, hole.edge_v))
        else:
            hole_kind[k] = KIND_DISC
            hole_vec[k, SLOT_ANCHOR] = hole.center
            hole_vec[k, SLOT_NORMAL] = hole.normal
            hole_sc[k, HSC_R2] = hole.radius_m**2
    hole_hi, hole_lo = _split(hole_vec)
    owners = scene.hole_owner
    if owners.size and bool(np.any(np.diff(owners) < 0)):
        raise ValueError("pack_scene: holes must be grouped by owner in surface order")
    hole_start = np.searchsorted(owners, np.arange(n_s + 1)).astype(np.int64)  # (S + 1,)
    return PackedScene(
        kind=kind,
        first=first,
        vec=vec,
        hi=np.ascontiguousarray(hi),
        lo=np.ascontiguousarray(lo),
        sc=sc,
        self_hit=np.ascontiguousarray(scene.self_hit, dtype=np.bool_),
        inner=inner,
        hole_start=hole_start,
        hole_kind=hole_kind,
        hole_vec=hole_vec,
        hole_hi=np.ascontiguousarray(hole_hi),
        hole_lo=np.ascontiguousarray(hole_lo),
        hole_sc=hole_sc,
        t_min=float(scene.t_min),
    )


def _extent_along(surface: Surface, origin: FloatArray, normal: FloatArray) -> float:
    """Largest signed distance of a point of a surface from a plane (upper bound).

    Inputs: surface (Surface); origin (FloatArray, (3,)), a point of the plane, m;
    normal (FloatArray, (3,)), unit normal of the plane.
    Outputs: float, m: exact for a rectangle (its four corners), an upper bound for a
    disc (centre plus radius) and a cylinder (centre plus radius plus half length).
    """
    sh = surface.shape
    if sh.kind is ShapeKind.RECT:
        corners = np.array(
            [
                sh.corner,
                sh.corner + sh.edge_u,
                sh.corner + sh.edge_v,
                sh.corner + sh.edge_u + sh.edge_v,
            ]
        )  # np.ndarray[float64, (4, 3)]
        return float(np.max((corners - origin) @ normal))
    if sh.kind is ShapeKind.DISC:
        return float(np.dot(sh.center - origin, normal)) + sh.radius_m
    return float(np.dot(sh.center - origin, normal)) + sh.radius_m + 0.5 * sh.length_m


def candidate_lists(surfaces: tuple[Surface, ...]) -> tuple[IntArray, ...]:
    """Per surface, the surfaces that its rays can strike, in ascending index.

    Inputs: surfaces (tuple[Surface, ...]), in index order.
    Outputs: tuple[IntArray, ...], one int64 array per surface.
    Notes: see the module notes. The plane of a flat surface is its rectangle corner or
    disc centre with its unit normal; the slack is ``1e-9`` times the largest surface
    size (``shape_size``).
    """
    slack = _CANDIDATE_SLACK_REL * max(shape_size(s.shape) for s in surfaces)
    every = np.arange(len(surfaces), dtype=np.int64)  # np.ndarray[int64, (S,)]
    out: list[IntArray] = []
    for i, surf in enumerate(surfaces):
        sh = surf.shape
        if sh.kind is ShapeKind.CYLINDER:
            keep_self = sh.side is CylinderSide.IN
            out.append(every.copy() if keep_self else every[every != i])
            continue
        if sh.kind is ShapeKind.RECT:
            origin = sh.corner
            nvec = np.cross(sh.edge_u, sh.edge_v)  # np.ndarray[float64, (3,)]
            nvec = nvec / float(np.linalg.norm(nvec))
        else:
            origin, nvec = sh.center, sh.normal
        keep = [
            j
            for j, other in enumerate(surfaces)
            if j != i and _extent_along(other, origin, nvec) >= -slack
        ]
        out.append(np.array(keep, dtype=np.int64))
    return tuple(out)
