"""Incident Sun, albedo and Earth infrared per surface of a placed geometry, with the
visibility map and the sky regions (spec 5.6 step 7, notes R6, R9, R10).

Three steps, so many betas (the beta search of a hot bound) and flux sets are cheap:

1. ``prepare_view`` (once per geometry, frame pair and region set): facet normals in LVLH,
   and the weight of every Earth-cap element of ``env.earth_cap`` for every facet:
   ``vis_f(d_i) * (share of element i outside every region)``; the share is tested on
   8 x 8 area-weighted sub-points of the element (``env.earth_cap_samples``), because a
   ring of the kept grid spans about 3.3 deg of nadir angle near nadir. It also holds the
   ``env.face_view`` of the facets with these weights (unit normals, Earth view factors,
   cap weight matrix). Nothing here depends on beta or the flux set, so it serves every
   beta of a beta search.
2. ``unit_loads`` (per beta, steps and ``clear``): the Sun weight of every facet at every
   time step and the ``env.face_units`` of the facets: the one (cap x time) albedo product
   of the beta. Nothing here depends on the flux set.
3. ``scale_loads`` (per flux set): ``env.scale_fluxes`` per facet, then facets are summed
   into surfaces with their area shares (R6). Scaling per facet before the sum keeps
   every value bit-for-bit that of one ``env.face_fluxes`` call with both weights.
   ``incident_loads`` is steps 2 and 3. With ``clear=True`` the facet columns are doubled,
   the second copy with weights of 1, exactly as one ``face_fluxes`` call of both: that
   is ``incident_clear`` (no geometry, no regions). The doubled ``face_view`` is built per
   call (it is not cached in the view), because a product over 2F columns can differ in
   the last bit from two products over F.

Lookup rule. ``vis_f(d)`` is the map value of facet f at the map direction nearest to d
among those above the facet's horizon (``n_f . d_map > 0``; searched among the 8 nearest
map directions, 0 if none of them is above). A plain nearest lookup would give 0 to an
Earth element just above the horizon whose nearest map direction is just below it (the
map is 0 below the horizon by definition); with this rule an unobstructed facet gets
exactly 1 for every direction above its horizon, so a lone face reproduces
``face_fluxes`` bit for bit (solar, albedo) or to rounding (Earth infrared). Directions
below the horizon carry no flux anyway (the cosine is 0).

Frames (R10). Directions of the Sun and of Earth elements are LVLH. Site = ``R_lvlh^T``
LVLH; station axes = ``r_site_to_station`` site. In a ``station`` environment the site is
the station (``r_site_to_station`` = I, ``r_site_to_lvlh`` = attitude matrix); in a
``free`` environment the regions stay in LVLH (``r_site_to_station = r_site_to_lvlh`` =
orientation k of ``axis_aligned_rotations``). Region membership is tested exactly in
station axes, never through the map.

View store. ``ViewStore`` keeps the ``LoadView``s of one command, keyed by (geometry
key, frame key, environment name, altitude), so the resolve, the ``Assembler``s of a
main-process solve and the heat-flow pages build each view once. The frame key is
``("A", attitude value)`` in a station environment and ``("O", orientation)`` in a free
one; ``Frames`` compares by identity, so it cannot be the key. The environment name
stands for the region set (``kernel_regions`` of that environment). A store is passed
explicitly (never a module global) and refuses to be pickled: it never travels to a pool
worker, which builds its own.

Classes: Frames, LoadView, SurfaceLoads, UnitLoads, ViewStore. Functions:
station_frames, free_frames, prepare_view, facet_weights, unit_loads, scale_loads,
incident_loads, earth_views, orbit_mean.

Satisfies: spec 5.6 step 7, notes R6, R9, R10.
"""

from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
from scipy.spatial import cKDTree

from ..env import (
    FaceView,
    FluxUnits,
    attitude_matrix,
    axis_aligned_rotations,
    earth_cap,
    earth_cap_samples,
    face_units,
    face_view,
    scale_fluxes,
    sun_directions,
)
from ..geometry.sky import SkyRegion, owner_index
from ..geometry.visibility import VisibilityMap
from ..types import Attitude, EnvParams, FloatArray, FluxHistory

IntArray = npt.NDArray[np.int64]

NEIGHBOURS: int = 8
SUB_SAMPLES: int = 8
_UNIT = EnvParams("UNIT", 1.0, 1.0, 1.0)

FrameKey = tuple[str, int | str]
ViewKey = tuple[str, FrameKey, str, float]


@dataclass(frozen=True, slots=True, eq=False)
class Frames:
    """The two rotations of one attitude or orientation.

    Fields: r_site_to_lvlh (FloatArray, (3, 3)): ``d_lvlh = R d_site``;
    r_site_to_station (FloatArray, (3, 3)): ``d_station = R d_site``.
    """

    r_site_to_lvlh: FloatArray  # np.ndarray[float64, (3, 3)]
    r_site_to_station: FloatArray  # np.ndarray[float64, (3, 3)]


def station_frames(attitude: Attitude) -> Frames:
    """Frames of a ``station`` environment flown in a station attitude.

    Inputs: attitude (Attitude). Outputs: Frames (site = station axes).
    """
    return Frames(attitude_matrix(attitude), np.eye(3))


def free_frames(orientation: int) -> Frames:
    """Frames of a ``free`` environment in one of the 24 orientations.

    Inputs: orientation (int), 0 to 23 (0 is the identity).
    Outputs: Frames (station axes = LVLH).
    Notes: raises ValueError outside 0 to 23.
    """
    if not 0 <= orientation < 24:
        raise ValueError(f"orientation {orientation}: use 0 to 23")
    r = axis_aligned_rotations()[orientation]  # np.ndarray[float64, (3, 3)]
    return Frames(r, r)


@dataclass(frozen=True, slots=True, eq=False)
class LoadView:
    """What the loads of one geometry need that does not depend on beta or the flux set.

    Fields: frames (Frames); regions (tuple[SkyRegion, ...]); altitude_m (float);
    normals_site, normals_lvlh (FloatArray, (F, 3)); shares (FloatArray, (F,));
    facet_start (IntArray, (S + 1,)); vis (FloatArray, (F, D)); directions (FloatArray,
    (D, 3)); tree (cKDTree) over the map directions; earth_weight (FloatArray, (N, F));
    faces (FaceView): ``env.face_view`` of ``normals_lvlh`` with ``earth_weight``.
    Notes: ``prepare_view`` is the only constructor; ``faces`` holds the unit normals,
    the Earth view factors and the cap weight matrix, computed once per view.
    """

    frames: Frames
    regions: tuple[SkyRegion, ...]
    altitude_m: float
    normals_site: FloatArray  # np.ndarray[float64, (F, 3)]
    normals_lvlh: FloatArray  # np.ndarray[float64, (F, 3)]
    shares: FloatArray  # np.ndarray[float64, (F,)]
    facet_start: IntArray  # np.ndarray[int64, (S + 1,)]
    vis: FloatArray  # np.ndarray[float64, (F, D)]
    directions: FloatArray  # np.ndarray[float64, (D, 3)]
    tree: cKDTree
    earth_weight: FloatArray  # np.ndarray[float64, (N, F)]
    faces: FaceView


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceLoads:
    """Incident flux per surface over one orbit (W/m^2 of the surface's net area).

    Fields: incident (FluxHistory): with geometry and regions; clear (FluxHistory | None):
    with nothing in the way, when asked for. Columns are surfaces in map order.
    """

    incident: FluxHistory
    clear: FluxHistory | None


@dataclass(frozen=True, slots=True, eq=False)
class UnitLoads:
    """The flux-set-free part of the loads of one view, beta, step count and ``clear``.

    Fields: units (FluxUnits): per facet, F columns, or 2F with ``clear`` (the second F
    with weights of 1); n_facets (int): F; clear (bool).
    Notes: built by ``unit_loads``; holds three (T, F or 2F) float64 arrays (Sun cosines,
    Sun weights, unit albedo) and a few (T,) arrays.
    """

    units: FluxUnits
    n_facets: int
    clear: bool


def facet_weights(
    vmap_vis: FloatArray,
    directions: FloatArray,
    tree: cKDTree,
    normals_site: FloatArray,
    query_site: FloatArray,
) -> FloatArray:
    """Visibility of every facet toward query directions (see the module lookup rule).

    Inputs: vmap_vis (FloatArray, (F, D)); directions (FloatArray, (D, 3)), map
    directions; tree (cKDTree) over them; normals_site (FloatArray, (F, 3));
    query_site (FloatArray, (Q, 3)), unit directions in the site frame.
    Outputs: FloatArray, (Q, F), 0 to 1; 0 where the query is at or below the horizon.
    """
    n_q = query_site.shape[0]
    n_f = normals_site.shape[0]
    k = min(NEIGHBOURS, directions.shape[0])
    _, raw = tree.query(query_site, k=k)
    idx = np.asarray(raw, dtype=np.int64).reshape(n_q, k)  # np.ndarray[int64, (Q, K)]
    above_q = (query_site @ normals_site.T) > 0.0  # np.ndarray[bool, (Q, F)]
    chosen = np.broadcast_to(idx[:, :1], (n_q, n_f)).copy()  # np.ndarray[int64, (Q, F)]
    found = (directions[idx[:, 0]] @ normals_site.T) > 0.0  # np.ndarray[bool, (Q, F)]
    for k in range(1, idx.shape[1]):
        need = above_q & ~found  # np.ndarray[bool, (Q, F)]
        if not bool(np.any(need)):
            break
        q_i, f_i = np.nonzero(need)
        cand = idx[q_i, k]  # np.ndarray[int64, (M,)]
        ok = np.einsum("ij,ij->i", directions[cand], normals_site[f_i]) > 0.0  # (M,)
        chosen[q_i[ok], f_i[ok]] = cand[ok]
        found[q_i[ok], f_i[ok]] = True
    values = vmap_vis[np.arange(n_f)[None, :], chosen]  # np.ndarray[float64, (Q, F)]
    out: FloatArray = np.where(above_q & found, values, 0.0)
    return out


def _outside(view: LoadView, query_lvlh: FloatArray) -> FloatArray:
    """1.0 for LVLH directions outside every region, else 0.0.

    Inputs: view (LoadView); query_lvlh (FloatArray, (Q, 3)). Outputs: FloatArray, (Q,).
    """
    station = query_lvlh @ view.frames.r_site_to_lvlh @ view.frames.r_site_to_station.T
    out: FloatArray = (owner_index(view.regions, station) < 0).astype(np.float64)
    return out


def _weights(view: LoadView, query_lvlh: FloatArray, outside: FloatArray | None) -> FloatArray:
    """Visibility times the share outside every region, for LVLH directions.

    Inputs: view (LoadView); query_lvlh (FloatArray, (Q, 3)), unit; outside (FloatArray,
    (Q,) | None): share of each direction outside the regions, None to test the
    directions themselves.
    Outputs: FloatArray, (Q, F).
    """
    site = query_lvlh @ view.frames.r_site_to_lvlh  # np.ndarray[float64, (Q, 3)]
    vis = facet_weights(view.vis, view.directions, view.tree, view.normals_site, site)
    if not view.regions:
        return vis
    share = _outside(view, query_lvlh) if outside is None else outside  # (Q,)
    out: FloatArray = vis * share[:, None]
    return out


def _earth_outside(view: LoadView) -> FloatArray:
    """Share of every Earth-cap element outside the regions (``SUB_SAMPLES``^2 points each).

    Inputs: view (LoadView). Outputs: FloatArray, (N,).
    """
    dirs, weights = earth_cap_samples(view.altitude_m, SUB_SAMPLES)  # (N, n, 3), (N, n)
    flags = _outside(view, dirs.reshape(-1, 3)).reshape(weights.shape)  # (N, n)
    out: FloatArray = np.sum(flags * weights, axis=1)
    return out


def prepare_view(
    vmap: VisibilityMap, frames: Frames, regions: tuple[SkyRegion, ...], altitude_m: float
) -> LoadView:
    """Precompute the beta-independent part of the loads of one geometry.

    Inputs: vmap (VisibilityMap): of the placed geometry (site frame); frames (Frames);
    regions (tuple[SkyRegion, ...]): station axes; altitude_m (float).
    Outputs: LoadView.
    Notes: the Earth weights and the ``face_view`` of the facets are computed here once.
    """
    normals_site = np.asarray(vmap.facet_normals, dtype=np.float64)  # (F, 3)
    directions = np.asarray(vmap.directions, dtype=np.float64)  # np.ndarray[float64, (D, 3)]
    _, dhat, _ = earth_cap(altitude_m)
    none = np.zeros(0, dtype=np.int64)  # np.ndarray[int64, (0,)]
    no_w = np.zeros((0, 0))  # np.ndarray[float64, (0, 0)]
    empty = FaceView(altitude_m, np.zeros((0, 3)), no_w, np.zeros(0), none, no_w)
    view = LoadView(
        frames=frames,
        regions=regions,
        altitude_m=altitude_m,
        normals_site=normals_site,
        normals_lvlh=normals_site @ frames.r_site_to_lvlh.T,
        shares=np.asarray(vmap.facet_shares, dtype=np.float64),
        facet_start=np.asarray(vmap.facet_start, dtype=np.int64),
        vis=np.asarray(vmap.vis, dtype=np.float64),
        directions=directions,
        tree=cKDTree(directions),
        earth_weight=np.zeros((0, 0)),
        faces=empty,
    )
    outside = _earth_outside(view) if regions else None
    earth_w = _weights(view, dhat, outside)  # np.ndarray[float64, (N, F)]
    faces = face_view(view.normals_lvlh, altitude_m, earth_w)
    return replace(view, earth_weight=earth_w, faces=faces)


class ViewStore:
    """The ``LoadView``s of one command, built once per key (see the module notes).

    Inputs (constructor): none; the store starts empty.
    Notes: mutable; use it in one process only. ``view`` calls the module-level
        ``prepare_view`` on a miss (looked up at call time, so a test can count the
        calls). Pickling raises TypeError: a store must not reach ``EnvSetup`` or a
        pool worker.
    """

    def __init__(self) -> None:
        """Start empty. Inputs: none. Outputs: None."""
        self._views: dict[ViewKey, LoadView] = {}

    def __len__(self) -> int:
        """Number of views held. Outputs: int."""
        return len(self._views)

    def __getstate__(self) -> object:
        """Refuse pickling. Outputs: never returns; raises TypeError."""
        raise TypeError("a ViewStore stays in its process; a pool worker builds its own")

    def view(
        self,
        geometry_key: str,
        frame_key: FrameKey,
        env_name: str,
        vmap: VisibilityMap,
        frames: Frames,
        regions: tuple[SkyRegion, ...],
        altitude_m: float,
    ) -> LoadView:
        """The view of a key, built with ``prepare_view`` the first time it is asked.

        Inputs: geometry_key (str): ``GeometryResult.key`` of the placed geometry;
            frame_key (FrameKey): ``("A", attitude value)`` or ``("O", orientation)``;
            env_name (str): the environment the regions come from; vmap
            (VisibilityMap): of that geometry; frames (Frames): of ``frame_key``; regions
            (tuple[SkyRegion, ...]): of that environment; altitude_m (float).
        Outputs: LoadView: the same object for the same key.
        Notes: vmap, frames and regions are used only on a miss; the caller guarantees
            they are those of the key.
        """
        key = (geometry_key, frame_key, env_name, float(altitude_m))
        found = self._views.get(key)
        if found is None:
            found = prepare_view(vmap, frames, regions, altitude_m)
            self._views[key] = found
        return found


def _to_surfaces(view: LoadView, flux: FloatArray) -> FloatArray:
    """Area-share sum of facet columns into surface columns.

    Inputs: view (LoadView); flux (FloatArray, (T, F)). Outputs: FloatArray, (T, S).
    """
    out: FloatArray = np.add.reduceat(flux * view.shares[None, :], view.facet_start[:-1], axis=1)
    return out


def _history(view: LoadView, h: FluxHistory, cols: slice) -> FluxHistory:
    """Surface history from a slice of facet columns.

    Inputs: view; h (FluxHistory) over facets; cols (slice). Outputs: FluxHistory over surfaces.
    """
    return FluxHistory(
        t_s=h.t_s,
        period_s=h.period_s,
        sunlit=h.sunlit,
        solar_w_per_m2=_to_surfaces(view, h.solar_w_per_m2[:, cols]),
        albedo_w_per_m2=_to_surfaces(view, h.albedo_w_per_m2[:, cols]),
        earth_ir_w_per_m2=_to_surfaces(view, h.earth_ir_w_per_m2[:, cols]),
    )


def unit_loads(view: LoadView, beta_deg: float, n_steps: int, clear: bool) -> UnitLoads:
    """The flux-set-free part of the incident loads of one beta (see module step 2).

    Inputs: view (LoadView); beta_deg (float), deg; n_steps (int): time steps per orbit,
    >= 1; clear (bool): also carry the facets with weights of 1 (``incident_clear``).
    Outputs: UnitLoads.
    Notes: one (cap x time) albedo product per call (over 2F facet columns with
    ``clear``). Without ``clear`` the cached ``view.faces`` is used; with ``clear`` the
    doubled ``face_view`` is built here, as the single ``face_fluxes`` call did.
    """
    _, _, sun, _ = sun_directions(beta_deg, view.altitude_m, n_steps)
    sun_w = _weights(view, sun, None)  # np.ndarray[float64, (T, F)]
    n_f = view.normals_lvlh.shape[0]
    faces = view.faces
    if clear:
        normals = np.concatenate([view.normals_lvlh, view.normals_lvlh])  # (2F, 3)
        sun_w = np.concatenate([sun_w, np.ones_like(sun_w)], axis=1)  # (T, 2F)
        earth_w = view.earth_weight
        earth_w = np.concatenate([earth_w, np.ones_like(earth_w)], axis=1)  # (N, 2F)
        faces = face_view(normals, view.altitude_m, earth_w)
    return UnitLoads(face_units(faces, beta_deg, n_steps, sun_w), n_f, clear)


def scale_loads(
    view: LoadView, unit: UnitLoads, params: EnvParams, sza_correction: bool
) -> SurfaceLoads:
    """Apply one flux set to a unit part: the incident flux per surface (module step 3).

    Inputs: view (LoadView): the view ``unit`` was built from; unit (UnitLoads); params
    (EnvParams): solar constant, albedo, OLR of the flux set; sza_correction (bool): as
    in ``face_fluxes``.
    Outputs: SurfaceLoads, W/m^2 per surface; ``clear`` is None unless ``unit.clear``.
    Notes: elementwise scaling per facet, then the area-share sum to surfaces; no
    (cap x time) product.
    """
    h = scale_fluxes(unit.units, params, sza_correction)
    n_f = unit.n_facets
    incident = _history(view, h, slice(0, n_f))
    return SurfaceLoads(incident, _history(view, h, slice(n_f, 2 * n_f)) if unit.clear else None)


def incident_loads(
    view: LoadView,
    beta_deg: float,
    params: EnvParams,
    n_steps: int,
    sza_correction: bool,
    clear: bool,
) -> SurfaceLoads:
    """Incident flux per surface over one orbit.

    Inputs: view (LoadView); beta_deg (float); params (EnvParams): solar constant,
    albedo, OLR of the flux set; n_steps (int): time steps per orbit; sza_correction
    (bool): as in ``face_fluxes``; clear (bool): also compute ``incident_clear``.
    Outputs: SurfaceLoads, W/m^2 per surface (multiply by the net area for watts).
    Notes: ``scale_loads(unit_loads(...))``; bit-for-bit one ``face_fluxes`` call with the
    facet normals and both weights (facet count doubled with ``clear``). A caller with
    several flux sets of one beta calls the two parts itself and keeps the unit part.
    """
    unit = unit_loads(view, beta_deg, n_steps, clear)
    return scale_loads(view, unit, params, sza_correction)


def earth_views(view: LoadView) -> tuple[FloatArray, FloatArray]:
    """Earth view factor of every surface, seen and clear.

    Inputs: view (LoadView).
    Outputs: (seen, clear), each FloatArray (S,): area-share sums over facets of the
    closed-form view factor, ``seen`` weighted by visibility and regions.
    """
    loads = incident_loads(view, 0.0, _UNIT, 1, False, True)
    clear = loads.clear
    if clear is None:
        raise ValueError("internal: clear loads missing")
    return loads.incident.earth_ir_w_per_m2[0].copy(), clear.earth_ir_w_per_m2[0].copy()


def orbit_mean(history: FluxHistory) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Orbit means of a history (uniform time grid).

    Inputs: history (FluxHistory). Outputs: (solar, albedo, earth_ir), FloatArray (S,) each.
    """
    return (
        np.mean(history.solar_w_per_m2, axis=0),
        np.mean(history.albedo_w_per_m2, axis=0),
        np.mean(history.earth_ir_w_per_m2, axis=0),
    )
