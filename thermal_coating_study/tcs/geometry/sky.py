"""Sky regions: blocked sets of directions in station axes, and the split of a surface's
escaped view between space and the regions.

Station axes are the LVLH axes of ``tcs.types`` in XVV_POS: +x ram, +y starboard,
+z nadir; zenith is -z.

Frame rule. The visibility map is in the site frame (the frame near surfaces are drawn
in). ``r_site_to_station`` turns site directions into station axes: in a ``station``
environment it is ``attitude_matrix(case attitude)`` (the regions turn with the site); in
a ``free`` environment it is ``axis_aligned_rotations()[k]`` for orientation k (identity
first) and the regions stay fixed. Changing it needs no new ray trace: only the owner of
each map direction is recomputed.

Classes
-------
RegionShape
    CAP or PATCH.
SkyRegion
    CAP: all directions within ``half_angle_rad`` of the unit vector ``toward``
    (boundary included). PATCH: azimuth from +x toward +y, elevation from the x-y plane,
    positive toward zenith (-z). The azimuth range starts at ``az_rad[0]`` and runs
    toward +y over ``az_rad[1] - az_rad[0]`` when that is positive, else over that plus
    2 pi, so ``[350, 10] deg`` and ``[350, 370] deg`` are the same 20 deg wrapping range;
    a width of 2 pi or more is the full circle. Both ranges include their ends.

Functions
---------
make_cap, make_patch, region_problem (rule K1)
in_region, owner_index
    Membership; where regions overlap the one listed first owns the direction.
raw_shares, sphere_shares, overlap_shares
    Share of the full sphere: closed form ``(1 - cos h) / 2`` for a cap and
    ``width / (2 pi) (sin el_hi - sin el_lo) / 2`` for a patch; after overlaps, the
    closed form is kept for a region that loses no direction of a dense Fibonacci set
    (default 400,000 directions, error of order 1e-5), else the dense count is used.
split_escaped, split_all
    The fractions of a surface's escaped view that go to space and to each region: the
    cosine-weighted visibility ``sum_f share_f vis_f(d) max(0, n_f . d)`` summed over the
    map directions each owns, normalised to sum to 1. A surface whose map is all zero
    (every map direction blocked, yet the trace may still let some rays escape between
    map directions) uses its unblocked cosine-weighted hemisphere weights
    ``sum_f share_f max(0, n_f . d)`` instead, the same split as a surface with nothing
    in front of it. Only a surface with no facet weight at all gets everything in space.
"""

import enum
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..types import BoolArray, FloatArray
from .shapes import unit_vector
from .visibility import VisibilityMap, fibonacci_directions

IntArray = npt.NDArray[np.int64]

DENSE_DIRECTIONS: int = 400_000
_TWO_PI: float = 2.0 * math.pi


class RegionShape(enum.Enum):
    """Shape of a sky region."""

    CAP = "CAP"
    PATCH = "PATCH"


@dataclass(frozen=True, slots=True, eq=False)
class SkyRegion:
    """One sky region in station axes (see module notes).

    Fields: shape (RegionShape); toward (FloatArray, (3,)), unit (CAP; zeros for PATCH);
    half_angle_rad (float) (CAP); az_rad, el_rad (tuple[float, float]) (PATCH).
    """

    shape: RegionShape
    toward: FloatArray  # np.ndarray[float64, (3,)]
    half_angle_rad: float = 0.0
    az_rad: tuple[float, float] = (0.0, 0.0)
    el_rad: tuple[float, float] = (0.0, 0.0)


def make_cap(toward: FloatArray, half_angle_rad: float) -> SkyRegion:
    """Build a cap region.

    Inputs: toward (FloatArray, (3,)), any non-zero vector; half_angle_rad (float).
    Outputs: SkyRegion.
    Notes: raises ValueError for a zero vector; the angle is checked by region_problem.
    """
    return SkyRegion(
        shape=RegionShape.CAP,
        toward=unit_vector(toward, "cap toward"),
        half_angle_rad=float(half_angle_rad),
    )


def make_patch(az_rad: tuple[float, float], el_rad: tuple[float, float]) -> SkyRegion:
    """Build a patch region.

    Inputs: az_rad (tuple[float, float]), azimuth start and end, rad; el_rad
    (tuple[float, float]), elevation low and high, rad.
    Outputs: SkyRegion.
    """
    return SkyRegion(
        shape=RegionShape.PATCH,
        toward=np.zeros(3),
        az_rad=(float(az_rad[0]), float(az_rad[1])),
        el_rad=(float(el_rad[0]), float(el_rad[1])),
    )


def _az_width(region: SkyRegion) -> float:
    """Return the azimuth width of a patch in rad (see module notes on wrapping).

    Inputs: region (SkyRegion), a PATCH.
    Outputs: float, in (0, inf); 2 pi or more means the full circle.
    """
    width = region.az_rad[1] - region.az_rad[0]
    return width if width > 0.0 else width + _TWO_PI


def region_problem(region: SkyRegion) -> str | None:
    """Describe what is wrong with a region (rule K1), or return None.

    Inputs: region (SkyRegion).
    Outputs: str or None.
    Notes: cap half angle in (0, 180] deg; patch elevations ordered within [-90, 90]
    deg and an azimuth range that is not empty.
    """
    if region.shape is RegionShape.CAP:
        if not 0.0 < region.half_angle_rad <= math.pi:
            return "half angle must be above 0 and at most 180 deg"
        return None
    lo, hi = region.el_rad
    if not -0.5 * math.pi <= lo < hi <= 0.5 * math.pi:
        return "elevation range must be ordered and within -90 to 90 deg"
    if region.az_rad[1] == region.az_rad[0]:
        return "azimuth range is empty"
    return None


def in_region(region: SkyRegion, directions: FloatArray) -> BoolArray:
    """Test which directions (station axes, unit) lie in a region.

    Inputs: region (SkyRegion); directions (FloatArray, (Q, 3)).
    Outputs: BoolArray, (Q,).
    """
    if region.shape is RegionShape.CAP:
        out: BoolArray = directions @ region.toward >= math.cos(region.half_angle_rad) - 1e-12
        return out
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    el = np.arctan2(-z, np.hypot(x, y))  # np.ndarray[float64, (Q,)]
    in_el = (el >= region.el_rad[0]) & (el <= region.el_rad[1])  # (Q,)
    width = _az_width(region)
    if width >= _TWO_PI:
        return in_el
    az = np.arctan2(y, x)  # np.ndarray[float64, (Q,)]
    rel = np.mod(az - region.az_rad[0], _TWO_PI)  # np.ndarray[float64, (Q,)]
    return in_el & (rel <= width)


def owner_index(regions: tuple[SkyRegion, ...], directions: FloatArray) -> IntArray:
    """Return the owning region of each direction, or -1 for none (first listed wins).

    Inputs: regions (tuple[SkyRegion, ...]); directions (FloatArray, (Q, 3)), station axes.
    Outputs: IntArray, (Q,).
    """
    owner = np.full(directions.shape[0], -1, dtype=np.int64)  # np.ndarray[int64, (Q,)]
    for k, region in enumerate(regions):
        owner[(owner < 0) & in_region(region, directions)] = k
    return owner


def raw_shares(regions: tuple[SkyRegion, ...]) -> FloatArray:
    """Return each region's share of the full sphere, ignoring overlaps (closed form).

    Inputs: regions (tuple[SkyRegion, ...]).
    Outputs: FloatArray, (R,).
    """
    out = np.zeros(len(regions), dtype=np.float64)  # np.ndarray[float64, (R,)]
    for k, region in enumerate(regions):
        if region.shape is RegionShape.CAP:
            out[k] = 0.5 * (1.0 - math.cos(region.half_angle_rad))
        else:
            frac_az = min(_az_width(region), _TWO_PI) / _TWO_PI
            lo, hi = region.el_rad
            out[k] = frac_az * 0.5 * (math.sin(hi) - math.sin(lo))
    return out


def sphere_shares(regions: tuple[SkyRegion, ...], n_dense: int = DENSE_DIRECTIONS) -> FloatArray:
    """Return the share of the full sphere each region owns after overlaps.

    Inputs: regions (tuple[SkyRegion, ...]); n_dense (int), dense direction count.
    Outputs: FloatArray, (R,).
    Notes: see module notes (closed form unless the region loses directions to an
    earlier one).
    """
    dense = fibonacci_directions(n_dense)  # np.ndarray[float64, (n, 3)]
    owner = owner_index(regions, dense)  # np.ndarray[int64, (n,)]
    out = raw_shares(regions)  # np.ndarray[float64, (R,)]
    for k, region in enumerate(regions):
        member = in_region(region, dense)  # np.ndarray[bool, (n,)]
        owned = member & (owner == k)  # np.ndarray[bool, (n,)]
        if int(np.count_nonzero(owned)) != int(np.count_nonzero(member)):
            out[k] = float(np.count_nonzero(owned)) / n_dense
    return out


def overlap_shares(regions: tuple[SkyRegion, ...], n_dense: int = DENSE_DIRECTIONS) -> FloatArray:
    """Return the share of the sphere that lies in both of each pair of regions (rule K3).

    Inputs: regions (tuple[SkyRegion, ...]); n_dense (int).
    Outputs: FloatArray, (R, R), symmetric; the diagonal is each region's own share.
    """
    dense = fibonacci_directions(n_dense)  # np.ndarray[float64, (n, 3)]
    member = np.array([in_region(r, dense) for r in regions], dtype=np.float64)  # (R, n)
    if member.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    out: FloatArray = (member @ member.T) / n_dense
    return out


def _split(
    weights: FloatArray, fallback: FloatArray | None, owner: IntArray, n_regions: int
) -> FloatArray:
    """Sum direction weights into space (column 0) and regions (columns 1..R).

    Inputs: weights (FloatArray, (D,)), >= 0; fallback (FloatArray, (D,), >= 0, or None),
    the unblocked hemisphere weights; owner (IntArray, (D,)); n_regions (int).
    Outputs: FloatArray, (1 + R,), summing to 1.
    Notes: ``fallback`` is used only when every weight is 0 (see module notes); when it is
    None or also all 0 the result is space 1.
    """
    out = np.bincount(owner + 1, weights=weights, minlength=n_regions + 1).astype(np.float64)
    total = float(np.sum(out))
    if total <= 0.0 and fallback is not None:
        out = np.bincount(owner + 1, weights=fallback, minlength=n_regions + 1).astype(np.float64)
        total = float(np.sum(out))
    if total <= 0.0:
        out = np.zeros(n_regions + 1, dtype=np.float64)
        out[0] = 1.0
        return out
    result: FloatArray = out / total
    return result


def _station_owner(
    directions: FloatArray, r_site_to_station: FloatArray, regions: tuple[SkyRegion, ...]
) -> IntArray:
    """Owner of each site-frame map direction after turning it into station axes.

    Inputs: directions (FloatArray, (D, 3)), site frame; r_site_to_station (FloatArray,
    (3, 3)); regions (tuple[SkyRegion, ...]).
    Outputs: IntArray, (D,).
    """
    station = directions @ np.asarray(r_site_to_station, dtype=np.float64).T  # (D, 3)
    return owner_index(regions, station)


def split_escaped(
    normals: FloatArray,
    shares: FloatArray,
    vis: FloatArray,
    directions: FloatArray,
    r_site_to_station: FloatArray,
    regions: tuple[SkyRegion, ...],
) -> FloatArray:
    """Split one surface's escaped view between space and the regions.

    Inputs: normals (FloatArray, (F, 3)), facet normals, site frame; shares (FloatArray,
    (F,)); vis (FloatArray, (F, D)); directions (FloatArray, (D, 3)), map directions,
    site frame; r_site_to_station (FloatArray, (3, 3)); regions (tuple[SkyRegion, ...]).
    Outputs: FloatArray, (1 + R,): space first, then each region; sums to 1.
    Notes: an all-zero ``vis`` falls back to the unblocked hemisphere (module notes).
    """
    owner = _station_owner(directions, r_site_to_station, regions)
    cos_pos = np.maximum(normals @ directions.T, 0.0)  # np.ndarray[float64, (F, D)]
    weights = np.sum(shares[:, None] * vis * cos_pos, axis=0)  # np.ndarray[float64, (D,)]
    fallback = np.sum(shares[:, None] * cos_pos, axis=0)  # np.ndarray[float64, (D,)]
    return _split(weights, fallback, owner, len(regions))


def split_all(
    vmap: VisibilityMap, r_site_to_station: FloatArray, regions: tuple[SkyRegion, ...]
) -> FloatArray:
    """Split the escaped view of every surface of a map (owner computed once).

    Inputs: vmap (VisibilityMap); r_site_to_station (FloatArray, (3, 3)); regions
    (tuple[SkyRegion, ...]).
    Outputs: FloatArray, (S, 1 + R), rows sum to 1, column 0 is space.
    Notes: a surface whose map is all zero falls back to its unblocked hemisphere
    (module notes); the fallback is evaluated for such surfaces only.
    """
    owner = _station_owner(vmap.directions, r_site_to_station, regions)  # (D,)
    cos_pos = np.maximum(vmap.facet_normals @ vmap.directions.T, 0.0)  # (F, D)
    facet_w = vmap.facet_shares[:, None] * vmap.vis * cos_pos  # (F, D)
    surf_w = np.add.reduceat(facet_w, vmap.facet_start[:-1], axis=0)  # (S, D)
    rows: list[FloatArray] = []
    for i in range(surf_w.shape[0]):
        fallback: FloatArray | None = None
        if not np.any(surf_w[i] > 0.0):
            lo, hi = int(vmap.facet_start[i]), int(vmap.facet_start[i + 1])
            fallback = np.sum(vmap.facet_shares[lo:hi, None] * cos_pos[lo:hi], axis=0)  # (D,)
        rows.append(_split(surf_w[i], fallback, owner, len(regions)))
    return np.array(rows, dtype=np.float64).reshape(surf_w.shape[0], len(regions) + 1)
