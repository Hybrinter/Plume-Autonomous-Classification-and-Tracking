"""Data classes of ``study.json`` (schema ``tcs-study/1``).

Non-obvious behaviour:
    - ``Coating.absorptance_bol`` / ``absorptance_eol`` are None when the file omits
      one; rule S5 reports that, so the loader does not fail on it.
    - ``guideline_c`` is stored in kelvin as ``Guideline.min_k`` / ``max_k``;
      ``min_temp_c`` of a coating as ``min_temp_k``.
    - A schedule is one data class with a kind: ``constant`` uses ``mode``;
      ``noon_window`` uses ``on_mode``, ``off_mode`` (default ``off``) and ``duty``.

Satisfies: spec 5.8 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass

from .graph_schema import Provenance


@dataclass(slots=True, frozen=True)
class Coating:
    """A candidate coating.

    Inputs:
        id (str); label (str | None); color (str | None): chart colour ``#rrggbb``;
        absorptance_bol, absorptance_eol (float | None); emittance (float);
        min_temp_k (float | None): adhesive limit; prov (Provenance).
    """

    id: str
    label: str | None
    color: str | None
    absorptance_bol: float | None
    absorptance_eol: float | None
    emittance: float
    min_temp_k: float | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Orbit:
    """Orbit settings.

    Inputs: altitude_m (float); albedo_sza_correction (bool); prov (Provenance).
    """

    altitude_m: float
    albedo_sza_correction: bool
    prov: Provenance


@dataclass(slots=True, frozen=True)
class FluxSet:
    """A hot or cold set of environment fluxes.

    Inputs: id (str); solar_w_per_m2, albedo, olr_w_per_m2 (float); prov (Provenance).
    """

    id: str
    solar_w_per_m2: float
    albedo: float
    olr_w_per_m2: float
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Guideline:
    """The provider's design recommendation for unpowered hardware.

    Inputs: min_k, max_k (float); prov (Provenance).
    """

    min_k: float
    max_k: float
    prov: Provenance


class ScheduleKind(enum.Enum):
    """Schedule kinds: ``constant`` and ``noon_window``."""

    CONSTANT = "CONSTANT"
    NOON_WINDOW = "NOON_WINDOW"


@dataclass(slots=True, frozen=True)
class Schedule:
    """A named power schedule built from the modes of the graph file.

    Inputs:
        id (str); kind (ScheduleKind);
        mode (str | None): constant schedules;
        on_mode, off_mode (str | None), duty (float | None): noon-window schedules;
        prov (Provenance).
    """

    id: str
    kind: ScheduleKind
    mode: str | None
    on_mode: str | None
    off_mode: str | None
    duty: float | None
    prov: Provenance

    def modes(self) -> tuple[str, ...]:
        """Modes this schedule uses.

        Outputs: tuple[str, ...] in the order mode / on_mode / off_mode.
        """
        names = (self.mode, self.on_mode, self.off_mode)
        return tuple(name for name in names if name is not None)


@dataclass(slots=True, frozen=True)
class Numerics:
    """Numerical settings.

    Inputs: rays_per_surface, ray_seed, visibility_directions,
        visibility_points_per_surface, flux_steps_per_orbit, cyclic_max_orbits (int);
        max_back_hit, cyclic_dt_s, cyclic_tol_k, transient_dt_s (float).
    Notes: visibility_points_per_surface must be ``36 k^2`` (36, 144, 324, ...; rule S5):
    ``k`` refines every sample layout of the visibility map (see
    ``tcs/geometry/sampling.py``). The steady solve uses the fixed tolerances of
    ``tcs/solve.py``; they are not a setting.
    """

    rays_per_surface: int
    ray_seed: int
    max_back_hit: float
    visibility_directions: int
    visibility_points_per_surface: int
    flux_steps_per_orbit: int
    cyclic_dt_s: float
    cyclic_tol_k: float
    cyclic_max_orbits: int
    transient_dt_s: float


@dataclass(slots=True, frozen=True)
class Study:
    """The whole study file.

    Inputs:
        source (str): file name; description (str);
        coatings (tuple[Coating, ...]); orbit (Orbit);
        flux_sets (dict[str, FluxSet]); space_temp_k (float);
        guideline (Guideline | None); schedules (dict[str, Schedule]);
        numerics (Numerics).
    """

    source: str
    description: str
    coatings: tuple[Coating, ...]
    orbit: Orbit
    flux_sets: dict[str, FluxSet]
    space_temp_k: float
    guideline: Guideline | None
    schedules: dict[str, Schedule]
    numerics: Numerics
