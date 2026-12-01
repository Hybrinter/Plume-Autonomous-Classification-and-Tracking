"""Payload spec and design-case assumptions for the ISS thermal extremes study.

EVERY PAYLOAD VALUE IN DEFAULT_SPEC IS A PLACEHOLDER. Do not read results
as design answers until each placeholder is replaced with a real spec.
The repo's existing configs are deliberately not used.

Environment values are first-order LEO hot/cold numbers. Replace them with
the ISS external-payload environment from the payload integrator when it
is available.

Geometry: a rectangular box held fixed in LVLH. One face carries a bare
radiator patch; the rest of that face and the other five faces are covered
in MLI (or left bare with the ``bare_coating`` finish when MLI is off).

Contains:
  - PayloadSpec: all payload inputs in SI units.
  - DEFAULT_SPEC: placeholder spec.
  - FACE_NORMALS: LVLH normals for the six box faces.
  - C_TO_K: Celsius-to-kelvin offset.
  - ISS_ALTITUDE_M, HOT_* / COLD_* environment constants, BETA_GRID_RAD.
  - face_area: area of one box face.
  - build_model: PayloadSpec -> PayloadModel.
  - with_radiator: spec copy with a different radiator.
  - hot_case / cold_case: DesignCase builders for one beta angle.
  - analysis_root / STUDY_DIR / OUT_DIR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from analysis.studies.iss_thermal_extremes.coatings import AZ93, BETA_CLOTH, Coating
from analysis.studies.iss_thermal_extremes.environment import OrbitEnvironment, Vec3
from analysis.studies.iss_thermal_extremes.model import (
    DesignCase,
    Face,
    Heater,
    PayloadModel,
    ThermalMass,
)

FACE_NORMALS: dict[str, Vec3] = {
    "+zenith": (1.0, 0.0, 0.0),
    "-zenith": (-1.0, 0.0, 0.0),
    "+ram": (0.0, 1.0, 0.0),
    "-ram": (0.0, -1.0, 0.0),
    "+normal": (0.0, 0.0, 1.0),
    "-normal": (0.0, 0.0, -1.0),
}


@dataclass(frozen=True, slots=True)
class PayloadSpec:
    """All payload inputs for the two-node model, SI units.

    Attributes:
        size_zenith_m: Box extent along zenith, m.
        size_ram_m: Box extent along ram, m.
        size_normal_m: Box extent along orbit normal, m.
        electronics_mass_kg: Mass of boxes and boards on node E, kg.
        electronics_cp_j_kg_k: Mean specific heat of node E, J/(kg K).
        shell_mass_kg: Enclosure mass on node S, kg.
        shell_cp_j_kg_k: Mean specific heat of node S, J/(kg K).
        g_cond_w_k: Conductance E to S, W/K.
        a_rad_int_m2: Internal radiative area times effective emittance, m^2.
        hot_power_sunlit_w: Dissipation in sunlight, hot case, W.
        hot_power_eclipse_w: Dissipation in eclipse, hot case, W.
        cold_power_sunlit_w: Dissipation in sunlight, cold case, W.
        cold_power_eclipse_w: Dissipation in eclipse, cold case, W.
        radiator_face: Key of FACE_NORMALS that carries the radiator.
        radiator_area_m2: Bare radiator area, m^2.
        radiator_coating: Radiator finish.
        mli_e_star: MLI effective emittance, or None for no MLI.
        bare_coating: Finish of non-radiator area (MLI outer layer if MLI).
        heater_max_w: Survival heater rating, W. Zero for none.
        heater_setpoint_k: Heater zero-output temperature, K.
        heater_band_k: Heater proportional band, K.
        op_min_k: Electronics minimum operating temperature, K.
        op_max_k: Electronics maximum operating temperature, K.
        survival_min_k: Electronics minimum non-operating temperature, K.
        survival_max_k: Electronics maximum non-operating temperature, K.
    """

    size_zenith_m: float
    size_ram_m: float
    size_normal_m: float
    electronics_mass_kg: float
    electronics_cp_j_kg_k: float
    shell_mass_kg: float
    shell_cp_j_kg_k: float
    g_cond_w_k: float
    a_rad_int_m2: float
    hot_power_sunlit_w: float
    hot_power_eclipse_w: float
    cold_power_sunlit_w: float
    cold_power_eclipse_w: float
    radiator_face: str
    radiator_area_m2: float
    radiator_coating: Coating
    mli_e_star: float | None
    bare_coating: Coating
    heater_max_w: float
    heater_setpoint_k: float
    heater_band_k: float
    op_min_k: float
    op_max_k: float
    survival_min_k: float
    survival_max_k: float


C_TO_K: float = 273.15

# PLACEHOLDER values. Replace each with the real payload spec.
DEFAULT_SPEC = PayloadSpec(
    size_zenith_m=0.30,
    size_ram_m=0.40,
    size_normal_m=0.40,
    electronics_mass_kg=8.0,
    electronics_cp_j_kg_k=900.0,
    shell_mass_kg=6.0,
    shell_cp_j_kg_k=900.0,
    g_cond_w_k=2.0,
    a_rad_int_m2=0.3,
    hot_power_sunlit_w=55.0,
    hot_power_eclipse_w=55.0,
    cold_power_sunlit_w=0.0,
    cold_power_eclipse_w=0.0,
    radiator_face="+zenith",
    radiator_area_m2=0.08,
    radiator_coating=AZ93,
    mli_e_star=0.03,
    bare_coating=BETA_CLOTH,
    heater_max_w=0.0,
    heater_setpoint_k=-20.0 + C_TO_K,
    heater_band_k=3.0,
    op_min_k=-10.0 + C_TO_K,
    op_max_k=50.0 + C_TO_K,
    survival_min_k=-30.0 + C_TO_K,
    survival_max_k=70.0 + C_TO_K,
)

ISS_ALTITUDE_M: float = 415.0e3

HOT_SOLAR_W_M2: float = 1414.0
HOT_ALBEDO: float = 0.40
HOT_OLR_W_M2: float = 260.0
COLD_SOLAR_W_M2: float = 1322.0
COLD_ALBEDO: float = 0.20
COLD_OLR_W_M2: float = 206.0

BETA_GRID_RAD: tuple[float, ...] = tuple(math.radians(b) for b in (-75, -50, -25, 0, 25, 50, 75))


def face_area(spec: PayloadSpec, face: str) -> float:
    """Return the area of one box face.

    Args:
        spec: Payload spec.
        face: Key of FACE_NORMALS.

    Returns:
        Face area, m^2.
    """
    if face.endswith("zenith"):
        return spec.size_ram_m * spec.size_normal_m
    if face.endswith("ram"):
        return spec.size_zenith_m * spec.size_normal_m
    return spec.size_zenith_m * spec.size_ram_m


def build_model(spec: PayloadSpec) -> PayloadModel:
    """Build the two-node model from a payload spec.

    Args:
        spec: Payload spec.

    Returns:
        PayloadModel with a bare radiator patch and MLI elsewhere.

    Raises:
        ValueError: If the radiator is larger than its face or the face key
            is unknown.
    """
    if spec.radiator_face not in FACE_NORMALS:
        raise ValueError(f"unknown radiator face {spec.radiator_face}")
    faces: list[Face] = []
    for key, normal in FACE_NORMALS.items():
        area = face_area(spec, key)
        if key == spec.radiator_face:
            if spec.radiator_area_m2 > area + 1.0e-12:
                raise ValueError("radiator area exceeds its face area")
            faces.append(
                Face(
                    key + " radiator",
                    spec.radiator_area_m2,
                    normal,
                    spec.radiator_coating,
                    None,
                )
            )
            area -= spec.radiator_area_m2
        if area > 1.0e-12:
            faces.append(Face(key, area, normal, spec.bare_coating, spec.mli_e_star))
    heater = Heater(spec.heater_max_w, spec.heater_setpoint_k, spec.heater_band_k)
    return PayloadModel(
        electronics=ThermalMass(spec.electronics_mass_kg, spec.electronics_cp_j_kg_k),
        shell=ThermalMass(spec.shell_mass_kg, spec.shell_cp_j_kg_k),
        faces=tuple(faces),
        g_cond_w_k=spec.g_cond_w_k,
        a_rad_int_m2=spec.a_rad_int_m2,
        heater=heater,
    )


def hot_case(spec: PayloadSpec, beta_rad: float) -> DesignCase:
    """Return the hot-powered design case at one beta angle.

    Args:
        spec: Payload spec (hot power schedule).
        beta_rad: Beta angle, rad.

    Returns:
        DesignCase with hot environment, EOL absorptance, heater off.
    """
    env = OrbitEnvironment(ISS_ALTITUDE_M, beta_rad, HOT_SOLAR_W_M2, HOT_ALBEDO, HOT_OLR_W_M2)
    return DesignCase(
        name=f"hot beta={math.degrees(beta_rad):+.0f} deg",
        env=env,
        end_of_life=True,
        power_sunlit_w=spec.hot_power_sunlit_w,
        power_eclipse_w=spec.hot_power_eclipse_w,
        heater_enabled=False,
    )


def cold_case(spec: PayloadSpec, beta_rad: float, heater_enabled: bool) -> DesignCase:
    """Return the cold-unpowered design case at one beta angle.

    Args:
        spec: Payload spec (cold power schedule).
        beta_rad: Beta angle, rad.
        heater_enabled: True lets the survival heater run.

    Returns:
        DesignCase with cold environment and BOL absorptance.
    """
    env = OrbitEnvironment(ISS_ALTITUDE_M, beta_rad, COLD_SOLAR_W_M2, COLD_ALBEDO, COLD_OLR_W_M2)
    return DesignCase(
        name=f"cold beta={math.degrees(beta_rad):+.0f} deg",
        env=env,
        end_of_life=False,
        power_sunlit_w=spec.cold_power_sunlit_w,
        power_eclipse_w=spec.cold_power_eclipse_w,
        heater_enabled=heater_enabled,
    )


def with_radiator(spec: PayloadSpec, area_m2: float, coating: Coating) -> PayloadSpec:
    """Return a copy of the spec with a different radiator.

    Args:
        spec: Base spec.
        area_m2: Radiator area, m^2.
        coating: Radiator finish.

    Returns:
        Modified PayloadSpec.
    """
    return replace(spec, radiator_area_m2=area_m2, radiator_coating=coating)


def analysis_root() -> Path:
    """Return the analysis workspace-member root (contains pyproject.toml).

    Returns:
        Path to packages/analysis/.

    Raises:
        RuntimeError: If this file is not under the analysis member.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "analysis").is_dir():
            return parent
    raise RuntimeError("could not find packages/analysis/ member root")


STUDY_DIR = analysis_root() / "iss_thermal_extremes"
OUT_DIR = STUDY_DIR / "outputs"
