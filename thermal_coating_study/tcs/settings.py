"""Numerical settings of the tool, one record per file of the ``configs/`` folder.

Non-obvious behaviour:
    - The records have no default values. Every value comes from a configuration file
      (``tcs.inputs.load_config``), so a setting cannot silently fall back to a constant
      in the code. Tests build them from the installed files.
    - Field names are the keys of the files, unchanged.
    - This module imports nothing from ``tcs``; it sits beside ``types`` at the bottom of
      the dependency order.

Classes:
    GeometryConfig: the trace settings (``geometry.json``).
    LoadsConfig: the flux sampling of the reference loads (``loads.json``).
    SteadyConfig: the Newton solve of a steady state (``steady.json``).
    IntegratorConfig: the Newton solve of a time step and BDF2 (``integrator.json``).
    OrbitConfig: the repeating orbit (``orbit.json``).
    TransientConfig: the transient and its stop rule (``transient.json``).
    ChecksConfig: the limits of the check rules (``checks.json``).
    Configs: all seven records.

Satisfies: spec 4.4 (thermal simulation redesign).
"""

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class GeometryConfig:
    """Settings of the geometry trace.

    Inputs (fields):
        rays_per_surface (int): rays traced per surface.
        ray_seed (int): seed of the ray generator.
        visibility_directions (int): directions of the sky visibility.
        visibility_points_per_surface (int): sample points per surface, ``36 k^2``.
        chunk_rays (int): rays per batch; does not change the result.
    """

    rays_per_surface: int
    ray_seed: int
    visibility_directions: int
    visibility_points_per_surface: int
    chunk_rays: int


@dataclass(slots=True, frozen=True)
class LoadsConfig:
    """Settings of the reference loads.

    Inputs (fields): flux_steps_per_orbit (int): flux samples per orbit.
    """

    flux_steps_per_orbit: int


@dataclass(slots=True, frozen=True)
class SteadyConfig:
    """Settings of the Newton solve of a steady state.

    Inputs (fields):
        residual_tol_w (float): largest node residual at convergence, W.
        max_step_k (float): largest temperature change of a node per iteration, K.
        max_iterations (int): iteration limit.
    """

    residual_tol_w: float
    max_step_k: float
    max_iterations: int


@dataclass(slots=True, frozen=True)
class IntegratorConfig:
    """Settings of the implicit time step (Newton) and of variable-step BDF2.

    Inputs (fields):
        residual_tol_w (float): largest node residual at convergence, W.
        step_tol_k (float): a Newton update below this ends a step as converged, K.
        max_step_k (float): largest temperature change of a node per iteration, K.
        max_iterations_per_step (int): Newton iteration limit of one step.
        max_split_depth (int): how often a failed step is halved before an error.
        bdf2_max_step_ratio (float): largest ``h_n / h_(n-1)`` that still uses BDF2;
            in [1, 1 + sqrt(2)).
    """

    residual_tol_w: float
    step_tol_k: float
    max_step_k: float
    max_iterations_per_step: int
    max_split_depth: int
    bdf2_max_step_ratio: float


@dataclass(slots=True, frozen=True)
class OrbitConfig:
    """Settings of the repeating orbit.

    Inputs (fields):
        dt_s (float): largest time step, s.
        tol_k (float): repeat tolerance, K.
        max_orbits (int): largest number of orbits to integrate.
    """

    dt_s: float
    tol_k: float
    max_orbits: int


@dataclass(slots=True, frozen=True)
class TransientConfig:
    """Settings of the transient and its stop rule.

    Inputs (fields):
        dt_s (float): largest time step, s.
        settle_tol_k (float): settling tolerance, K.
        settle_confirm_orbits (int): orbits within the tolerance before it stops.
        default_max_orbits (int): orbit limit when the case gives none.
    """

    dt_s: float
    settle_tol_k: float
    settle_confirm_orbits: int
    default_max_orbits: int


@dataclass(slots=True, frozen=True)
class ChecksConfig:
    """Limits of the check rules.

    Inputs (fields):
        max_back_hit (float): largest fraction of rays that hit a back face (G5).
        geometry_check_tol (float): tolerance of the geometry sums (G6, G7).
        energy_imbalance_max (float): largest relative energy imbalance (E1).
        mean_vs_steady_warn_k (float): orbit mean against steady state warning, K (E6).
        bound_tol_k (float): tolerance of the bound bracket, K (B1).
    """

    max_back_hit: float
    geometry_check_tol: float
    energy_imbalance_max: float
    mean_vs_steady_warn_k: float
    bound_tol_k: float


@dataclass(slots=True, frozen=True)
class Configs:
    """All settings of one run.

    Inputs (fields): geometry (GeometryConfig); loads (LoadsConfig); steady
        (SteadyConfig); integrator (IntegratorConfig); orbit (OrbitConfig); transient
        (TransientConfig); checks (ChecksConfig).
    """

    geometry: GeometryConfig
    loads: LoadsConfig
    steady: SteadyConfig
    integrator: IntegratorConfig
    orbit: OrbitConfig
    transient: TransientConfig
    checks: ChecksConfig
