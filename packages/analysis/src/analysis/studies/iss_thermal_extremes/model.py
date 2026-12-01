"""Two-node transient thermal model of an ISS-attached payload.

Nodes:
  - Electronics (E): internal boxes and boards. Takes the dissipated power
    and the optional survival heater.
  - Shell (S): the enclosure. Its outer faces exchange heat with space.

E and S couple by a linear conductance G (bolts, straps, interface
fillers) plus an internal radiative term sigma * A_rad * (Te^4 - Ts^4),
where A_rad already includes the effective internal emittance.

A bare face absorbs alpha * (solar + albedo) + epsilon * Earth IR and
emits epsilon * sigma * Ts^4 to deep space. An MLI-covered face has a
massless outer layer with the face coating. Its temperature has a closed
form, (epsilon + e*) sigma Tm^4 = absorbed + e* sigma Ts^4, and the shell
loses e* sigma A (Ts^4 - Tm^4) through the blanket.

The survival heater is a proportional thermostat on E that saturates at
its rated power: Q = clip(P_max (T_set - Te) / band, 0, P_max). This keeps
the right-hand side continuous so fixed-step RK4 stays accurate.

The periodic orbit is found by shooting: solve x0 = Phi(x0) for the
one-orbit flow map Phi with scipy fsolve. This avoids marching tens of
orbits when the time constant is many orbits long.

Contains:
  - ThermalMass / Face / Heater / PayloadModel / DesignCase: inputs.
  - OrbitHistory: one converged orbit (time series and extremes).
  - simulate_orbit: periodic steady-state orbit for one case.
  - cooldown_time_s: time for the electronics to reach a limit.
  - march_orbits: multi-orbit transient from a start state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import fsolve

from analysis.studies.iss_thermal_extremes.coatings import Coating
from analysis.studies.iss_thermal_extremes.environment import (
    OrbitEnvironment,
    Vec3,
    in_eclipse,
    incident_flux,
    period_s,
)

SIGMA_W_M2_K4: float = 5.670374419e-8


@dataclass(frozen=True, slots=True)
class ThermalMass:
    """Lumped heat capacity of one node.

    Attributes:
        mass_kg: Node mass, kg.
        cp_j_kg_k: Mass-averaged specific heat, J/(kg K).
    """

    mass_kg: float
    cp_j_kg_k: float

    @property
    def capacity_j_k(self) -> float:
        """Return the heat capacity m * cp, J/K."""
        return self.mass_kg * self.cp_j_kg_k


@dataclass(frozen=True, slots=True)
class Face:
    """One outer face of the shell.

    Attributes:
        name: Face label, for example ``+zenith``.
        area_m2: Face area, m^2.
        normal: Outward unit normal in LVLH (zenith, ram, orbit-normal).
        coating: Outer finish (bare face) or MLI outer-layer finish.
        mli_e_star: MLI effective emittance, or None for a bare face.
    """

    name: str
    area_m2: float
    normal: Vec3
    coating: Coating
    mli_e_star: float | None


@dataclass(frozen=True, slots=True)
class Heater:
    """Proportional survival heater on the electronics node.

    Attributes:
        max_w: Rated heater power, W. Zero disables the heater.
        setpoint_k: Temperature at which heater output reaches zero, K.
        band_k: Proportional band, K. Full power at setpoint - band.
    """

    max_w: float
    setpoint_k: float
    band_k: float


@dataclass(frozen=True, slots=True)
class PayloadModel:
    """Two-node payload description.

    Attributes:
        electronics: Electronics node heat capacity.
        shell: Shell node heat capacity.
        faces: Outer faces of the shell.
        g_cond_w_k: Linear conductance E to S, W/K.
        a_rad_int_m2: Internal radiative coupling area times effective
            emittance, m^2.
        heater: Survival heater on E.
    """

    electronics: ThermalMass
    shell: ThermalMass
    faces: tuple[Face, ...]
    g_cond_w_k: float
    a_rad_int_m2: float
    heater: Heater


@dataclass(frozen=True, slots=True)
class DesignCase:
    """One thermal design point.

    Attributes:
        name: Case label.
        env: Orbit and radiative environment.
        end_of_life: True uses EOL solar absorptance.
        power_sunlit_w: Electronics dissipation in sunlight, W.
        power_eclipse_w: Electronics dissipation in eclipse, W.
        heater_enabled: True lets the survival heater run.
    """

    name: str
    env: OrbitEnvironment
    end_of_life: bool
    power_sunlit_w: float
    power_eclipse_w: float
    heater_enabled: bool


@dataclass(slots=True)
class OrbitHistory:
    """One converged periodic orbit.

    Attributes:
        t_s: Time from orbit noon, s.  # np.ndarray[float64, (N,)]
        te_k: Electronics temperature, K.  # np.ndarray[float64, (N,)]
        ts_k: Shell temperature, K.  # np.ndarray[float64, (N,)]
        heater_w: Heater output, W.  # np.ndarray[float64, (N,)]
        eclipse: True in shadow.  # np.ndarray[bool, (N,)]
        converged: True when the shooting solve met its tolerance.
    """

    t_s: np.ndarray
    te_k: np.ndarray
    ts_k: np.ndarray
    heater_w: np.ndarray
    eclipse: np.ndarray
    converged: bool

    @property
    def te_min_k(self) -> float:
        """Return the minimum electronics temperature, K."""
        return float(np.min(self.te_k))

    @property
    def te_max_k(self) -> float:
        """Return the maximum electronics temperature, K."""
        return float(np.max(self.te_k))

    @property
    def heater_avg_w(self) -> float:
        """Return the orbit-average heater power, W."""
        return float(np.mean(self.heater_w))


@dataclass(slots=True)
class _Loads:
    """Precomputed per-half-step environment loads for one orbit.

    Attributes:
        bare_abs_w: Total absorbed environment power on bare faces, W (2N+1).
        bare_eps_a_m2: Sum of epsilon * A over bare faces, m^2.
        mli_abs_w: Absorbed power on each MLI outer layer, W (2N+1 x M).
        mli_eps_a_m2: epsilon * A of each MLI outer layer, m^2.
        mli_estar_a_m2: e* * A of each MLI face, m^2.
        power_w: Electronics dissipation, W (2N+1).

    Notes:
        Plain float lists, not arrays: the RK4 loop indexes single values,
        and Python floats are several times faster than numpy scalars there.
        eclipse: Shadow flag.
    """

    bare_abs_w: list[float]
    bare_eps_a_m2: float
    mli_abs_w: list[list[float]]
    mli_eps_a_m2: list[float]
    mli_estar_a_m2: list[float]
    power_w: list[float]
    eclipse: np.ndarray  # np.ndarray[bool, (2N+1,)]


def _build_loads(model: PayloadModel, case: DesignCase, n_steps: int) -> _Loads:
    """Precompute environment loads on the half-step time grid.

    Args:
        model: Payload description.
        case: Design case.
        n_steps: RK4 steps per orbit.

    Returns:
        _Loads on 2 * n_steps + 1 grid points.
    """
    n_grid = 2 * n_steps + 1
    theta = np.linspace(0.0, 2.0 * math.pi, n_grid)
    bare = [f for f in model.faces if f.mli_e_star is None]
    mli = [f for f in model.faces if f.mli_e_star is not None]
    bare_abs = np.zeros(n_grid)
    mli_abs = np.zeros((n_grid, len(mli)))
    ecl = np.zeros(n_grid, dtype=bool)
    for k, th in enumerate(theta):
        ecl[k] = in_eclipse(case.env, float(th))
        for face in bare:
            bare_abs[k] += _absorbed(face, case, float(th))
        for j, face in enumerate(mli):
            mli_abs[k, j] = _absorbed(face, case, float(th))
    power = np.where(ecl, case.power_eclipse_w, case.power_sunlit_w)
    return _Loads(
        bare_abs_w=[float(v) for v in bare_abs],
        bare_eps_a_m2=sum(f.coating.epsilon * f.area_m2 for f in bare),
        mli_abs_w=[[float(v) for v in row] for row in mli_abs],
        mli_eps_a_m2=[f.coating.epsilon * f.area_m2 for f in mli],
        mli_estar_a_m2=[(f.mli_e_star or 0.0) * f.area_m2 for f in mli],
        power_w=[float(v) for v in power],
        eclipse=ecl,
    )


def _absorbed(face: Face, case: DesignCase, theta_rad: float) -> float:
    """Return the environment power absorbed by one face's outer surface.

    Args:
        face: Face description.
        case: Design case (environment and life point).
        theta_rad: Orbit angle from orbit noon, rad.

    Returns:
        Absorbed power, W.
    """
    q = incident_flux(case.env, face.normal, theta_rad)
    alpha = face.coating.alpha(case.end_of_life)
    eps = face.coating.epsilon
    return face.area_m2 * (alpha * (q.solar_w_m2 + q.albedo_w_m2) + eps * q.earth_ir_w_m2)


def _heater_w(model: PayloadModel, case: DesignCase, te_k: float) -> float:
    """Return the proportional survival heater output.

    Args:
        model: Payload description.
        case: Design case (heater enable).
        te_k: Electronics temperature, K.

    Returns:
        Heater power, W.
    """
    h = model.heater
    if not case.heater_enabled or h.max_w <= 0.0:
        return 0.0
    frac = (h.setpoint_k - te_k) / h.band_k
    return h.max_w * min(1.0, max(0.0, frac))


def _rhs(
    model: PayloadModel, case: DesignCase, loads: _Loads, k: int, x: tuple[float, float]
) -> tuple[float, float]:
    """Return dT/dt for both nodes at half-step grid index k.

    Args:
        model: Payload description.
        case: Design case.
        loads: Precomputed loads.
        k: Half-step grid index.
        x: State (Te, Ts), K.

    Returns:
        Derivative (dTe/dt, dTs/dt), K/s.
    """
    te, ts = x
    q_es = model.g_cond_w_k * (te - ts) + SIGMA_W_M2_K4 * model.a_rad_int_m2 * (te**4 - ts**4)
    q_in_e = loads.power_w[k] + _heater_w(model, case, te)
    ts4 = ts**4
    q_bare = loads.bare_abs_w[k] - SIGMA_W_M2_K4 * loads.bare_eps_a_m2 * ts4
    q_mli = 0.0
    for q_abs, eps_a, es_a in zip(loads.mli_abs_w[k], loads.mli_eps_a_m2, loads.mli_estar_a_m2):
        tm4 = (q_abs + es_a * SIGMA_W_M2_K4 * ts4) / ((eps_a + es_a) * SIGMA_W_M2_K4)
        q_mli -= es_a * SIGMA_W_M2_K4 * (ts4 - tm4)
    d_te = (q_in_e - q_es) / model.electronics.capacity_j_k
    d_ts = (q_es + q_bare + q_mli) / model.shell.capacity_j_k
    return (d_te, d_ts)


def _march(
    model: PayloadModel, case: DesignCase, loads: _Loads, dt: float, x0: np.ndarray
) -> np.ndarray:
    """Integrate one orbit with fixed-step RK4.

    Args:
        model: Payload description.
        case: Design case.
        loads: Precomputed loads on the half-step grid.
        dt: Step, s.
        x0: Initial state [Te, Ts], K.  # np.ndarray[float64, (2,)]

    Returns:
        States at each full step.  # np.ndarray[float64, (N+1, 2)]
    """
    n_steps = (len(loads.power_w) - 1) // 2
    out = np.empty((n_steps + 1, 2))
    te, ts = float(x0[0]), float(x0[1])
    out[0] = (te, ts)
    h = 0.5 * dt
    for i in range(n_steps):
        k = 2 * i
        a1, b1 = _rhs(model, case, loads, k, (te, ts))
        a2, b2 = _rhs(model, case, loads, k + 1, (te + h * a1, ts + h * b1))
        a3, b3 = _rhs(model, case, loads, k + 1, (te + h * a2, ts + h * b2))
        a4, b4 = _rhs(model, case, loads, k + 2, (te + dt * a3, ts + dt * b3))
        te += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        ts += dt / 6.0 * (b1 + 2.0 * b2 + 2.0 * b3 + b4)
        out[i + 1] = (te, ts)
    return out


def simulate_orbit(
    model: PayloadModel, case: DesignCase, dt_s: float = 10.0, tol_k: float = 1.0e-3
) -> OrbitHistory:
    """Return the periodic steady-state orbit for one design case.

    Args:
        model: Payload description.
        case: Design case.
        dt_s: Target RK4 step, s. Rounded so an orbit is a whole number of steps.
        tol_k: Allowed mismatch between start and end state, K.

    Returns:
        OrbitHistory over one orbit starting at orbit noon.

    Notes:
        The initial guess is the orbit-average radiative equilibrium of the
        shell, which keeps fsolve inside the physical basin. If fsolve
        stalls, the reported orbit is still the last march and converged is
        False.
    """
    period = period_s(case.env)
    n_steps = max(1, round(period / dt_s))
    dt = period / n_steps
    loads = _build_loads(model, case, n_steps)
    guess = _initial_guess(model, loads)

    def residual(x0: np.ndarray) -> np.ndarray:
        """Return one-orbit state change for the shooting solve."""
        traj = _march(model, case, loads, dt, x0)
        return np.asarray(traj[-1] - traj[0], dtype=np.float64)

    x_star = np.asarray(fsolve(residual, guess, xtol=1.0e-9), dtype=np.float64)
    traj = _march(model, case, loads, dt, x_star)
    converged = bool(np.max(np.abs(traj[-1] - traj[0])) < tol_k)
    t = np.linspace(0.0, period, n_steps + 1)
    heater = np.array([_heater_w(model, case, float(te)) for te in traj[:, 0]])
    return OrbitHistory(
        t_s=t,
        te_k=traj[:, 0].copy(),
        ts_k=traj[:, 1].copy(),
        heater_w=heater,
        eclipse=loads.eclipse[::2].copy(),
        converged=converged,
    )


def cooldown_time_s(
    model: PayloadModel,
    case: DesignCase,
    x0: tuple[float, float],
    limit_k: float,
    max_orbits: int = 100,
    dt_s: float = 30.0,
) -> float:
    """Return the time for the electronics to fall to a limit from a start state.

    Args:
        model: Payload description.
        case: Design case to march in (normally cold, unpowered).
        x0: Start state (Te, Ts) at orbit noon, K.
        limit_k: Electronics temperature limit, K.
        max_orbits: Give up after this many orbits.
        dt_s: Target RK4 step, s.

    Returns:
        Time to reach the limit, s. Infinity when the limit is not reached
        within max_orbits.

    Notes:
        This is the meaningful cold-unpowered metric: with no internal
        power, the periodic orbit settles at the environment sink
        temperature whatever the insulation, so insulation and thermal
        mass only buy time.
    """
    period = period_s(case.env)
    n_steps = max(1, round(period / dt_s))
    dt = period / n_steps
    loads = _build_loads(model, case, n_steps)
    x = np.array(x0, dtype=np.float64)
    for orbit in range(max_orbits):
        traj = _march(model, case, loads, dt, x)
        below = np.nonzero(traj[:, 0] <= limit_k)[0]
        if below.size:
            return orbit * period + float(below[0]) * dt
        x = traj[-1]
    return math.inf


def march_orbits(
    model: PayloadModel,
    case: DesignCase,
    x0: tuple[float, float],
    n_orbits: int,
    dt_s: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a multi-orbit transient from a start state.

    Args:
        model: Payload description.
        case: Design case to march in.
        x0: Start state (Te, Ts) at orbit noon, K.
        n_orbits: Number of whole orbits to march.
        dt_s: Target RK4 step, s.

    Returns:
        (t_s, states): time, s  # np.ndarray[float64, (M,)]
        and (Te, Ts), K  # np.ndarray[float64, (M, 2)]
    """
    period = period_s(case.env)
    n_steps = max(1, round(period / dt_s))
    dt = period / n_steps
    loads = _build_loads(model, case, n_steps)
    x = np.array(x0, dtype=np.float64)
    chunks = [x[np.newaxis, :]]
    for _ in range(n_orbits):
        traj = _march(model, case, loads, dt, x)
        chunks.append(traj[1:])
        x = traj[-1]
    states = np.concatenate(chunks)
    return np.arange(states.shape[0]) * dt, states


def _initial_guess(model: PayloadModel, loads: _Loads) -> np.ndarray:
    """Return an orbit-average equilibrium guess for [Te, Ts].

    Args:
        model: Payload description.
        loads: Precomputed loads.

    Returns:
        Initial state [Te, Ts], K.  # np.ndarray[float64, (2,)]

    Notes:
        MLI faces are treated as bare faces with emittance e* for the guess.
        Heater power is ignored; the guess is floored at 150 K.
    """
    p_avg = float(np.mean(loads.power_w))
    q_in = float(np.mean(loads.bare_abs_w)) + p_avg
    eps_a = loads.bare_eps_a_m2 + sum(loads.mli_estar_a_m2)
    ts = max(150.0, (q_in / max(eps_a * SIGMA_W_M2_K4, 1.0e-12)) ** 0.25)
    g = model.g_cond_w_k + 4.0 * SIGMA_W_M2_K4 * model.a_rad_int_m2 * ts**3
    te = ts + p_avg / max(g, 1.0e-9)
    return np.array([te, ts])
