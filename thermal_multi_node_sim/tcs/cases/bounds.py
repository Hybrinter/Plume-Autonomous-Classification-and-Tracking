"""Solve 1: the hot and the cold bound case of one flux set (spec 3.1).

A bound case is a steady state with constant loads that are at least (hot) or at most
(cold) the loads of every instant of the orbit, with the constant power of one mode. The
network is monotone (conduction and radiation only), so the hot bound is at or above and
the cold bound at or below every repeating orbit of the same configuration.

Non-obvious behaviour:
    - Hot envelope. For each beta of the search and each life (``BOL``, ``EOL``) the bands
      come from ``Assembler.flux_bands``. The integrator weights the direct solar of a
      sample by the sunlit part of its interval (``sunlit_fraction``); the envelope undoes
      that weight where the sample itself is sunlit (``solar / lit``; the band is linear
      in the weight, and ``lit >= 0.5`` there, since a sunlit sample centre lies outside
      the umbra and so at least half of its interval does), and keeps the weighted value
      elsewhere. The sample total is that solar plus albedo plus Earth infrared; the
      envelope load of a node is its own maximum over samples, betas and lives. It is
      never below the load the integrator uses at any sample, and the loads of the
      schedule between flux samples are linear interpolations, so it is never below them
      either.
    - Both lives are searched: a lower absorptance reflects more sunlight onto the
      neighbours, so the end-of-life loads are not the largest on every node.
    - Cold loads: the Earth infrared band only (constant over the orbit for a fixed
      attitude, independent of beta and life); solar and albedo are zero. The value is
      the smallest over the samples at beta 0 and ``BOL``, so it is a lower bound even if
      the band varies by rounding.
    - The boundary temperatures follow the side of ``point.flux`` (``Assembler.network``).
    - ``point.beta_deg`` and ``point.life`` are ignored; ``point.schedule`` is not used.

Classes: HotEnvelope, ColdLoads, BoundSolve.
Functions: envelope_samples, hot_envelope, cold_loads, solve_hot_bound, solve_cold_bound,
bound_fluxes.

Satisfies: spec 3.1, 9 (Bracket, Envelope, Energy).
"""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..inputs.study_schema import Study
from ..orbit import sunlit_fraction
from ..settings import Configs
from ..types import BoolArray, FloatArray, Life, Side
from .assemble import Assembler, Problem
from .point import Point
from .steady import SteadyBranch, steady_branches

IntArray = npt.NDArray[np.int64]
LIVES: tuple[Life, ...] = (Life.BOL, Life.EOL)


@dataclass(frozen=True, slots=True, eq=False)
class HotEnvelope:
    """The envelope loads of one flux set.

    Inputs (fields):
        flux (str): flux set id.
        loads_w (FloatArray (N,)): envelope load of each node, W (power excluded).
        beta_deg (FloatArray (N,)): beta of each node's maximum, deg.
        sample (IntArray (N,)): flux sample index of each node's maximum.
        angle_deg (FloatArray (N,)): orbit angle of that sample from orbit noon,
            ``360 k / T``, deg.
        life (tuple[Life, ...]): life of each node's maximum.
        envelope_total_w (float): sum of the envelope loads over the diffusion nodes, W.
        instant_total_w (float): the largest total load of one instant (sum over the
            diffusion nodes of the sample total) over samples, betas and lives, W.
        e3_error (float): the worst E3 error of the bands searched.
    """

    flux: str
    loads_w: FloatArray  # np.ndarray[float64, (N,)]
    beta_deg: FloatArray  # np.ndarray[float64, (N,)]
    sample: IntArray  # np.ndarray[int64, (N,)]
    angle_deg: FloatArray  # np.ndarray[float64, (N,)]
    life: tuple[Life, ...]
    envelope_total_w: float
    instant_total_w: float
    e3_error: float


@dataclass(frozen=True, slots=True, eq=False)
class ColdLoads:
    """The loads of a cold bound of one flux set.

    Inputs (fields): flux (str); loads_w (FloatArray (N,)): Earth infrared load of each
        node, W; e3_error (float).
    """

    flux: str
    loads_w: FloatArray  # np.ndarray[float64, (N,)]
    e3_error: float


@dataclass(frozen=True, slots=True, eq=False)
class BoundSolve:
    """One solved bound case of one flux set.

    Inputs (fields):
        flux (str): flux set id.
        env_loads_w (FloatArray (N,)): constant environment loads, W (power excluded;
            ``problem.mean_loads_w`` holds them with the mode power).
        envelope (HotEnvelope | None): the envelope record (hot bound only).
        problem (Problem): the steady problem (no schedule).
        branches (tuple[SteadyBranch, ...]): steady branches; each E1 imbalance uses the
            bound loads.
    """

    flux: str
    env_loads_w: FloatArray  # np.ndarray[float64, (N,)]
    envelope: HotEnvelope | None
    problem: Problem
    branches: tuple[SteadyBranch, ...]


def envelope_samples(
    solar: FloatArray,
    albedo: FloatArray,
    earth_ir: FloatArray,
    sunlit: BoolArray,
    lit: FloatArray,
) -> FloatArray:
    """Sample totals of the envelope: direct solar at weight 1 where the sample is sunlit.

    Inputs: solar, albedo, earth_ir (FloatArray (T, N)): bands of ``flux_bands``, W;
        sunlit (BoolArray (T,)): sample flag; lit (FloatArray (T,)): ``sunlit_fraction``.
    Outputs: FloatArray (T, N), W: ``solar / lit + albedo + earth_ir`` where sunlit, else
        ``solar + albedo + earth_ir``.
    """
    scale = np.ones_like(lit)  # np.ndarray[float64, (T,)]
    np.divide(1.0, lit, out=scale, where=sunlit & (lit > 0.0))
    out: FloatArray = solar * scale[:, None] + albedo + earth_ir
    return out


def _diffusion(asm: Assembler, point: Point) -> BoolArray:
    """True for the diffusion nodes of the network of a point. Outputs: BoolArray (N,)."""
    return np.array([not n.boundary for n in asm.network(point).nodes], dtype=np.bool_)


def hot_envelope(asm: Assembler, point: Point, betas: Sequence[float]) -> HotEnvelope:
    """Envelope loads of the flux set of a point (see module notes).

    Inputs: asm (Assembler); point (Point): environment, pose, attitude or orientation
        and flux set; betas (Sequence[float]): betas of the search, deg, at least one.
    Outputs: HotEnvelope.
    Notes: ties keep the first maximum in the order betas, lives, samples.
    """
    if not betas:
        raise ValueError("the hot envelope needs at least one beta")
    n = len(asm.names)
    altitude = asm.setup.study.orbit.altitude_m
    diffusion = _diffusion(asm, point)  # np.ndarray[bool, (N,)]
    best = np.full(n, -np.inf)  # np.ndarray[float64, (N,)]
    beta_of = np.zeros(n, dtype=np.float64)  # np.ndarray[float64, (N,)]
    sample_of = np.zeros(n, dtype=np.int64)  # np.ndarray[int64, (N,)]
    life_of: list[Life] = [Life.BOL] * n
    instant = -np.inf
    e3 = 0.0
    n_t = 1
    for beta in betas:
        for life in LIVES:
            p = dataclasses.replace(point, beta_deg=float(beta), life=life)
            _, solar, albedo, earth_ir, e3_p = asm.flux_bands(p)
            sunlit = asm.incident(p).incident.sunlit  # np.ndarray[bool, (T,)]
            n_t = solar.shape[0]
            lit = sunlit_fraction(float(beta), altitude, n_t)  # np.ndarray[float64, (T,)]
            total = envelope_samples(solar, albedo, earth_ir, sunlit, lit)  # (T, N)
            k = np.argmax(total, axis=0)  # np.ndarray[int64, (N,)]
            value = total[k, np.arange(n)]  # np.ndarray[float64, (N,)]
            better = value > best
            best = np.where(better, value, best)
            beta_of = np.where(better, float(beta), beta_of)
            sample_of = np.where(better, k, sample_of)
            life_of = [life if b else old for b, old in zip(better, life_of, strict=True)]
            instant = max(instant, float(np.max(total[:, diffusion].sum(axis=1))))
            e3 = max(e3, e3_p)
    return HotEnvelope(
        flux=point.flux,
        loads_w=best,
        beta_deg=beta_of,
        sample=sample_of.astype(np.int64),
        angle_deg=360.0 * sample_of / n_t,
        life=tuple(life_of),
        envelope_total_w=float(np.sum(best[diffusion])),
        instant_total_w=instant,
        e3_error=e3,
    )


def cold_loads(asm: Assembler, point: Point) -> ColdLoads:
    """Loads of the cold bound of the flux set of a point (see module notes).

    Inputs: asm (Assembler); point (Point). Outputs: ColdLoads.
    """
    p = dataclasses.replace(point, beta_deg=0.0, life=Life.BOL)
    _, _, _, earth_ir, e3 = asm.flux_bands(p)
    return ColdLoads(flux=point.flux, loads_w=np.min(earth_ir, axis=0), e3_error=e3)


def solve_hot_bound(
    asm: Assembler, point: Point, betas: Sequence[float], mode: str, configs: Configs
) -> BoundSolve:
    """Hot bound case of the flux set of a point.

    Inputs: asm (Assembler); point (Point); betas (Sequence[float]), deg; mode (str):
        graph power mode; configs (Configs): ``steady`` is used.
    Outputs: BoundSolve.
    """
    env = hot_envelope(asm, point, betas)
    problem = asm.steady_problem(point, env.loads_w, mode, env.e3_error)
    branches = steady_branches(problem, configs.steady)
    return BoundSolve(point.flux, env.loads_w, env, problem, branches)


def solve_cold_bound(asm: Assembler, point: Point, mode: str, configs: Configs) -> BoundSolve:
    """Cold bound case of the flux set of a point.

    Inputs: asm (Assembler); point (Point); mode (str): graph power mode; configs
        (Configs): ``steady`` is used.
    Outputs: BoundSolve (``envelope`` None).
    """
    cold = cold_loads(asm, point)
    problem = asm.steady_problem(point, cold.loads_w, mode, cold.e3_error)
    branches = steady_branches(problem, configs.steady)
    return BoundSolve(point.flux, cold.loads_w, None, problem, branches)


def bound_fluxes(study: Study, side: Side) -> tuple[str, ...]:
    """Flux set ids of one side in file order.

    Inputs: study (Study); side (Side). Outputs: tuple[str, ...].
    """
    return tuple(fid for fid, fs in study.flux_sets.items() if fs.side is side)
