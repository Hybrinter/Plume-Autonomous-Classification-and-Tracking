"""Reference loads of the resolved graph and rules G8 and E3 (spec 5.9, 5.14).

For each point (frame, beta) of ``reference_loads`` and each surface (payload and near):
the orbit-mean incident power per band (W = mean flux x net area), the same with nothing
in the way (``incident_clear``), and the power the surface absorbs at each life with
reflections (R11: solar band = direct + albedo with absorptances, infrared band = Earth
infrared with emittances).

Rules:
    - G8 (ERROR): an ``incident`` band above its ``incident_clear`` by more than
      ``G8_REL`` (1e-9) relative plus ``G8_ABS`` (1e-12 W). By construction (every weight
      is in [0, 1]) the difference is at most rounding, about 1e-15 relative; the allowance
      covers that and the summation order of the matrix products. No input can raise it;
      it guards the code.
    - E3 (ERROR, raised by the builder): absorbed plus lost differs from incident by more
      than ``E3_REL`` (1e-9) relative per band; ``RefOut.worst`` holds the largest value.

Solar value of a flux set (``flux_params``): the explicit ``solar_w_per_m2`` of the set
when the file writes one (0 included), else the largest (side ``HIGH``) or smallest (side
``LOW``) daily value over the mission window (``tcs.solar.window_extremes``).

The number of flux samples per orbit is ``LoadsConfig.flux_steps_per_orbit``, passed in by
the caller.

Classes: RefPoint, RefOut, RefContext. Functions: flux_params, g8_findings, reference_point.

Satisfies: spec 5.9 (reference_loads_w), rules G8, E3; notes R11.
"""

from dataclasses import dataclass

import numpy as np

from ..cases.envload import Frames, LoadView, incident_loads, orbit_mean
from ..geometry.place import PlacedGeometry
from ..inputs.graph_schema import Finish
from ..inputs.study_schema import Study
from ..solar import window_extremes
from ..types import EnvParams, Finding, FloatArray, Severity, Side
from .exchange import Exchange, Life, surface_optics, surface_shares
from .resolved import Bands, ReferenceLoad

G8_REL: float = 1e-9
G8_ABS: float = 1e-12
E3_REL: float = 1e-9
LIVES: tuple[Life, ...] = (Life.BOL, Life.EOL)


@dataclass(frozen=True, slots=True)
class RefPoint:
    """One frame of the reference loads. Fields: frames (Frames); attitude (str | None);
    orientation (int | None).
    """

    frames: Frames
    attitude: str | None
    orientation: int | None


def flux_params(study: Study, flux_id: str) -> EnvParams:
    """EnvParams of a flux set (see module notes for the solar value).

    Inputs: study (Study); flux_id (str): flux set id.
    Outputs: EnvParams: name, solar W/m2, albedo, OLR W/m2.
    Notes: raises KeyError for an unknown flux set (rule S4 reports it first).
    """
    fs = study.flux_sets[flux_id]
    solar = fs.solar_w_per_m2
    if solar is None:
        window = study.mission_window
        high, low = window_extremes(study.solar_constant_w_per_m2, window.start, window.end)
        solar = high if fs.side is Side.HIGH else low
    return EnvParams(fs.id, solar, fs.albedo, fs.olr_w_per_m2)


@dataclass(frozen=True, slots=True, eq=False)
class RefContext:
    """What every reference point of one placed geometry shares.

    Fields: placed (PlacedGeometry); exchange (Exchange): in the frame of the point;
    study (Study); finishes (tuple[str, ...]): finish id per placed surface; table
    (dict[str, Finish]): graph and environment finishes merged; flux_steps (int): flux
    samples per orbit.
    """

    placed: PlacedGeometry
    exchange: Exchange
    study: Study
    finishes: tuple[str, ...]
    table: dict[str, Finish]
    flux_steps: int


@dataclass(slots=True)
class RefOut:
    """Accumulator of reference loads. Fields: rows; findings; worst (E3 relative error)."""

    rows: list[ReferenceLoad]
    findings: list[Finding]
    worst: float


def g8_findings(obj: str, inc: FloatArray, clr: FloatArray, where: str) -> list[Finding]:
    """Rule G8 on one surface at one reference point.

    Inputs: obj (str): finding object; inc, clr (FloatArray, (3,)): incident and clear
    power, W, in the order solar, albedo, Earth infrared; where (str): the point in words.
    Outputs: list[Finding], one per band above ``clr (1 + G8_REL) + G8_ABS``.
    """
    bands = ("solar", "albedo", "earth_ir")
    out: list[Finding] = []
    for k in range(3):
        if inc[k] > clr[k] * (1.0 + G8_REL) + G8_ABS:
            message = (
                f"reference load {bands[k]} {inc[k]:.6g} W is above its incident_clear "
                f"{clr[k]:.6g} W at {where}; report this as a tool error."
            )
            out.append(Finding("G8", Severity.ERROR, obj, message))
    return out


def reference_point(
    acc: RefOut, ctx: RefContext, point: RefPoint, view: LoadView, beta: float, flux: str
) -> None:
    """Reference loads of one frame and beta (appends rows and findings to ``acc``).

    Inputs: acc (RefOut); ctx (RefContext); point (RefPoint); view (LoadView): of that
        frame; beta (float), deg; flux (str): flux set id.
    Outputs: None.
    Notes: ``absorbed`` holds one value per life (``bol``, ``eol``); the largest E3
        error of the two bands is kept in ``acc.worst``.
    """
    ex, study = ctx.exchange, ctx.study
    areas = ex.areas_m2
    loads = incident_loads(
        view,
        beta,
        flux_params(study, flux),
        ctx.flux_steps,
        study.orbit.albedo_sza_correction,
        True,
    )
    if loads.clear is None:
        raise ValueError("internal: clear loads missing")
    inc = np.array(orbit_mean(loads.incident)) * areas[None, :]  # np.ndarray[float64, (3, S)]
    clr = np.array(orbit_mean(loads.clear)) * areas[None, :]  # np.ndarray[float64, (3, S)]
    n_s = len(ex.ids)
    absorbed: dict[Life, FloatArray] = {}
    for life in LIVES:
        alpha, eps = surface_optics(ctx.finishes, ctx.table, life)
        total = np.zeros(n_s)  # np.ndarray[float64, (S,)]
        for power, a in ((inc[0] + inc[1], alpha), (inc[2], eps)):
            shares = power @ surface_shares(ex, a)  # np.ndarray[float64, (S + K,)]
            total += shares[:n_s]
            scale = max(float(np.sum(power)), 1e-300)
            acc.worst = max(acc.worst, abs(float(np.sum(shares)) - float(np.sum(power))) / scale)
        absorbed[life] = total
    where = f"beta {beta:g} deg, flux {flux}"
    for i, p in enumerate(ctx.placed.surfaces):
        acc.findings += g8_findings(p.obj, inc[:, i], clr[:, i], where)
        acc.rows.append(
            ReferenceLoad(
                flux=flux,
                attitude=point.attitude,
                orientation=point.orientation,
                beta_deg=beta,
                surface=p.surface.id,
                incident=Bands(float(inc[0, i]), float(inc[1, i]), float(inc[2, i])),
                incident_clear=Bands(float(clr[0, i]), float(clr[1, i]), float(clr[2, i])),
                absorbed={life.value.lower(): float(absorbed[life][i]) for life in LIVES},
            )
        )
