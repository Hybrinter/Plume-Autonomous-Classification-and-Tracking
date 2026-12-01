"""Figures for the ISS thermal extremes study.

Contains:
  - plot_worst_orbits: worst hot orbit (eclipse shaded) and the worst
    cooldown transient after power loss, limits drawn.
  - plot_radiator_sweep: worst hot peak and cooldown time vs radiator
    area for several radiator coatings.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from analysis.lib import plot_style
from analysis.studies.iss_thermal_extremes.assumptions import C_TO_K, PayloadSpec
from analysis.studies.iss_thermal_extremes.coatings import Coating
from analysis.studies.iss_thermal_extremes.sweep import WorstCase

_COLOURS = (
    plot_style.C_BLUE,
    plot_style.C_ORANGE,
    plot_style.C_TEAL,
    plot_style.C_RED,
    plot_style.C_SKY,
)


def _shade_eclipse(ax: Axes, t_min: np.ndarray, eclipse: np.ndarray) -> None:
    """Shade eclipse spans on an axis.

    Args:
        ax: Target axis.
        t_min: Time, minutes.  # np.ndarray[float64, (N,)]
        eclipse: Shadow flag.  # np.ndarray[bool, (N,)]
    """
    if not np.any(eclipse):
        return
    shaded: list[bool] = eclipse.astype(bool).tolist()
    ax.fill_between(
        t_min, 0, 1, where=shaded, color="0.85", transform=ax.get_xaxis_transform(), zorder=0
    )


def plot_worst_orbits(
    spec: PayloadSpec,
    hot: WorstCase,
    cooldown: tuple[float, np.ndarray, np.ndarray],
    path: Path,
) -> Path:
    """Plot the worst hot orbit and the worst cooldown after power loss.

    Args:
        spec: Payload spec (limits).
        hot: Worst hot-powered orbit.
        cooldown: (beta_rad, t_s, states) for the worst cooldown, where
            states holds (Te, Ts) in K.  # np.ndarray[float64, (M, 2)]
        path: Output PNG path.

    Returns:
        The written path.
    """
    plot_style.apply()
    fig, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(12, 4.5))
    t_min = hot.orbit.t_s / 60.0
    _shade_eclipse(ax_h, t_min, hot.orbit.eclipse)
    ax_h.plot(t_min, hot.orbit.te_k - C_TO_K, color=plot_style.C_BLUE, label="electronics")
    ax_h.plot(t_min, hot.orbit.ts_k - C_TO_K, color=plot_style.C_ORANGE, label="shell")
    ax_h.axhline(spec.op_max_k - C_TO_K, color=plot_style.C_RED, ls="--", label="op max")
    ax_h.set_title(f"Hot, powered, one orbit (beta {math.degrees(hot.beta_rad):+.0f} deg)")
    ax_h.set_xlabel("time from orbit noon [min] (grey = eclipse)")
    ax_h.set_ylabel("temperature [degC]")
    ax_h.legend(loc="best")
    beta, t_s, states = cooldown
    t_h = t_s / 3600.0
    ax_c.plot(t_h, states[:, 0] - C_TO_K, color=plot_style.C_BLUE, label="electronics")
    ax_c.plot(t_h, states[:, 1] - C_TO_K, color=plot_style.C_ORANGE, label="shell")
    ax_c.axhline(
        spec.survival_min_k - C_TO_K, color=plot_style.C_RED, ls="--", label="survival min"
    )
    ax_c.set_title(f"Cold, power lost at t = 0 (beta {math.degrees(beta):+.0f} deg)")
    ax_c.set_xlabel("time since power loss [h]")
    ax_c.set_ylabel("temperature [degC]")
    ax_c.legend(loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_radiator_sweep(
    spec: PayloadSpec,
    areas_m2: np.ndarray,
    results: list[tuple[Coating, np.ndarray, np.ndarray]],
    path: Path,
) -> Path:
    """Plot worst hot peak and cooldown time vs radiator area per coating.

    Args:
        spec: Payload spec (limits).
        areas_m2: Radiator areas, m^2.  # np.ndarray[float64, (K,)]
        results: (coating, hot_max_k, cooldown_s) per coating.
        path: Output PNG path.

    Returns:
        The written path.

    Notes:
        Cooldown values of infinity (limit never reached) are not drawn.
    """
    plot_style.apply()
    fig, (ax_h, ax_c) = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, (coating, hot, cool) in enumerate(results):
        c = _COLOURS[i % len(_COLOURS)]
        ax_h.plot(areas_m2, hot - C_TO_K, color=c, label=coating.key)
        finite = np.isfinite(cool)
        ax_c.plot(areas_m2[finite], cool[finite] / 3600.0, color=c, label=coating.key)
    ax_h.axhline(spec.op_max_k - C_TO_K, color=plot_style.C_RED, ls="--", label="op max")
    ax_h.set_xlabel("bare radiator area [m^2]")
    ax_h.set_ylabel("worst hot electronics peak [degC]")
    ax_h.set_title("Hot, powered: bigger radiator runs cooler")
    ax_h.legend(loc="best", fontsize=8)
    ax_c.set_xlabel("bare radiator area [m^2]")
    ax_c.set_ylabel("time to survival min after power loss [h]")
    ax_c.set_title("Cold, unpowered: bigger radiator cools faster")
    ax_c.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
