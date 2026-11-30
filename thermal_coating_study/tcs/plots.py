"""Figures of the thermal coating decision study.

Every public ``*_figure`` function is pure: it takes table rows (``Mapping[str, str]``, one
CSV row each, exactly as ``csv.DictReader`` gives them) and returns a matplotlib
``Figure``. Nothing here reads or writes files; ``run_study.py plots`` does that.

Non-obvious points:
- Figures are built on ``matplotlib.figure.Figure`` directly (no pyplot), so no global
  figure state is kept and the ``Agg`` backend is never switched by a caller.
- One finish always has one color (``FINISH_COLORS``, Okabe-Ito hues checked for
  colour-vision separation). A design or finish set takes the color of its kickplate
  finish (``design_color``); BEST, WARM_BIASED and LOW_E_NONRADIATOR have their own hues.
  Neutral grays carry every other category (design lever against uncertain input, heat
  sinks), so a hue never means two things.
- Temperature maps use a blue-gray-red diverging scale whose gray midpoint is the limit
  being judged; margins use red (outside the limit) to blue (inside) about zero.
- No margin is applied anywhere. Values are the raw table values; "inf" imaging minutes
  are drawn at ``inf_min`` (the whole orbit, since the maps sit at beta 75 deg, full sun).
- Missing data never raises: a panel without rows says so in the panel.
- The cooldown and power-on tables hold threshold-crossing times, not histories; those
  figures join the tabulated states by straight lines and say so on the figure.
"""

import math
import textwrap
from collections.abc import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import (  # noqa: E402
    Colormap,
    LinearSegmentedColormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from matplotlib.typing import LineStyleType, RcKeyType  # noqa: E402

from .boundaries import FACILITY_ALLOWANCE_W, MOUNT_TEMP_COLD_C, MOUNT_TEMP_HOT_C  # noqa: E402
from .finishes import TAPE_ADHESIVE_MIN_C, get_finish  # noqa: E402
from .payload import LIMITS, DesignConfig, NodeLimits, camera_strap_g_w_per_k  # noqa: E402
from .studies import BASELINE_IMAGING_MIN, PERIOD_MIN  # noqa: E402
from .types import CORNER_NOMINAL  # noqa: E402

Row = Mapping[str, str]
FloatArray = npt.NDArray[np.float64]

# ---------------------------------------------------------------------------------------
# Style.
# ---------------------------------------------------------------------------------------
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
NEUTRAL_MID = "#f0efec"
ECLIPSE_FILL = "#d9d8d2"
IMAGING_FILL = "#f6e7c1"
LEVER_COLOR = "#3b3a38"
UNCERTAIN_COLOR = "#b4b2a9"

FINISH_COLORS: Mapping[str, str] = {
    "az93": "#0072b2",
    "silver_teflon_10mil": "#e69f00",
    "silver_teflon_5mil": "#56b4e9",
    "clear_anodize": "#009e73",
    "black_anodize": "#a8326e",
}
FINISH_LABELS: Mapping[str, str] = {
    "az93": "AZ-93",
    "silver_teflon_10mil": "Silver Teflon 10 mil",
    "silver_teflon_5mil": "Silver Teflon 5 mil",
    "clear_anodize": "Clear anodize",
    "black_anodize": "Black anodize",
    "polished_al": "Polished Al",
    "chromate": "Chromate conv.",
    "vda_tape": "VDA tape",
    "electroless_nickel": "Electroless Ni",
    "bare_copper": "Bare copper",
    "black_paint": "Black paint",
}
DESIGN_FINISH: Mapping[str, str] = {
    "BASELINE": "az93",
    "ST10": "silver_teflon_10mil",
    "ST5": "silver_teflon_5mil",
    "CLEAR_ANODIZE": "clear_anodize",
    "BLACK_ANODIZE_REF": "black_anodize",
}
DESIGN_OWN_COLORS: Mapping[str, str] = {
    "BEST": "#117733",
    "BEST_IMG23": "#117733",
    "WARM_BIASED": "#cc79a7",
    "LOW_E_NONRADIATOR": "#3b3a38",
    "BEST_HOT": "#d55e00",
    "BEST_BALANCED": "#cc79a7",
    "BEST_MIN_PLATE": "#6a3d9a",
    "BEST_STRAP_ASBUILT": "#3b3a38",
    "BEST_COATINGS_ONLY": "#8f8d86",
}
FALLBACK_COLOR = "#898781"
EXTRA_DESIGN_COLORS: tuple[str, ...] = ("#3b3a38", "#8f8d86", "#5b5a56")

DIVERGING: Colormap = LinearSegmentedColormap.from_list(
    "tcs_diverging",
    ["#0d366b", "#2a78d6", "#9ec5f4", NEUTRAL_MID, "#f2b1a1", "#d03b3b", "#7a1717"],
)
MARGIN_CMAP: Colormap = LinearSegmentedColormap.from_list(
    "tcs_margin",
    ["#7a1717", "#d03b3b", "#f2b1a1", NEUTRAL_MID, "#9ec5f4", "#2a78d6", "#0d366b"],
)

STYLE: dict[RcKeyType, object] = {
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 9.0,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": SURFACE,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.frameon": False,
    "legend.fontsize": 8.0,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "svg.fonttype": "none",
    "lines.linewidth": 1.8,
}
HALO: list[pe.AbstractPathEffect] = [pe.withStroke(linewidth=3.0, foreground=SURFACE)]

FIGURE_STEMS: tuple[str, ...] = (
    "fig01_decision_matrix",
    "fig02_kickplate_absorptance_emittance",
    "fig03_temperature_vs_beta",
    "fig04_orbit_histories",
    "fig05a_strap_vs_imaging",
    "fig05b_plate_area_vs_imaging",
    "fig05c_assembly_vs_cavity_emittance",
    "fig05d_mount_vs_facility",
    "fig06a_offfacility_cold_survival",
    "fig06b_offfacility_warm",
    "fig06c_attitude_beta_map",
    "fig06d_cooldown",
    "fig06e_tray_map",
    "fig07_heat_flows",
    "fig08_sensitivity_tornado",
    "fig09_first_power_on",
    "fig10a_search_hot_vs_plate",
    "fig10b_search_lever_effects",
    "fig10c_search_tradeoffs",
    "fig11_duty_curves",
    "fig12_sustainable_duty",
    "fig13a_duty_transients_governing_beta",
    "fig13b_duty_transients_beta0",
    "fig13c_duty_transients_beta75",
    "fig14a_cold_jetson_power",
    "fig14b_cold_histories",
    "fig15a_startup",
    "fig15b_beta_step",
)

# ---------------------------------------------------------------------------------------
# Nodes, components, cases and limits.
# ---------------------------------------------------------------------------------------
LENS_NODES: tuple[str, ...] = ("vis_lens_front", "vis_lens_barrel", "swir_lens")
NODE_LABELS: Mapping[str, str] = {
    "vis_lens_front": "Visible lens front",
    "vis_lens_barrel": "Visible lens barrel",
    "swir_lens": "SWIR lens",
    "vis_camera": "Visible camera",
    "swir_camera": "SWIR camera",
    "motor_stator": "Motor",
    "jetson": "Jetson die",
    "kick_port_jetson": "Port plate at Jetson",
}
COMPONENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Vis lens", ("vis_lens_front", "vis_lens_barrel")),
    ("SWIR lens", ("swir_lens",)),
    ("Vis cam", ("vis_camera",)),
    ("SWIR cam", ("swir_camera",)),
    ("Motor", ("motor_stator",)),
    ("Jetson", ("jetson", "kick_port_jetson")),
)
MATRIX_CASES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("B-HOT", "On-facility hot\n(B-HOT)", ("hot_operating",)),
    ("C-COLD", "On-facility cold\n(C-COLD)", ("cold_survival", "min_turn_on")),
    ("A-OFF", "Off-facility cold\n(A-OFF)", ("cold_survival",)),
    ("A-OFF-WARM", "Off-facility warm\n(A-OFF-WARM)", ("hot_operating",)),
)
EXTERIOR_FIELD_NODES: Mapping[str, tuple[str, ...]] = {
    "port_kickplate_finish": ("kick_port_jetson", "kick_port_rest"),
    "starboard_kickplate_finish": ("kick_stbd",),
    "backstop_finish": ("backstop",),
    "edge_finish": ("kick_port_jetson", "kick_port_rest", "kick_stbd", "backstop"),
    "cover_finish": ("cover",),
    "plate_finish": ("plate",),
    "jetson_outer_finish": ("jetson",),
    "motor_outer_finish": ("motor_stator",),
}
LEVER_VARIABLES: frozenset[str] = frozenset(
    {
        "port_kickplate_finish",
        "starboard_kickplate_finish",
        "backstop_finish",
        "edge_finish",
        "cover_finish",
        "plate_finish",
        "cavity_finish",
        "assembly_finish",
        "jetson_outer_finish",
        "motor_outer_finish",
        "camera_strap_g_w_per_k",
        "jetson_strap_g_w_per_k",
        "plate_exposed_area_m2",
        "heat_pipe",
        "lens_strap_switch",
        "mount_g_w_per_k",
        "imaging_min_per_orbit",
        "jetson_imaging_w",
        "jetson_idle_sun_w",
        "jetson_eclipse_w",
        "jetson_idle_w",
    }
)
VARIABLE_LABELS: Mapping[str, str] = {
    "port_kickplate_finish": "Port kickplate finish",
    "starboard_kickplate_finish": "Starboard kickplate finish",
    "backstop_finish": "Backstop finish",
    "edge_finish": "Plate edge finish",
    "cover_finish": "Lens cover finish",
    "plate_finish": "Mounting plate finish",
    "cavity_finish": "Cavity finish",
    "assembly_finish": "Imaging assembly finish",
    "jetson_outer_finish": "Jetson outer face finish",
    "motor_outer_finish": "Motor outer face finish",
    "camera_strap_g_w_per_k": "Camera strap G (W/K)",
    "jetson_strap_g_w_per_k": "Jetson strap G (W/K)",
    "plate_exposed_area_m2": "Exposed plate area (m^2)",
    "heat_pipe": "Heat pipe for Jetson strap",
    "lens_strap_switch": "Paraffin strap switch",
    "mount_g_w_per_k": "Mount G to facility (W/K)",
    "imaging_min_per_orbit": "Imaging min per orbit",
    "jetson_imaging_w": "Jetson power imaging (W)",
    "jetson_idle_sun_w": "Jetson idle power (W)",
    "jetson_eclipse_w": "Jetson eclipse power (W)",
    "jetson_idle_w": "Jetson idle power (W)",
    "finish_state": "Finish new / aged",
    "corner_absorptance": "Absorptance band",
    "corner_emittance": "Emittance band",
    "corner_joints": "Joint conductance band",
    "corner_links": "Link conductance band",
    "env_set": "Environment set",
    "hardware_sink_c": "Station hardware temp (C)",
    "starboard_blocked": "Starboard blockage",
    "blockage_set_research": "Blockage set (research)",
    "boundary_research": "Research boundary",
    "facility_c": "Facility temp (C)",
    "attitude": "ISS attitude",
    "pad_contact": "Gap pad contact",
    "lens_cover": "Lens cover fitted",
    "pose": "Assembly pose",
    "station_blocked": "Station blockage",
    "tray": "Transfer tray present",
    "tray_g_w_per_k": "Plate-to-tray G (W/K)",
    "tray_finish": "Tray finish",
}
FACE_SHORT: Mapping[str, str] = {
    "+x_cover": "+x cover",
    "-x_backstop": "-x backstop",
    "+y_starboard": "+y stbd",
    "-y_port": "-y port",
    "+z_aperture": "+z aperture",
    "-z_plate": "-z plate",
    "none": "-",
}


# ---------------------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------------------
def finish_color(finish: str) -> str:
    """Return the fixed color of a finish key.

    Inputs: finish (str), a ``tcs.finishes`` key. Outputs: str, hex color (gray if the
    finish has no assigned hue).
    """
    return FINISH_COLORS.get(finish, FALLBACK_COLOR)


def design_color(design: str) -> str:
    """Return the color of a design or finish-set label.

    Inputs: design (str). Outputs: str, hex color.
    Notes: a finish-only design takes its kickplate finish color, so the same finish has
    the same color whether a figure is keyed by finish or by design. A design without an
    assigned hue (one added to the tables later) takes a neutral gray chosen from its name,
    so it keeps the same gray in every figure; line styles carry the distinction.
    """
    if design in DESIGN_FINISH:
        return finish_color(DESIGN_FINISH[design])
    if design in DESIGN_OWN_COLORS:
        return DESIGN_OWN_COLORS[design]
    return EXTRA_DESIGN_COLORS[sum(ord(c) for c in design) % len(EXTRA_DESIGN_COLORS)]


DESIGN_LINESTYLES: tuple[LineStyleType, ...] = (
    "-",
    (0, (5, 2)),
    (0, (1, 1.5)),
    (0, (6, 2, 1, 2)),
    (0, (3, 1, 1, 1, 1, 1)),
)


DESIGN_OWN_STYLES: Mapping[str, LineStyleType] = {
    "BEST_HOT": (0, (5, 2)),
    "BEST_MIN_PLATE": (0, (6, 2, 1, 2)),
    "BEST_BALANCED": (0, (3, 1, 1, 1, 1, 1)),
    "BEST_STRAP_ASBUILT": (0, (1, 1.5)),
    "BEST_COATINGS_ONLY": (0, (9, 3)),
}


def design_style(design: str) -> LineStyleType:
    """Return the line style of a design (secondary encoding next to its color).

    Inputs: design (str). Outputs: LineStyleType; the baseline is always solid.
    """
    if design == "BASELINE":
        return "-"
    if design in DESIGN_OWN_STYLES:
        return DESIGN_OWN_STYLES[design]
    return DESIGN_LINESTYLES[1 + sum(ord(c) for c in design) % (len(DESIGN_LINESTYLES) - 1)]


def design_label(design: str) -> str:
    """Return a short display label of a design or finish set.

    Inputs: design (str). Outputs: str.
    """
    if design in DESIGN_FINISH:
        fin = FINISH_LABELS[DESIGN_FINISH[design]]
        return f"{fin} (baseline)" if design == "BASELINE" else fin
    return design.replace("_", " ")


def num(text: str, inf_value: float = math.inf) -> float:
    """Parse one table cell as a float.

    Inputs: text (str); inf_value (float), returned for "inf".
    Outputs: float, NaN for an empty or non-numeric cell.
    """
    t = text.strip()
    if t in ("", "nan"):
        return math.nan
    if t == "inf":
        return inf_value
    try:
        return float(t)
    except ValueError:
        return math.nan


def _limit_c(node: str, kind: str) -> float:
    """Return a node limit in deg C.

    Inputs: node (str); kind (str), hot_operating, cold_survival or min_turn_on.
    Outputs: float, deg C (NaN if the node has no such limit).
    """
    lim: NodeLimits | None = LIMITS.get(node)
    if lim is None:
        return math.nan
    k = {
        "hot_operating": lim.hot_operating_k,
        "cold_survival": lim.cold_survival_k,
        "min_turn_on": lim.min_turn_on_k,
    }.get(kind)
    return math.nan if k is None else k - 273.15


def _where(rows: Iterable[Row], conds: Mapping[str, str]) -> list[Row]:
    """Return the rows whose columns equal every given value.

    Inputs: rows (Iterable[Row]); conds (Mapping[str, str]), column -> required text.
    Outputs: list[Row].
    """
    items = tuple(conds.items())
    return [r for r in rows if all(r.get(k, "") == v for k, v in items)]


def _no_data(ax: Axes, what: str) -> None:
    """Mark an empty panel.

    Inputs: ax (Axes); what (str), the missing quantity. Outputs: None.
    """
    ax.text(
        0.5,
        0.5,
        f"no data in the tables:\n{what}",
        ha="center",
        va="center",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def _new_figure(width: float, height: float) -> Figure:
    """Return an empty figure with the study style.

    Inputs: width, height (float), inches. Outputs: Figure (constrained layout).
    """
    return Figure(figsize=(width, height), dpi=100, layout="constrained")


def _title(
    fig: Figure,
    question: str,
    note: str,
    handles: Sequence[Line2D | Patch] = (),
    ncol: int = 0,
) -> None:
    """Write the figure title (the question), a one-line reading note and the legend.

    Inputs: fig (Figure); question (str); note (str), may be empty; handles (Sequence of
    legend handles), may be empty; ncol (int), legend columns (0 = one row).
    Outputs: None.
    Notes: with handles the figure legend goes below the panels and carries the note as
    its title, so neither the legend nor the note can collide with the title. The note is
    wrapped to the figure width so it is never cut at the edges.
    """
    fig.suptitle(question, fontsize=12.5, fontweight="bold", color=INK, ha="left", x=0.01)
    note = textwrap.fill(note, width=max(int(fig.get_figwidth() * 14.5), 60)) if note else ""
    if handles:
        fig.legend(
            handles=list(handles),
            loc="outside lower center",
            ncol=ncol if ncol > 0 else len(handles),
            fontsize=8.5,
            title=note or None,
            title_fontproperties={"size": 8.5},
        )
    elif note:
        fig.supxlabel(note, fontsize=8.5, color=INK2, ha="left", x=0.01)


def _hline_limit(ax: Axes, value: float, label: str, style: LineStyleType) -> None:
    """Draw one horizontal limit line with a right-aligned label.

    Inputs: ax (Axes); value (float), deg C; label (str); style (str), matplotlib line
    style. Outputs: None. A NaN value draws nothing.
    """
    if not math.isfinite(value):
        return
    ax.axhline(value, color=INK, lw=1.1, ls=style, zorder=4)
    ax.text(
        1.0,
        value,
        f" {label}",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=INK,
        path_effects=HALO,
        zorder=6,
    )


def _cold_limits(ax: Axes, node: str) -> None:
    """Draw the cold survival and turn-on lines of a node, merged when equal.

    Inputs: ax (Axes); node (str). Outputs: None.
    """
    surv = _limit_c(node, "cold_survival")
    turn = _limit_c(node, "min_turn_on")
    if math.isfinite(surv) and math.isfinite(turn) and abs(surv - turn) < 1e-9:
        _hline_limit(ax, surv, "survival = turn-on", (0, (6, 3)))
        return
    _hline_limit(ax, surv, "survival", (0, (6, 3)))
    _hline_limit(ax, turn, "turn-on", (0, (1, 2)))


def _grid(
    rows: Sequence[Row],
    xvar: str,
    yvar: str,
    nodes: Sequence[str],
    field: str,
    use_max: bool,
    inf_value: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Collect a two-variable map of one reduced temperature.

    Inputs: rows (Sequence[Row]), map rows of one study, case and design; xvar, yvar (str),
    the swept variables (columns ``value`` / ``value2`` when they match ``variable`` /
    ``variable2``); nodes (Sequence[str]); field (str), e.g. t_max_c; use_max (bool),
    reduce over nodes by max (True) or min; inf_value (float), stand-in for "inf".
    Outputs: tuple (xs (X,), ys (Y,), z (Y, X)); z is NaN where no row exists.
    Notes: only NOMINAL corner rows are used (the other corners run along the diagonal).
    """
    acc: dict[tuple[float, float], float] = {}
    for r in rows:
        if r.get("corner") != "NOMINAL" or r.get("node") not in nodes:
            continue
        if r.get("variable") != xvar or r.get("variable2") != yvar:
            continue
        v = num(r.get(field, ""))
        if not math.isfinite(v):
            continue
        key = (num(r["value"], inf_value), num(r["value2"], inf_value))
        cur = acc.get(key)
        if cur is None or (v > cur if use_max else v < cur):
            acc[key] = v
    xs = np.array(sorted({k[0] for k in acc}), dtype=np.float64)  # np.ndarray[float64, (X,)]
    ys = np.array(sorted({k[1] for k in acc}), dtype=np.float64)  # np.ndarray[float64, (Y,)]
    z = np.full((ys.size, xs.size), np.nan)  # np.ndarray[float64, (Y, X)]
    for (x, y), v in acc.items():
        z[int(np.searchsorted(ys, y)), int(np.searchsorted(xs, x))] = v
    return xs, ys, z


def _limit_norm(z: FloatArray, limit: float, span: float) -> TwoSlopeNorm:
    """Return a diverging norm centered on a limit.

    Inputs: z (FloatArray), values; limit (float), the center; span (float), smallest
    half width. Outputs: TwoSlopeNorm with vmin < limit < vmax.
    """
    fin = z[np.isfinite(z)]
    lo = float(fin.min()) if fin.size else limit - span
    hi = float(fin.max()) if fin.size else limit + span
    return TwoSlopeNorm(vcenter=limit, vmin=min(lo, limit - span), vmax=max(hi, limit + span))


def _map_panel(
    ax: Axes,
    xs: FloatArray,
    ys: FloatArray,
    z: FloatArray,
    limits: Sequence[tuple[float, str, str]],
    norm: Normalize,
) -> ScalarMappable | None:
    """Draw one filled-contour map with emphasized limit contours.

    Inputs: ax (Axes); xs (X,), ys (Y,), z (Y, X) map data in plot coordinates; limits
    (Sequence of (value, label, linestyle)), the first is the judged limit and sets the
    color center; norm (Normalize).
    Outputs: ScalarMappable for a colorbar, or None for an empty panel.
    Notes: grids with fewer than two points along an axis are drawn as colored cells
    with their values instead of contours (the quick test grids).
    """
    if z.size == 0 or not np.isfinite(z).any():
        _no_data(ax, "map values")
        return None
    if xs.size < 2 or ys.size < 2:
        xx, yy = np.meshgrid(xs, ys)
        sc = ax.scatter(xx.ravel(), yy.ravel(), c=z.ravel(), cmap=DIVERGING, norm=norm, s=300)
        for x, y, v in zip(xx.ravel(), yy.ravel(), z.ravel(), strict=True):
            ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color=INK)
        return sc
    xx, yy = np.meshgrid(xs, ys)
    fin = z[np.isfinite(z)]
    levels = np.linspace(float(fin.min()), float(fin.max()), 15)
    if levels[-1] - levels[0] < 1e-6:
        levels = np.linspace(levels[0] - 1.0, levels[0] + 1.0, 3)
    cs = ax.contourf(xx, yy, z, levels=levels, cmap=DIVERGING, norm=norm)
    step = max(1.0, round((levels[-1] - levels[0]) / 7.0 / 5.0) * 5.0)
    lines = np.arange(math.ceil(levels[0] / step) * step, levels[-1] + 1e-9, step)
    if lines.size:
        cl = ax.contour(xx, yy, z, levels=lines, colors=INK2, linewidths=0.6, linestyles="solid")
        labels = ax.clabel(cl, fmt="%.0f", fontsize=8, colors=INK)
        for t in labels:
            t.set_path_effects(HALO)
            t.set_fontweight("bold")
    for value, label, style in limits:
        if not math.isfinite(value):
            continue
        if levels[0] < value < levels[-1]:
            lc = ax.contour(xx, yy, z, levels=[value], colors=INK, linewidths=2.4, linestyles=style)
            ax.clabel(lc, fmt={value: label}, fontsize=8, colors=INK, inline_spacing=6)
        else:
            side = "above" if value < levels[0] else "below"
            ax.text(
                0.02,
                0.02 if style == "solid" else 0.09,
                f"whole map {side} {label}",
                transform=ax.transAxes,
                fontsize=9,
                fontweight="bold",
                color=INK,
                path_effects=HALO,
            )
    ax.grid(False)
    return cs


def _baseline_marker(ax: Axes, x: float, y: float, label: str) -> None:
    """Mark the baseline design point on a map.

    Inputs: ax (Axes); x, y (float), plot coordinates; label (str). Outputs: None.
    """
    ax.plot([x], [y], marker="*", ms=14, color=INK, mec=SURFACE, mew=1.2, zorder=8, ls="none")
    ax.annotate(
        label,
        (x, y),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8,
        color=INK,
        path_effects=HALO,
        zorder=9,
    )


# ---------------------------------------------------------------------------------------
# Figure 1: decision matrix.
# ---------------------------------------------------------------------------------------
def _component_of(node: str) -> int:
    """Return the COMPONENTS index of a node, or -1.

    Inputs: node (str). Outputs: int.
    """
    for i, (_, nodes) in enumerate(COMPONENTS):
        if node in nodes:
            return i
    return -1


def _short_description(text: str) -> str:
    """Return the first clause of a design description, at most 46 characters.

    Inputs: text (str). Outputs: str.
    """
    first = text.split(";")[0].split(" (")[0].strip()
    return first if len(first) <= 46 else first[:43].rstrip() + "..."


def decision_matrix_figure(
    matrix_rows: Sequence[Row], design_rows: Sequence[Row], drop_above_k: float = 20.0
) -> Figure:
    """Figure 1: worst raw margin per design, case and limited component.

    Inputs:
        matrix_rows (Sequence[Row]): s2_matrix.csv rows.
        design_rows (Sequence[Row]): designs.csv rows (row order and finishes).
        drop_above_k (float): a component column is left out when its nominal margin
            exceeds this in every design; the dropped columns are listed on the figure.
    Outputs: Figure.
    Notes: cell = smallest raw margin over betas, nodes of the component and the limit
    kinds of the case, at the NOMINAL corner; the small text is the range over the
    COLD, NOMINAL and HOT corners. On-facility cold judges survival and turn-on (cameras
    and motor are off and must restart; a trailing T marks a turn-on governed cell);
    off-facility cold judges survival only (nothing is switched on off-facility). Heat
    into the facility is the orbit-mean conduction at the beta giving the extreme. The
    tape flag compares the coldest A-OFF temperature of a taped face with the -40 C
    adhesive rating.
    """
    order = [d["design"] for d in design_rows]
    present = {r["design"] for r in matrix_rows}
    designs = [d for d in order if d in present] + sorted(present - set(order))
    desc = {d["design"]: d.get("description", "") for d in design_rows}
    allowed = {c[0]: c[2] for c in MATRIX_CASES}
    best: dict[tuple[str, str, str, int], tuple[float, str]] = {}
    q_hot: dict[str, float] = {}
    q_cold: dict[str, float] = {}
    t_face: dict[tuple[str, str], float] = {}
    for r in matrix_rows:
        case, des, corner, node = r["case"], r["design"], r["corner"], r["node"]
        q = num(r.get("q_facility_conducted_w", ""))
        if corner == "NOMINAL" and math.isfinite(q):
            if case == "B-HOT":
                q_hot[des] = max(q_hot.get(des, -math.inf), q)
            elif case == "C-COLD":
                q_cold[des] = min(q_cold.get(des, math.inf), q)
        if case == "A-OFF":
            t = num(r.get("t_min_c", ""))
            if math.isfinite(t):
                t_face[(des, node)] = min(t_face.get((des, node), math.inf), t)
        kind = r.get("limit_kind", "")
        if kind not in allowed.get(case, ()):
            continue
        comp = _component_of(node)
        m = num(r.get("margin_c", ""))
        if comp < 0 or not math.isfinite(m):
            continue
        key = (case, des, corner, comp)
        cur = best.get(key)
        if cur is None or m < cur[0]:
            best[key] = (m, kind)
    cols: list[tuple[str, int]] = []
    dropped: list[str] = []
    for case, _, _ in MATRIX_CASES:
        for ci, (cname, _) in enumerate(COMPONENTS):
            vals = [
                best[(case, d, "NOMINAL", ci)][0]
                for d in designs
                if (case, d, "NOMINAL", ci) in best
            ]
            if not vals:
                continue
            if min(vals) > drop_above_k:
                dropped.append(f"{case} {cname} (>= {min(vals):.0f} K)")
                continue
            cols.append((case, ci))
    nd, nc = len(designs), len(cols)
    extra_w = (1.25, 1.25, 1.8, 1.25)
    extra_x = [sum(extra_w[:k]) + 0.05 * k for k in range(len(extra_w))]
    width = 4.2 + 0.56 * nc + 0.56 * (sum(extra_w) + 0.6)
    height = 2.4 + 0.34 * max(nd, 3)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-30.0, vmax=30.0)
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(width, height), dpi=100)
        ax = fig.add_axes((3.6 / width, 0.9 / height, 1 - 4.1 / width, 1 - 1.55 / height))
        ax.set_axis_off()
        if nd == 0 or nc == 0:
            _no_data(ax, "s2_matrix.csv margins")
        x_extra0 = nc + 0.4
        for i, des in enumerate(designs):
            for j, (case, ci) in enumerate(cols):
                nom = best.get((case, des, "NOMINAL", ci))
                corners = [
                    best[(case, des, c, ci)][0]
                    for c in ("COLD", "NOMINAL", "HOT")
                    if (case, des, c, ci) in best
                ]
                if nom is None:
                    ax.add_patch(Rectangle((j, i), 1, 1, fc=SURFACE, ec=GRID, lw=0.6))
                    continue
                v, kind = nom
                f = float(norm(v))
                ax.add_patch(Rectangle((j, i), 1, 1, fc=MARGIN_CMAP(f), ec=SURFACE, lw=1.5))
                tc = SURFACE if abs(f - 0.5) > 0.33 else INK
                tag = " T" if kind == "min_turn_on" else ""
                ax.text(
                    j + 0.5,
                    i + 0.42,
                    f"{v:+.0f}{tag}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=tc,
                )
                if len(corners) > 1:
                    ax.text(
                        j + 0.5,
                        i + 0.78,
                        f"{min(corners):.0f}..{max(corners):.0f}",
                        ha="center",
                        va="center",
                        fontsize=6.0,
                        color=tc,
                    )
            extras = _matrix_extras(des, design_rows, q_hot, q_cold, t_face)
            for k, (text, flag) in enumerate(extras):
                x0 = x_extra0 + extra_x[k]
                fc = "#f6d7c8" if flag else SURFACE
                ax.add_patch(Rectangle((x0, i), extra_w[k], 1, fc=fc, ec=GRID, lw=0.6))
                ax.text(
                    x0 + extra_w[k] / 2,
                    i + 0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color=INK,
                )
            label = f"{des}\n{_short_description(desc.get(des, ''))}"
            ax.text(
                -0.15,
                i + 0.5,
                label,
                ha="right",
                va="center",
                fontsize=7.2,
                color=INK,
                linespacing=1.1,
            )
        groups: dict[str, list[int]] = {}
        for j, (case, ci) in enumerate(cols):
            groups.setdefault(case, []).append(j)
            ax.text(
                j + 0.5,
                -0.12,
                COMPONENTS[ci][0].replace(" ", "\n"),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK2,
                linespacing=1.0,
            )
        names = {c[0]: c[1] for c in MATRIX_CASES}
        for case, js in groups.items():
            ax.plot([min(js) + 0.05, max(js) + 0.95], [-0.95, -0.95], color=INK, lw=1.0)
            ax.text(
                (min(js) + max(js) + 1) / 2,
                -1.02,
                names[case],
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=INK,
            )
            ax.plot([max(js) + 1, max(js) + 1], [0, nd], color=INK, lw=1.0)
        heads = (
            "Facility\nheat hot\nmax (W)",
            "Facility\nheat cold\nmin (W)",
            "Specular\nexterior",
            "Tape\ncoldest\n(A-OFF)",
        )
        for k, h in enumerate(heads):
            ax.text(
                x_extra0 + extra_x[k] + extra_w[k] / 2,
                -0.15,
                h,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK2,
            )
        ax.set_xlim(-0.2, x_extra0 + extra_x[-1] + extra_w[-1] + 0.1)
        ax.set_ylim(nd + 0.1, -1.9)
        cax = fig.add_axes((3.6 / width, 0.42 / height, 0.32, 0.14 / height))
        cb = fig.colorbar(
            ScalarMappable(norm=norm, cmap=MARGIN_CMAP),
            cax=cax,
            orientation="horizontal",
            extend="both",
        )
        cb.set_label("raw margin, K (negative = outside the limit)", fontsize=8)
        note = (
            "Cell: worst raw margin (K) over betas at the nominal corner; small text: range "
            "over cold / nominal / hot corners. T = minimum turn-on governs. On-facility "
            "cold judges survival and turn-on; off-facility cold judges survival only. "
            f"Tape flag: coldest taped face vs the {TAPE_ADHESIVE_MIN_C:.0f} C adhesive "
            "rating. Facility heat: orbit-mean conduction, + = into the facility."
        )
        if dropped:
            note += (
                " Columns left out (margin above " + f"{drop_above_k:.0f} K in every "
                "design): " + ", ".join(dropped) + "."
            )
        fig.text(
            0.5 + 0.4 / width,
            0.12 / height,
            note,
            fontsize=7.2,
            color=INK2,
            ha="left",
            va="bottom",
            wrap=True,
        )
        fig.suptitle(
            "Which design closes every case? Worst raw margin (K) per limited component",
            x=0.01,
            ha="left",
            fontsize=13,
            fontweight="bold",
            color=INK,
        )
    return fig


def _matrix_extras(
    des: str,
    design_rows: Sequence[Row],
    q_hot: Mapping[str, float],
    q_cold: Mapping[str, float],
    t_face: Mapping[tuple[str, str], float],
) -> list[tuple[str, bool]]:
    """Return the non-margin cells of one decision-matrix row.

    Inputs: des (str); design_rows; q_hot, q_cold (Mapping[str, float]), W; t_face
    (Mapping[(design, node), float]), coldest A-OFF node temperature, deg C.
    Outputs: list of (text, flagged) for heat hot, heat cold, specular, tape.
    Notes: the heat cells are flagged above the ASSUMED facility allowance in magnitude.
    """
    row = next((d for d in design_rows if d["design"] == des), None)
    qh, qc = q_hot.get(des, math.nan), q_cold.get(des, math.nan)
    out = [
        (f"{qh:+.2f}" if math.isfinite(qh) else "-", abs(qh) > FACILITY_ALLOWANCE_W),
        (f"{qc:+.2f}" if math.isfinite(qc) else "-", abs(qc) > FACILITY_ALLOWANCE_W),
    ]
    if row is None:
        return out + [("-", False), ("-", False)]
    spec: list[str] = []
    taped: list[str] = []
    for field_name, nodes in EXTERIOR_FIELD_NODES.items():
        key = row.get(field_name, "")
        if not key:
            continue
        try:
            fin = get_finish(key)
        except KeyError:
            continue
        if fin.specular:
            spec.append(FINISH_LABELS.get(key, key))
        if fin.min_service_temp_k is not None:
            taped.extend(nodes)
    spec_text = "no" if not spec else "\n".join(sorted(set(spec)))
    temps = [t_face[(des, n)] for n in taped if (des, n) in t_face]
    if not taped:
        tape = ("no tape", False)
    elif not temps:
        tape = ("tape, no A-OFF", True)
    else:
        tmin = min(temps)
        tape = (f"{tmin:.0f} C", tmin < TAPE_ADHESIVE_MIN_C)
    return out + [(spec_text, bool(spec)), tape]


# ---------------------------------------------------------------------------------------
# Figure 2: kickplate absorptance-emittance map.
# ---------------------------------------------------------------------------------------
def ae_map_figure(map_rows: Sequence[Row], finish_rows: Sequence[Row]) -> Figure:
    """Figure 2: hot and cold judged temperature over kickplate absorptance and emittance.

    Inputs: map_rows (Sequence[Row]), s3_maps.csv rows (S3iii used); finish_rows
    (Sequence[Row]), s3_finish_points.csv rows.
    Outputs: Figure, two panels with shared axes.
    Notes: hot panel: visible camera maximum (the B-HOT worst-margin node) with its 45 C
    limit; cold panel: coldest lens minimum with the -20 C limit, and the visible camera
    -5 C turn-on contour dashed. Both kickplates carry the same fixed a / e at every
    corner. Each finish: dot = new nominal, arrow = to aged nominal, box = full band
    (new and aged, cold to hot corner).
    """
    sel = _where(map_rows, {"study": "S3iii"})
    hot = _where(sel, {"case": "B-HOT"})
    cold = _where(sel, {"case": "C-COLD"})
    xv, yv = "kickplate_absorptance", "kickplate_emittance"
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(14.0, 6.6)
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        panels = (
            (
                axes[0],
                hot,
                ("vis_camera",),
                "t_max_c",
                True,
                [(_limit_c("vis_camera", "hot_operating"), "45 C vis camera limit", "solid")],
                "On-facility hot (B-HOT): visible camera maximum, deg C",
            ),
            (
                axes[1],
                cold,
                LENS_NODES,
                "t_min_c",
                False,
                [(_limit_c("vis_lens_front", "cold_survival"), "-20 C lens limit", "solid")],
                "On-facility cold (C-COLD): coldest lens minimum, deg C",
            ),
        )
        extent = (0.0, 0.95, 0.52, 0.97)
        for ax, rows, nodes, field, use_max, limits, title in panels:
            xs, ys, z = _grid(rows, xv, yv, nodes, field, use_max, math.inf)
            if xs.size >= 2 and ys.size >= 2:
                extent = (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1]))
            norm = _limit_norm(z, limits[0][0], 5.0)
            m = _map_panel(ax, xs, ys, z, limits, norm)
            if not use_max:
                xs2, ys2, z2 = _grid(rows, xv, yv, ("vis_camera",), "t_min_c", False, math.inf)
                if xs2.size >= 2 and ys2.size >= 2 and np.isfinite(z2).any():
                    xx, yy = np.meshgrid(xs2, ys2)
                    fin = z2[np.isfinite(z2)]
                    tv = _limit_c("vis_camera", "min_turn_on")
                    if fin.min() < tv < fin.max():
                        lc = ax.contour(
                            xx, yy, z2, levels=[tv], colors=INK, linewidths=1.8, linestyles="dashed"
                        )
                        ax.clabel(lc, fmt={tv: "-5 C vis camera turn-on"}, fontsize=8)
            if m is not None:
                fig.colorbar(m, ax=ax, format="%.0f", label="deg C", shrink=0.85)
            _draw_finishes(ax, finish_rows, extent)
            ax.set_title(title, loc="left")
            ax.set_xlabel("kickplate solar absorptance (-)")
        axes[0].set_ylabel("kickplate infrared emittance (-)")
        axes[0].set_xlim(extent[0], extent[1])
        axes[0].set_ylim(extent[2], extent[3])
        _title(
            fig,
            "Which kickplate absorptance / emittance keeps the visible camera below 45 C "
            "and the lenses above -20 C?",
            "Raw predictions, nominal corner, governing beta of each case. Dot: new finish; "
            "arrow: aged after 6 months; box: full band. Thick line: limit.",
        )
    return fig


def _draw_finishes(
    ax: Axes, finish_rows: Sequence[Row], extent: tuple[float, float, float, float]
) -> None:
    """Draw every finish as a band box, a new-nominal dot and an arrow to aged.

    Inputs: ax (Axes); finish_rows (Sequence[Row]), s3_finish_points.csv rows; extent
    (tuple), (a min, a max, e min, e max) of the computed map.
    Outputs: None.
    Notes: a band that reaches past the map is cut at the map edge and the cut side is
    labeled with the band end, so no box suggests values that were not computed.
    """
    by: dict[str, list[Row]] = {}
    for r in finish_rows:
        by.setdefault(r["finish"], []).append(r)
    for fin, rows in by.items():
        col = finish_color(fin)
        a_all = [num(r["absorptance"]) for r in rows]
        e_all = [num(r["emittance"]) for r in rows]
        a = [min(max(v, extent[0]), extent[1]) for v in a_all]
        e = [min(max(v, extent[2]), extent[3]) for v in e_all]
        if max(a_all) > extent[1] + 1e-9:
            ax.text(
                extent[1],
                max(e),
                f"band to a = {max(a_all):.2f} ",
                ha="right",
                va="bottom",
                fontsize=7.5,
                color=INK,
                path_effects=HALO,
                zorder=9,
            )
        ax.add_patch(
            Rectangle(
                (min(a), min(e)),
                max(a) - min(a),
                max(e) - min(e),
                fc=col,
                alpha=0.10,
                ec="none",
                zorder=5,
            )
        )
        ax.add_patch(
            Rectangle(
                (min(a), min(e)),
                max(a) - min(a),
                max(e) - min(e),
                fc="none",
                ec=col,
                lw=1.6,
                zorder=6,
            )
        )
        new = next((r for r in rows if r["state"] == "NEW" and r["level"] == "NOMINAL"), None)
        aged = next((r for r in rows if r["state"] == "AGED" and r["level"] == "NOMINAL"), None)
        if new is None:
            continue
        p0 = (num(new["absorptance"]), num(new["emittance"]))
        if aged is not None:
            p1 = (num(aged["absorptance"]), num(aged["emittance"]))
            if abs(p1[0] - p0[0]) + abs(p1[1] - p0[1]) > 1e-6:
                ax.annotate(
                    "",
                    xy=p1,
                    xytext=p0,
                    zorder=7,
                    arrowprops={"arrowstyle": "->", "color": col, "lw": 1.6},
                )
        ax.plot([p0[0]], [p0[1]], "o", ms=8, color=col, mec=SURFACE, mew=1.5, zorder=8)
        ax.annotate(
            FINISH_LABELS.get(fin, fin),
            p0,
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            fontweight="bold",
            path_effects=HALO,
            zorder=9,
        )


# ---------------------------------------------------------------------------------------
# Figure 3: component temperature against beta.
# ---------------------------------------------------------------------------------------
BETA_PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Visible lens (front and barrel)", ("vis_lens_front", "vis_lens_barrel")),
    ("SWIR lens", ("swir_lens",)),
    ("Visible camera", ("vis_camera",)),
    ("SWIR camera", ("swir_camera",)),
    ("Motor", ("motor_stator",)),
    ("Jetson die", ("jetson",)),
    ("Port plate at the Jetson", ("kick_port_jetson",)),
)
BETA_DESIGNS: tuple[str, ...] = ("BASELINE", "ST10", "ST5", "CLEAR_ANODIZE", "BLACK_ANODIZE_REF")


def _beta_series(
    rows: Sequence[Row], case: str, design: str, corner: str, nodes: Sequence[str], hot: bool
) -> tuple[FloatArray, FloatArray]:
    """Return the per-beta extreme of a node group.

    Inputs: rows; case, design, corner (str); nodes; hot (bool), max of t_max (True) or
    min of t_min. Outputs: tuple (betas (B,), temps (B,)), sorted by beta.
    """
    acc: dict[float, float] = {}
    field = "t_max_c" if hot else "t_min_c"
    for r in rows:
        if r["case"] != case or r["design"] != design or r["corner"] != corner:
            continue
        if r["node"] not in nodes:
            continue
        v = num(r.get(field, ""))
        if not math.isfinite(v):
            continue
        b = num(r["beta_deg"])
        cur = acc.get(b)
        if cur is None or (v > cur if hot else v < cur):
            acc[b] = v
    bs = sorted(acc)
    return np.array(bs, dtype=np.float64), np.array([acc[b] for b in bs], dtype=np.float64)


def beta_figure(matrix_rows: Sequence[Row]) -> Figure:
    """Figure 3: limited-component temperature against beta for the kickplate finishes.

    Inputs: matrix_rows (Sequence[Row]), s2_matrix.csv rows.
    Outputs: Figure, one panel per limited component.
    Notes: solid lines: B-HOT maximum over the orbit; dashed lines: C-COLD minimum; both
    at the nominal corner. Shading: the baseline (AZ-93) between its cold and hot
    corners. Black anodize is a reference, not a candidate.
    """
    rows = [r for r in matrix_rows if r["case"] in ("B-HOT", "C-COLD")]
    present = {r["design"] for r in rows}
    designs = [d for d in BETA_DESIGNS if d in present]
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(16.0, 9.0)
        axes = fig.subplots(2, 4, sharex=True).ravel()
        for ax, (title, nodes) in zip(axes, BETA_PANELS, strict=False):
            ax.set_title(title, loc="left")
            if not designs:
                _no_data(ax, "B-HOT / C-COLD rows")
                continue
            for hot, case in ((True, "B-HOT"), (False, "C-COLD")):
                lo_b, lo_t = _beta_series(rows, case, "BASELINE", "COLD", nodes, hot)
                hi_b, hi_t = _beta_series(rows, case, "BASELINE", "HOT", nodes, hot)
                if lo_b.size and lo_b.size == hi_b.size:
                    ax.fill_between(
                        lo_b, lo_t, hi_t, color=design_color("BASELINE"), alpha=0.15, lw=0
                    )
                for d in designs:
                    b, t = _beta_series(rows, case, d, "NOMINAL", nodes, hot)
                    lw = 1.2 if d == "BLACK_ANODIZE_REF" else 1.8
                    ax.plot(
                        b,
                        t,
                        color=design_color(d),
                        lw=lw,
                        ls="-" if hot else "--",
                        marker="o",
                        ms=3,
                    )
            node = nodes[-1] if nodes[0] == "vis_lens_front" else nodes[0]
            _hline_limit(ax, _limit_c(node, "hot_operating"), "hot operating", "solid")
            _cold_limits(ax, node)
            ax.set_ylabel("temperature, deg C")
        for ax in axes[4:7]:
            ax.set_xlabel("solar beta angle, deg")
        leg = axes[7]
        leg.set_axis_off()
        handles: list[Line2D | Patch] = [
            Line2D([], [], color=design_color(d), lw=2, label=design_label(d)) for d in designs
        ]
        handles += [
            Line2D([], [], color=INK2, lw=1.8, ls="-", label="hot case (B-HOT) orbit maximum"),
            Line2D([], [], color=INK2, lw=1.8, ls="--", label="cold case (C-COLD) orbit minimum"),
            Patch(
                color=design_color("BASELINE"), alpha=0.15, label="baseline cold-to-hot corner band"
            ),
            Line2D([], [], color=INK, lw=1.1, label="limit lines (labeled)"),
        ]
        leg.legend(
            handles=handles,
            loc="center left",
            fontsize=9,
            title="Kickplate finish",
            title_fontproperties={"weight": "bold"},
        )
        _title(
            fig,
            "How does each kickplate finish move the limited components over the beta range?",
            "Raw predictions, nominal corner. Hot case: aged finishes, hot environment, "
            "46.4 imaging min per orbit; cold case: new finishes, cold environment, idle.",
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 4: orbit histories.
# ---------------------------------------------------------------------------------------
HISTORY_PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Visible lens", ("vis_lens_barrel", "vis_lens_front")),
    ("SWIR lens", ("swir_lens",)),
    ("Visible camera", ("vis_camera",)),
    ("Motor", ("motor_stator",)),
    ("Jetson die", ("jetson",)),
)
HISTORY_SELECTION: tuple[tuple[str, float], ...] = (
    ("B-HOT", 75.0),
    ("B-HOT", 0.0),
    ("C-COLD", 0.0),
    ("C-COLD", -60.0),
)


def orbit_history_figure(
    history_rows: Sequence[Row],
    interval_rows: Sequence[Row],
    selection: Sequence[tuple[str, float]] = HISTORY_SELECTION,
    designs: Sequence[str] = ("BASELINE", "BEST"),
) -> Figure:
    """Figure 4: one converged orbit of the limited components, baseline against best.

    Inputs: history_rows (s5c_orbit_histories.csv rows); interval_rows (s5c_intervals.csv
    rows); selection (Sequence of (case, beta)), one figure row each, missing ones are
    replaced by the available (case, beta) pairs; designs (Sequence[str]).
    Outputs: Figure.
    Notes: gray band = eclipse, sand band = imaging (taken from the first design that has
    intervals; the imaging window does not depend on the design). The visible lens panel
    draws the barrel solid and the front element thin.
    """
    avail = sorted({(r["case"], num(r["beta_deg"])) for r in history_rows})
    sel = [s for s in selection if s in avail] or avail[:4]
    nrow = max(len(sel), 1)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(17.0, 2.7 * nrow + 1.4)
        axes = np.atleast_2d(fig.subplots(nrow, len(HISTORY_PANELS), sharex=True, squeeze=False))
        series: dict[tuple[str, str, float, str], list[tuple[float, float]]] = {}
        for r in history_rows:
            key = (r["case"], r["design"], num(r["beta_deg"]), r["node"])
            series.setdefault(key, []).append((num(r["t_s"]) / 60.0, num(r["temp_c"])))
        for i in range(nrow):
            if not sel:
                _no_data(axes[i, 0], "orbit histories")
                continue
            case, beta = sel[i]
            hot = case == "B-HOT"
            for j, (title, nodes) in enumerate(HISTORY_PANELS):
                ax = axes[i, j]
                _shade_intervals(ax, interval_rows, case, beta, designs)
                for d in designs:
                    for k, node in enumerate(nodes):
                        pts = sorted(series.get((case, d, beta, node), []))
                        if not pts:
                            continue
                        t = [p[0] for p in pts]
                        y = [p[1] for p in pts]
                        ax.plot(
                            t,
                            y,
                            color=design_color(d),
                            lw=1.9 if k == 0 else 0.9,
                            ls="-" if k == 0 else (0, (3, 2)),
                        )
                node = nodes[0]
                if hot:
                    _hline_limit(ax, _limit_c(node, "hot_operating"), "hot operating", "solid")
                else:
                    _cold_limits(ax, node)
                if i == 0:
                    ax.set_title(title, loc="left")
                if j == 0:
                    ax.set_ylabel(f"{case}, beta {beta:+.0f} deg\ntemperature, deg C")
                if i == nrow - 1:
                    ax.set_xlabel("time from orbit noon, min")
                ax.set_xlim(0.0, PERIOD_MIN)
        handles: list[Line2D | Patch] = [
            Line2D([], [], color=design_color(d), lw=2, label=design_label(d)) for d in designs
        ]
        handles += [
            Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="visible lens front"),
            Patch(color=ECLIPSE_FILL, label="eclipse"),
            Patch(color=IMAGING_FILL, label="imaging window"),
        ]
        _title(
            fig,
            "How do the limited components swing over one orbit, baseline against the best "
            "combination?",
            "Last converged orbit, nominal corner. BEST: silver Teflon 10 mil kickplates and "
            "Jetson face, polished Al cavity, 0.04 m^2 plate, 0.5 W/K strap, 25 W eclipse "
            "heater.",
            handles,
        )
    return fig


def _shade_intervals(
    ax: Axes, interval_rows: Sequence[Row], case: str, beta: float, designs: Sequence[str]
) -> None:
    """Shade eclipse and imaging intervals of one history.

    Inputs: ax (Axes); interval_rows; case (str); beta (float); designs. Outputs: None.
    """
    for d in designs:
        rows = [
            r
            for r in interval_rows
            if r["case"] == case and r["design"] == d and num(r["beta_deg"]) == beta
        ]
        if not rows:
            continue
        for r in rows:
            fill = ECLIPSE_FILL if r["kind"] == "eclipse" else IMAGING_FILL
            ax.axvspan(
                num(r["t_start_s"]) / 60.0, num(r["t_end_s"]) / 60.0, color=fill, lw=0, zorder=0
            )
        return


# ---------------------------------------------------------------------------------------
# Figure 5: design maps.
# ---------------------------------------------------------------------------------------
def _imaging_axis(ax: Axes, inf_min: float) -> None:
    """Label the imaging-minutes axis, marking the whole-sunlit-arc point.

    Inputs: ax (Axes); inf_min (float), where "inf" is drawn. Outputs: None.
    """
    ax.set_ylabel("imaging minutes per orbit (top = whole sunlit arc)")
    ticks = [0.0, 15.0, 23.2, 30.0, 46.4, 60.0, inf_min]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["0", "15", "23.2", "30", "46.4", "60", f"{inf_min:.1f}\n(all)"])


def strap_map_figure(map_rows: Sequence[Row], inf_min: float = PERIOD_MIN) -> Figure:
    """Figure 5a: visible camera maximum over camera strap conductance and imaging time.

    Inputs: map_rows (s3_maps.csv rows, S3i used); inf_min (float), plotted position of
    imaging over the whole sunlit arc (the map beta is 75 deg, full sun).
    Outputs: Figure.
    Notes: the strap axis is the end-to-end conductance (rating plus bolted end); the
    baseline 0.2 W/K rating is about 0.16 W/K end to end.
    """
    rows = _where(map_rows, {"study": "S3i", "case": "B-HOT"})
    xs, ys, z = _grid(
        rows,
        "camera_strap_g_w_per_k",
        "imaging_min_per_orbit",
        ("vis_camera",),
        "t_max_c",
        True,
        inf_min,
    )
    lim = _limit_c("vis_camera", "hot_operating")
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(9.5, 7.0)
        ax = fig.subplots()
        m = _map_panel(ax, xs, ys, z, [(lim, "45 C limit", "solid")], _limit_norm(z, lim, 5.0))
        if m is not None:
            fig.colorbar(m, ax=ax, format="%.0f", label="visible camera orbit maximum, deg C")
            ax.set_xscale("log")
            ax.set_xticks([0.08, 0.16, 0.3, 0.5, 1.0, 2.0])
            ax.set_xticklabels(["0.08", "0.16", "0.3", "0.5", "1", "2"])
            _imaging_axis(ax, inf_min)
            g0 = camera_strap_g_w_per_k(DesignConfig(), CORNER_NOMINAL)
            _baseline_marker(ax, g0, BASELINE_IMAGING_MIN, "baseline")
        ax.set_xlabel("camera strap end-to-end conductance, W/K (log)")
        _title(
            fig,
            "What strap and imaging time keep the visible camera below 45 C in the hot case?",
            "B-HOT at beta 75 deg, nominal corner, baseline AZ-93. Raw predictions.",
        )
    return fig


def plate_map_figure(map_rows: Sequence[Row], inf_min: float = PERIOD_MIN) -> Figure:
    """Figure 5b: camera and Jetson-plate maxima over exposed plate area and imaging time.

    Inputs: map_rows (s3_maps.csv rows, S3ii used; design column = kickplate finish);
    inf_min (float). Outputs: Figure, rows = quantity, columns = kickplate finish.
    """
    rows = _where(map_rows, {"study": "S3ii", "case": "B-HOT"})
    finishes = [f for f in FINISH_COLORS if any(r["design"] == f for r in rows)]
    quantities = (
        ("vis_camera", "visible camera maximum, deg C", "45 C"),
        ("kick_port_jetson", "port plate at Jetson maximum, deg C", "80 C"),
    )
    ncol = max(len(finishes), 1)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(3.6 * ncol + 1.5, 8.2)
        axes = fig.subplots(2, ncol, sharex=True, sharey=True, squeeze=False)
        for i, (node, qlabel, ltext) in enumerate(quantities):
            lim = _limit_c(node, "hot_operating")
            grids = [
                _grid(
                    _where(rows, {"design": f}),
                    "plate_exposed_area_m2",
                    "imaging_min_per_orbit",
                    (node,),
                    "t_max_c",
                    True,
                    inf_min,
                )
                for f in finishes
            ]
            allz = np.concatenate([g[2].ravel() for g in grids]) if grids else np.array([])
            norm = _limit_norm(allz, lim, 5.0)
            m: ScalarMappable | None = None
            for j, f in enumerate(finishes):
                ax = axes[i, j]
                xs, ys, z = grids[j]
                mm = _map_panel(ax, xs, ys, z, [(lim, ltext, "solid")], norm)
                m = mm if mm is not None else m
                _baseline_marker(ax, 0.0, BASELINE_IMAGING_MIN, "baseline" if f == "az93" else "")
                if i == 0:
                    ax.set_title(FINISH_LABELS[f], loc="left", color=INK, pad=14)
                    ax.add_patch(
                        Rectangle(
                            (0.0, 1.008),
                            1.0,
                            0.022,
                            transform=ax.transAxes,
                            color=finish_color(f),
                            clip_on=False,
                        )
                    )
                if i == 1:
                    ax.set_xlabel("exposed mounting plate area, m^2")
            if not finishes:
                _no_data(axes[i, 0], "S3ii rows")
            if m is not None:
                fig.colorbar(m, ax=list(axes[i, :]), format="%.0f", label=qlabel, shrink=0.9)
            _imaging_axis(axes[i, 0], inf_min)
            ys_all = [y for g in grids for y in g[1].tolist()]
            if ys_all and min(ys_all) < max(ys_all):
                axes[i, 0].set_ylim(min(ys_all), max(ys_all))
        _title(
            fig,
            "How much exposed plate area and how few imaging minutes close the hot case, by "
            "kickplate finish?",
            "B-HOT, each finish at its own worst beta, nominal corner. Top: visible camera "
            "(45 C); bottom: port plate under the Jetson (80 C). Raw predictions.",
        )
    return fig


def emittance_map_figure(map_rows: Sequence[Row]) -> Figure:
    """Figure 5c: imaging assembly emittance against cavity emittance, hot and cold.

    Inputs: map_rows (s3_maps.csv rows, S3iv used). Outputs: Figure, two panels.
    Notes: both surfaces keep a 0.70 absorptance (baseline black anodize); the star is the
    baseline black anodize emittance 0.855 on both.
    """
    rows = _where(map_rows, {"study": "S3iv"})
    e0 = get_finish("black_anodize").emittance.nom
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(14.0, 6.4)
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        _two_case_maps(fig, axes, rows, "assembly_emittance", "cavity_emittance", (e0, e0))
        for ax in axes:
            ax.set_xlabel("imaging assembly infrared emittance (-)")
        axes[0].set_ylabel("cavity inner face infrared emittance (-)")
        _title(
            fig,
            "Do low-emittance cavity and imaging-assembly finishes help the hot case without "
            "losing the cold case?",
            "Nominal corner, governing beta of each case. Hot: visible camera maximum; cold: "
            "coldest lens minimum (-20 C) and visible camera turn-on (-5 C, dashed).",
        )
    return fig


def _two_case_maps(
    fig: Figure,
    axes: Sequence[Axes],
    rows: Sequence[Row],
    xvar: str,
    yvar: str,
    base: tuple[float, float],
) -> None:
    """Draw the hot (visible camera) and cold (lens, camera turn-on) maps of one study.

    Inputs: fig (Figure); axes (two Axes); rows (rows of one study); xvar, yvar (str);
    base (tuple[float, float]), the baseline point. Outputs: None.
    """
    hot = _where(rows, {"case": "B-HOT"})
    cold = _where(rows, {"case": "C-COLD"})
    lim_h = _limit_c("vis_camera", "hot_operating")
    lim_c = _limit_c("vis_lens_front", "cold_survival")
    lim_t = _limit_c("vis_camera", "min_turn_on")
    xs, ys, z = _grid(hot, xvar, yvar, ("vis_camera",), "t_max_c", True, math.inf)
    m = _map_panel(axes[0], xs, ys, z, [(lim_h, "45 C limit", "solid")], _limit_norm(z, lim_h, 5.0))
    if m is not None:
        fig.colorbar(
            m, ax=axes[0], format="%.0f", label="visible camera maximum, deg C", shrink=0.85
        )
    axes[0].set_title("On-facility hot (B-HOT)", loc="left")
    xs, ys, z = _grid(cold, xvar, yvar, LENS_NODES, "t_min_c", False, math.inf)
    m = _map_panel(
        axes[1], xs, ys, z, [(lim_c, "-20 C lens limit", "solid")], _limit_norm(z, lim_c, 5.0)
    )
    xs2, ys2, z2 = _grid(cold, xvar, yvar, ("vis_camera",), "t_min_c", False, math.inf)
    if xs2.size >= 2 and ys2.size >= 2 and np.isfinite(z2).any():
        fin = z2[np.isfinite(z2)]
        xx, yy = np.meshgrid(xs2, ys2)
        if fin.min() < lim_t < fin.max():
            lc = axes[1].contour(
                xx, yy, z2, levels=[lim_t], colors=INK, linewidths=1.8, linestyles="dashed"
            )
            axes[1].clabel(lc, fmt={lim_t: "-5 C camera turn-on"}, fontsize=8)
        else:
            side = "above" if lim_t < fin.min() else "below"
            axes[1].text(
                0.02,
                0.09,
                f"visible camera {side} -5 C turn-on everywhere",
                transform=axes[1].transAxes,
                fontsize=7.5,
                path_effects=HALO,
            )
    if m is not None:
        fig.colorbar(m, ax=axes[1], format="%.0f", label="coldest lens minimum, deg C", shrink=0.85)
    axes[1].set_title("On-facility cold (C-COLD)", loc="left")
    for ax in axes:
        _baseline_marker(ax, base[0], base[1], "baseline")


def mount_map_figure(map_rows: Sequence[Row]) -> Figure:
    """Figure 5d: plate-to-facility conductance against facility temperature.

    Inputs: map_rows (s3_maps.csv rows, S3v used). Outputs: Figure, two panels.
    Notes: fill = orbit-mean conduction into the facility (W, + into the facility); thick
    line = judged temperature limit; dotted line = +/- the ASSUMED 5 W facility allowance.
    The conductance axis is logarithmic; 0 W/K (adiabatic) is drawn at 0.01 W/K.
    """
    rows = _where(map_rows, {"study": "S3v"})
    g_zero = 0.01
    cases = (
        (
            "B-HOT",
            ("vis_camera",),
            "t_max_c",
            True,
            _limit_c("vis_camera", "hot_operating"),
            "45 C vis camera",
            MOUNT_TEMP_HOT_C,
        ),
        (
            "C-COLD",
            LENS_NODES,
            "t_min_c",
            False,
            _limit_c("vis_lens_front", "cold_survival"),
            "-20 C lens",
            MOUNT_TEMP_COLD_C,
        ),
    )
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(14.0, 6.4)
        axes = fig.subplots(1, 2, sharey=True)
        for ax, (case, nodes, field, use_max, lim, ltext, t0) in zip(axes, cases, strict=True):
            sub = _where(rows, {"case": case})
            ax.set_title(
                f"{case}: heat into the facility (fill) and {ltext} limit (line)", loc="left"
            )
            xs, ys, q = _grid(
                sub,
                "mount_g_w_per_k",
                "facility_c",
                nodes,
                "q_facility_conducted_w",
                True,
                math.inf,
            )
            _, _, t = _grid(sub, "mount_g_w_per_k", "facility_c", nodes, field, use_max, math.inf)
            if xs.size < 2 or ys.size < 2 or not np.isfinite(q).any():
                _no_data(ax, "S3v grid")
                continue
            lx = np.log10(np.where(xs > 0, xs, g_zero))  # np.ndarray[float64, (X,)]
            xx, yy = np.meshgrid(lx, ys)
            qmax = max(float(np.nanmax(np.abs(q))), 0.5)
            qn = TwoSlopeNorm(vcenter=0.0, vmin=-qmax, vmax=qmax)
            cs = ax.contourf(
                xx, yy, q, levels=np.linspace(-qmax, qmax, 17), cmap=MARGIN_CMAP.reversed(), norm=qn
            )
            fig.colorbar(
                cs,
                ax=ax,
                format="%.0f",
                label="orbit-mean conduction into the facility, W",
                shrink=0.85,
            )
            ql = ax.contour(
                xx,
                yy,
                q,
                levels=[-2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0],
                colors=INK2,
                linewidths=0.6,
                linestyles="solid",
            )
            ax.clabel(ql, fmt="%+.0f W", fontsize=7)
            if np.nanmax(np.abs(q)) > FACILITY_ALLOWANCE_W:
                al = ax.contour(
                    xx,
                    yy,
                    q,
                    levels=[-FACILITY_ALLOWANCE_W, FACILITY_ALLOWANCE_W],
                    colors=INK,
                    linewidths=1.4,
                    linestyles="dotted",
                )
                ax.clabel(al, fmt="%+.0f W allowance", fontsize=7)
            fin = t[np.isfinite(t)]
            if fin.size and fin.min() < lim < fin.max():
                tl = ax.contour(
                    xx, yy, t, levels=[lim], colors=INK, linewidths=2.4, linestyles="solid"
                )
                ax.clabel(tl, fmt={lim: ltext + " limit"}, fontsize=8)
            else:
                side = (
                    "inside"
                    if (use_max and fin.size and fin.max() < lim)
                    or (not use_max and fin.size and fin.min() > lim)
                    else "outside"
                )
                ax.text(
                    0.02,
                    0.02,
                    f"{ltext} limit: whole map {side}",
                    transform=ax.transAxes,
                    fontsize=8,
                    path_effects=HALO,
                )
            ax.set_xticks(lx)
            ax.set_xticklabels(["0" if g <= 0 else f"{g:g}" for g in xs])
            ax.set_xlabel("plate-to-facility conductance, W/K (log; 0 = adiabatic)")
            ax.grid(False)
            _baseline_marker(ax, math.log10(0.05), t0, "baseline")
        axes[0].set_ylabel("facility (mount) temperature, deg C")
        _title(
            fig,
            "How much heat goes into the facility for a given mount conductance, and what does "
            "it buy?",
            "Nominal corner, governing beta. Baseline: isolated mount 0.05 W/K; facility 30 C "
            "hot, 0 C cold. Facility allowance 5 W is ASSUMED.",
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 6: off-facility survey.
# ---------------------------------------------------------------------------------------
OFF_SETS: tuple[str, ...] = (
    "BASELINE",
    "ST10",
    "ST5",
    "CLEAR_ANODIZE",
    "WARM_BIASED",
    "LOW_E_NONRADIATOR",
)
OFF_STYLES: Mapping[str, LineStyleType] = {
    "BASELINE": "-",
    "ST10": "-",
    "ST5": (0, (5, 2)),
    "CLEAR_ANODIZE": "-",
    "WARM_BIASED": (0, (2, 1.5)),
    "LOW_E_NONRADIATOR": (0, (6, 2, 1, 2)),
}
COLD_THRESHOLDS_C: tuple[float, ...] = (-20.0, -30.0, -40.0, -50.0, -60.0)


def _survival(values: Sequence[float], grid: FloatArray, above: bool) -> FloatArray:
    """Return the share of values above (or below) each grid temperature.

    Inputs: values (Sequence[float]); grid (FloatArray (G,)); above (bool).
    Outputs: FloatArray (G,), fraction 0..1.
    """
    v = np.sort(np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64))
    if v.size == 0:
        return np.full(grid.size, np.nan)
    below = np.searchsorted(v, grid, side="right") / v.size  # np.ndarray[float64, (G,)]
    return np.asarray(1.0 - below if above else below, dtype=np.float64)


def _off_values(
    runs: Sequence[Row], fs: str, tray: str, env: str, corner: str, field: str, worst_beta: bool
) -> list[float]:
    """Return one ensemble of survey values.

    Inputs: runs (s4_offfacility_runs.csv rows); fs, tray, env, corner (str); field (str);
    worst_beta (bool), keep only the most extreme beta per attitude (min for a cold field,
    max otherwise). Outputs: list[float].
    """
    sel = [
        r
        for r in runs
        if r["finish_set"] == fs
        and r["tray"] == tray
        and r["env"] == env
        and r["corner"] == corner
        and r.get("converged", "true") == "true"
    ]
    if not worst_beta:
        return [num(r[field]) for r in sel]
    cold = field.endswith("min_c")
    per: dict[str, float] = {}
    for r in sel:
        v = num(r[field])
        cur = per.get(r["attitude"])
        if cur is None or (v < cur if cold else v > cur):
            per[r["attitude"]] = v
    return list(per.values())


def cold_survival_figure(runs: Sequence[Row]) -> Figure:
    """Figure 6a: share of (attitude, beta) runs that keep the coldest lens above T.

    Inputs: runs (s4_offfacility_runs.csv rows). Outputs: Figure.
    Notes: curves = every (attitude, beta) run, 24 axis-aligned plus random attitudes,
    cold environment, unpowered, steady; nominal corner solid, cold corner shown for the
    baseline. The dotted baseline line keeps only the coldest beta of each attitude. The
    table has two blocks: the share of runs above each threshold, and the share of
    attitudes above it when each attitude sits at its coldest beta.
    """
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(15.5, 11.5)
        gs = fig.add_gridspec(2, 2, height_ratios=(3.0, 1.8))
        for k, (tray, ttl) in enumerate(
            (("adiabatic", "No tray (adiabatic mount)"), ("tray", "On the default transfer tray"))
        ):
            ax = fig.add_subplot(gs[0, k])
            tab = fig.add_subplot(gs[1, k])
            _survival_panel(ax, tab, runs, tray, True, ttl)
        _title(
            fig,
            "Off-facility, unpowered: what share of (orientation, beta) cases keeps the lenses "
            "above a given survival temperature?",
            "Read the curve at the re-tested lens limit. Steady orbit-average predictions; the "
            "orbit swing adds up to about 6 K at beta 0 (s4_swing_check).",
        )
    return fig


def warm_survey_figure(runs: Sequence[Row]) -> Figure:
    """Figure 6b: share of attitudes that keep the warmest lens below a temperature.

    Inputs: runs (s4_offfacility_runs.csv rows). Outputs: Figure.
    """
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(15.5, 9.6)
        gs = fig.add_gridspec(2, 2, height_ratios=(3.0, 1.0))
        for k, (tray, ttl) in enumerate(
            (("adiabatic", "No tray (adiabatic mount)"), ("tray", "On the default transfer tray"))
        ):
            ax = fig.add_subplot(gs[0, k])
            tab = fig.add_subplot(gs[1, k])
            _survival_panel(ax, tab, runs, tray, False, ttl)
        _title(
            fig,
            "Off-facility, unpowered, hot environment: what share of (orientation, beta) cases "
            "keeps the lenses below 60 C?",
            "Steady orbit-average predictions over every attitude and beta; nominal corner "
            "solid, hot corner dashed for the baseline.",
        )
    return fig


def _survival_panel(
    ax: Axes, tab: Axes, runs: Sequence[Row], tray: str, cold: bool, title: str
) -> None:
    """Draw one survival-curve panel and its threshold table.

    Inputs: ax, tab (Axes); runs; tray (str); cold (bool), cold side (coldest lens above)
    or warm side (warmest lens below); title (str). Outputs: None.
    """
    env = "COLD" if cold else "HOT"
    field = "t_lens_min_c" if cold else "t_lens_max_c"
    extra_corner = "COLD" if cold else "HOT"
    thresholds = COLD_THRESHOLDS_C if cold else (40.0, 50.0, 60.0)
    grid = np.linspace(-90.0, 40.0, 521) if cold else np.linspace(-70.0, 70.0, 561)
    sets = [s for s in OFF_SETS if any(r["finish_set"] == s for r in runs)]
    ax.set_title(title, loc="left", pad=18)
    tab.set_axis_off()
    if not sets:
        _no_data(ax, "off-facility survey runs")
        return
    table: list[list[str]] = []
    worst: list[list[str]] = []
    colors: list[str] = []
    for s in sets:
        vals = _off_values(runs, s, tray, env, "NOMINAL", field, False)
        y = _survival(vals, grid, cold)
        ax.plot(
            grid, y, color=design_color(s), lw=1.9, ls=OFF_STYLES.get(s, "-"), label=design_label(s)
        )
        table.append(
            [design_label(s)]
            + [f"{float(_survival(vals, np.array([t]), cold)[0]):.0%}" for t in thresholds]
        )
        colors.append(design_color(s))
        if cold:
            vw_all = _off_values(runs, s, tray, env, "NOMINAL", field, True)
            worst.append(
                [design_label(s)]
                + [f"{float(_survival(vw_all, np.array([t]), cold)[0]):.0%}" for t in thresholds]
            )
        if s == "BASELINE":
            vc = _off_values(runs, s, tray, env, extra_corner, field, False)
            if vc:
                ax.plot(
                    grid,
                    _survival(vc, grid, cold),
                    color=design_color(s),
                    lw=1.0,
                    ls=(0, (4, 2)),
                    label=f"baseline, {extra_corner.lower()} corner",
                )
            if cold:
                vw = _off_values(runs, s, tray, env, "NOMINAL", field, True)
                ax.plot(
                    grid,
                    _survival(vw, grid, cold),
                    color=design_color(s),
                    lw=1.2,
                    ls=(0, (1, 1.5)),
                    label="baseline, coldest beta of each attitude",
                )
    for t in thresholds:
        ax.axvline(t, color=INK, lw=0.9, ls="solid" if t in (-20.0, 60.0) else (0, (2, 2)))
        ax.text(
            t,
            1.01,
            f"{t:.0f} C",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(float(grid[0]), float(grid[-1]))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    if cold:
        ax.set_xlabel("coldest lens temperature T, deg C")
        ax.set_ylabel("share of (attitude, beta) runs with coldest lens above T")
    else:
        ax.set_xlabel("warmest lens temperature T, deg C")
        ax.set_ylabel("share of (attitude, beta) runs with warmest lens below T")
    ax.legend(loc="upper right" if cold else "upper left", fontsize=7.5)
    word = "above" if cold else "below"
    head = ["share of (attitude, beta) runs"] + [f"{word} {t:.0f} C" for t in thresholds]
    cells = list(table)
    bold_rows = {0}
    color_rows = list(range(1, len(table) + 1))
    if worst:
        bold_rows.add(len(cells) + 1)
        cells.append(["attitudes, each at coldest beta"] + [""] * len(thresholds))
        color_rows += list(range(len(cells) + 1, len(cells) + 1 + len(worst)))
        cells += worst
    widths = [0.34] + [0.66 / len(thresholds)] * len(thresholds)
    tb = tab.table(
        cellText=cells, colLabels=head, loc="upper center", cellLoc="center", colWidths=widths
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1.0, 1.2)
    for key, cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if key[0] in bold_rows:
            cell.get_text().set_fontweight("bold")
    for i, row in enumerate(color_rows):
        cell = tb[(row, 0)]
        cell.set_facecolor(colors[i % len(colors)] + "33")


def attitude_map_figure(runs: Sequence[Row], finish_set: str = "BASELINE") -> Figure:
    """Figure 6c: coldest lens over the 24 axis-aligned attitudes and the beta grid.

    Inputs: runs (s4_offfacility_runs.csv rows); finish_set (str).
    Outputs: Figure, heat map; rows sorted from the coldest attitude down.
    Notes: cold environment, no tray, nominal corner. Each cell also names the body face
    toward the Sun-side orbit normal (none at beta 0); the row label names the faces toward
    the Earth and the velocity vector.
    """
    sel = [
        r
        for r in runs
        if r["finish_set"] == finish_set
        and r["tray"] == "adiabatic"
        and r["env"] == "COLD"
        and r["corner"] == "NOMINAL"
        and r["attitude_kind"] == "axis"
    ]
    atts = sorted({r["attitude"] for r in sel})
    betas = sorted({num(r["beta_deg"]) for r in sel})
    z = np.full((len(atts), len(betas)), np.nan)  # np.ndarray[float64, (A, B)]
    sun: dict[tuple[int, int], str] = {}
    label: dict[str, str] = {}
    for r in sel:
        i, j = atts.index(r["attitude"]), betas.index(num(r["beta_deg"]))
        z[i, j] = num(r["t_lens_min_c"])
        sun[(i, j)] = FACE_SHORT.get(r["face_sun_normal"], r["face_sun_normal"])
        label[r["attitude"]] = (
            f"{r['attitude']}  Earth: {FACE_SHORT.get(r['face_nadir'], '')}"
            f", ram: {FACE_SHORT.get(r['face_ram'], '')}"
        )
    order = np.argsort(np.nanmin(z, axis=1)) if z.size else np.array([], dtype=int)
    lim = _limit_c("vis_lens_front", "cold_survival")
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(11.5, 2.0 + 0.36 * max(len(atts), 4))
        ax = fig.subplots()
        if not atts:
            _no_data(ax, "axis-aligned survey runs")
            return fig
        zs = z[order]
        norm = _limit_norm(zs, lim, 5.0)
        im = ax.imshow(zs, cmap=DIVERGING, norm=norm, aspect="auto")
        for ii, i in enumerate(order):
            for j in range(len(betas)):
                v = zs[ii, j]
                if not math.isfinite(v):
                    continue
                f = float(norm(v))
                tc = SURFACE if abs(f - 0.5) > 0.3 else INK
                ax.text(
                    j,
                    ii - 0.12,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=tc,
                )
                ax.text(
                    j,
                    ii + 0.27,
                    f"Sun: {sun.get((int(i), j), '')}",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color=tc,
                )
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"{b:+.0f}" for b in betas])
        ax.set_yticks(range(len(atts)))
        ax.set_yticklabels([label[atts[int(i)]] for i in order], fontsize=7.5)
        ax.set_xlabel("solar beta angle, deg")
        ax.grid(False)
        fig.colorbar(
            im,
            ax=ax,
            format="%.0f",
            label="coldest lens temperature, deg C (gray = -20 C)",
            shrink=0.6,
        )
        _title(
            fig,
            "Which orientations make the lenses coldest off-facility?",
            f"{design_label(finish_set)}, no tray, cold environment, nominal corner, steady. "
            "Sun: body face toward the Sun-side orbit normal.",
        )
    return fig


def cooldown_figure(
    cool_rows: Sequence[Row],
    finish_set: str = "BASELINE",
    corner: str = "NOMINAL",
    x_max_h: float = 12.0,
) -> Figure:
    """Figure 6d: lens cooldown from 20 C after leaving the airlock.

    Inputs: cool_rows (s5a_cooldown.csv rows); finish_set, corner (str); x_max_h (float),
    plotted time span, h.
    Outputs: Figure.
    Notes: the table stores the start, the crossing times of -20 / -30 / -40 / -50 C and
    the end value, not the history; lines join the start and the crossings only. The
    dotted line is the steady asymptote; the end value is in the legend. The inset text
    gives the spread of the -20 C time over every finish set, mount and corner.
    """
    sel = [r for r in cool_rows if r["finish_set"] == finish_set and r["corner"] == corner]
    styles = {
        ("coldest", "adiabatic"): "-",
        ("median", "adiabatic"): (0, (5, 2)),
        ("coldest", "tray"): (0, (1, 1.5)),
        ("median", "tray"): (0, (6, 2, 1, 2)),
    }
    shades = {
        ("coldest", "adiabatic"): INK,
        ("median", "adiabatic"): INK2,
        ("coldest", "tray"): design_color(finish_set),
        ("median", "tray"): MUTED,
    }
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(12.0, 7.0)
        ax = fig.subplots()
        if not sel:
            _no_data(ax, "cooldown rows")
            return fig
        for r in sel:
            key = (r["point"], r["tray"])
            pts = [(0.0, num(r["start_c"]))]
            for col, th in (
                ("hours_to_m20", -20.0),
                ("hours_to_m30", -30.0),
                ("hours_to_m40", -40.0),
                ("hours_to_m50", -50.0),
            ):
                h = num(r[col])
                if math.isfinite(h):
                    pts.append((h, th))
            pts.sort()
            col_ = shades.get(key, INK)
            mount = "no tray" if r["tray"] == "adiabatic" else "tray"
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=col_,
                ls=styles.get(key, "-"),
                marker="o",
                ms=4,
                label=(
                    f"{r['point']} attitude ({r['attitude']}, beta "
                    f"{num(r['beta_deg']):+.0f}), {mount}; "
                    f"{num(r['lens_end_c']):.0f} C at {num(r['duration_h']):.0f} h, "
                    f"steady {num(r['lens_steady_c']):.0f} C"
                ),
            )
            ax.axhline(num(r["lens_steady_c"]), color=col_, lw=0.9, ls=(0, (1, 3)))
            if key == ("coldest", "adiabatic"):
                for h, th in pts[1:]:
                    ax.annotate(
                        f"{h:.1f} h",
                        (h, th),
                        xytext=(6, 4),
                        textcoords="offset points",
                        fontsize=8,
                        color=INK,
                        path_effects=HALO,
                    )
        for th in (-20.0, -30.0, -40.0, -50.0):
            ax.axhline(th, color=GRID, lw=0.8, zorder=0)
        _hline_limit(ax, -20.0, "-20 C lens datasheet limit", "solid")
        h20 = [num(r["hours_to_m20"]) for r in cool_rows if math.isfinite(num(r["hours_to_m20"]))]
        if h20:
            ax.text(
                0.98,
                0.97,
                f"time to -20 C over every finish set, mount and corner: "
                f"{min(h20):.1f} to {max(h20):.1f} h",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                color=INK,
                path_effects=HALO,
            )
        ax.set_xlim(0.0, x_max_h)
        ax.set_xlabel("hours after leaving the airlock (uniform 20 C start)")
        ax.set_ylabel("coldest lens temperature, deg C")
        ax.legend(loc="center right", fontsize=7.5)
        _title(
            fig,
            "How fast do the lenses cool after the payload leaves the airlock?",
            f"{design_label(finish_set)}, {corner.lower()} corner. Points: tabulated threshold "
            "crossings; lines join them (no full history is tabulated). Dotted: steady asymptote.",
        )
    return fig


def tray_map_figure(map_rows: Sequence[Row]) -> Figure:
    """Figure 6e: coldest and warmest lens against tray finish and plate-to-tray conductance.

    Inputs: map_rows (s3_maps.csv rows, S3vi used). Outputs: Figure, two heat maps.
    Notes: baseline design, nominal corner, at the coldest and the warm-extreme
    axis-aligned point found with the default tray; the no-tray reference is in the
    panel title.
    """
    rows = _where(map_rows, {"study": "S3vi"})
    panels = (
        (
            "A-OFF",
            LENS_NODES,
            "t_min_c",
            False,
            "coldest lens, deg C",
            _limit_c("vis_lens_front", "cold_survival"),
        ),
        (
            "A-OFF-WARM",
            LENS_NODES,
            "t_max_c",
            True,
            "warmest lens, deg C",
            _limit_c("vis_lens_front", "hot_operating"),
        ),
    )
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(15.0, 6.0)
        axes = fig.subplots(1, 2)
        for ax, (case, nodes, field, use_max, qlabel, lim) in zip(axes, panels, strict=True):
            sub = _where(rows, {"case": case})
            grid = [r for r in sub if r["variable"] == "tray_g_w_per_k"]
            ref = [num(r[field]) for r in sub if r["variable"] == "tray" and r["node"] in nodes]
            gs = sorted({num(r["value"]) for r in grid})
            fins = sorted({r["value2"] for r in grid})
            if not gs or not fins:
                _no_data(ax, f"{case} tray map")
                continue
            z = np.full((len(fins), len(gs)), np.nan)  # np.ndarray[float64, (F, G)]
            for r in grid:
                if r["node"] not in nodes:
                    continue
                i, j = fins.index(r["value2"]), gs.index(num(r["value"]))
                v = num(r[field])
                cur = z[i, j]
                if not math.isfinite(cur) or (v > cur if use_max else v < cur):
                    z[i, j] = v
            norm = _limit_norm(z, lim, 5.0)
            im = ax.imshow(z, cmap=DIVERGING, norm=norm, aspect="auto")
            for i in range(len(fins)):
                for j in range(len(gs)):
                    v = z[i, j]
                    if math.isfinite(v):
                        f = float(norm(v))
                        ax.text(
                            j,
                            i,
                            f"{v:.0f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                            color=SURFACE if abs(f - 0.5) > 0.3 else INK,
                        )
            ax.set_xticks(range(len(gs)))
            ax.set_xticklabels([f"{g:g}" for g in gs])
            ax.set_yticks(range(len(fins)))
            ax.set_yticklabels([FINISH_LABELS.get(f, f) for f in fins])
            ax.set_xlabel("plate-to-tray conductance, W/K")
            ax.grid(False)
            refv = (max(ref) if use_max else min(ref)) if ref else math.nan
            beta = sub[0]["beta_deg"] if sub else ""
            att = sub[0]["attitude"] if sub else ""
            ax.set_title(f"{case} ({att}, beta {beta}): no-tray reference {refv:.0f} C", loc="left")
            fig.colorbar(
                im, ax=ax, format="%.0f", label=f"{qlabel} (gray = {lim:.0f} C limit)", shrink=0.85
            )
        axes[0].set_ylabel("tray finish")
        _title(
            fig,
            "How much does the transfer tray (finish and conductance) change the lens "
            "temperatures?",
            "Baseline design, unpowered, nominal corner, steady. The tray is NASA's; its "
            "finish and the bolted conductance are unknown.",
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 7: heat-flow breakdown.
# ---------------------------------------------------------------------------------------
def _flow_groups(flows: Mapping[str, float]) -> list[tuple[str, float]]:
    """Return the heat-leaving terms of one case in display order.

    Inputs: flows (Mapping[str, float]), flow name -> orbit-mean W.
    Outputs: list of (label, W): every exterior face (edges merged), every opening, and the
    conduction into the facility.
    Notes: ``facility_total`` is not added: its radiation part is already in the face
    terms; ext + open + mount closes the balance with power + absorbed environment.
    """
    out: list[tuple[str, float]] = []
    edges = 0.0
    for name, q in flows.items():
        if name.startswith("ext:"):
            face = name[4:]
            if "edge" in face:
                edges += q
            else:
                out.append((f"radiated by {face.replace('_', ' ')}", q))
        elif name.startswith("open:"):
            out.append((f"out of cavity opening {name[5:].replace('open_', '')}", q))
    out.append(("radiated by plate edges (all)", edges))
    out.sort(key=lambda t: -t[1])
    out.append(("conducted into the facility", flows.get("mount", 0.0)))
    return out


def heat_flow_figure(flow_rows: Sequence[Row]) -> Figure:
    """Figure 7: where the heat of the baseline hot and cold cases goes.

    Inputs: flow_rows (s5d_heat_flows.csv rows). Outputs: Figure.
    Notes: left: waterfall of the heat leaving the payload, which sums to the heat in
    (internal power plus absorbed environment, top bar); right: orbit-mean flow through the
    internal conductors with the orbit min..max as a whisker.
    """
    cases = sorted({r["case"] for r in flow_rows}, key=lambda c: (c != "B-HOT", c))
    nrow = max(len(cases), 1)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(16.0, 5.6 * nrow + 1.0)
        axes = fig.subplots(nrow, 2, squeeze=False, width_ratios=(1.25, 1.0))
        if not cases:
            _no_data(axes[0, 0], "heat-flow rows")
        for i, case in enumerate(cases):
            rows = [r for r in flow_rows if r["case"] == case]
            mean = {r["flow"]: num(r["q_mean_w"]) for r in rows}
            lo = {r["flow"]: num(r["q_min_w"]) for r in rows}
            hi = {r["flow"]: num(r["q_max_w"]) for r in rows}
            beta = rows[0]["beta_deg"]
            _waterfall(axes[i, 0], mean, f"{case}, beta {beta} deg: heat out (W) = heat in")
            cond = sorted(
                ((k[5:], v) for k, v in mean.items() if k.startswith("cond:")),
                key=lambda t: abs(t[1]),
                reverse=True,
            )[:16]
            ax = axes[i, 1]
            ys = np.arange(len(cond))
            ax.barh(ys, [c[1] for c in cond], color=LEVER_COLOR, height=0.6)
            for y, (name, v) in zip(ys, cond, strict=True):
                ax.plot([lo["cond:" + name], hi["cond:" + name]], [y, y], color=MUTED, lw=1.0)
                ax.text(
                    v,
                    y,
                    f" {v:+.1f}",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=7.5,
                    color=INK,
                    path_effects=HALO,
                )
            ax.set_yticks(ys)
            ax.set_yticklabels([c[0].replace("_", " ") for c in cond], fontsize=8)
            ax.invert_yaxis()
            ax.axvline(0.0, color=AXIS, lw=0.8)
            ax.set_xlabel(
                "orbit-mean conducted heat, W (+ = from the first-named node;\n"
                "whisker = orbit min..max)"
            )
            ax.set_title(
                f"{case}: internal conduction paths (largest 16)",
                loc="left",
            )
            facility = mean.get("facility_total", math.nan)
            axes[i, 0].text(
                0.99,
                0.02,
                f"heat into the facility incl. radiation to the mount plane: {facility:+.2f} W",
                transform=axes[i, 0].transAxes,
                ha="right",
                fontsize=8,
                color=INK2,
            )
        _title(
            fig,
            "Where do the internal power and the absorbed environmental heat go in the baseline?",
            "Orbit means at the governing beta, nominal corner. Openings: radiation out of "
            "the cavity (aperture side z, cover side x).",
        )
    return fig


def _waterfall(ax: Axes, mean: Mapping[str, float], title: str) -> None:
    """Draw the heat-in bar and the cumulative heat-out bars of one case.

    Inputs: ax (Axes); mean (Mapping[str, float]), flow -> orbit-mean W; title (str).
    Outputs: None.
    """
    p_in = mean.get("power:internal", 0.0)
    e_in = mean.get("env:absorbed", 0.0)
    outs = _flow_groups(mean)
    ax.barh(0, p_in, color=LEVER_COLOR, height=0.65)
    ax.barh(0, e_in, left=p_in, color=UNCERTAIN_COLOR, height=0.65)
    ax.text(
        p_in / 2,
        0,
        f"internal power\n{p_in:.1f} W",
        ha="center",
        va="center",
        fontsize=7.5,
        color=SURFACE,
    )
    ax.text(
        p_in + e_in / 2,
        0,
        f"absorbed environment\n{e_in:.1f} W",
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK,
    )
    cum = 0.0
    labels = ["heat in"]
    for k, (name, q) in enumerate(outs, start=1):
        ax.barh(k, q, left=cum, color="#6f6d68" if "cavity" in name else "#8f8d86", height=0.65)
        ax.text(max(cum, cum + q), k, f" {q:+.2f}", va="center", ha="left", fontsize=7.5, color=INK)
        cum += q
        labels.append(name)
    total = len(outs) + 1
    ax.barh(total, cum, color=LEVER_COLOR, height=0.65, alpha=0.55)
    ax.text(
        cum,
        total,
        f" sum out {cum:.1f} W (in {p_in + e_in:.1f} W)",
        va="center",
        ha="left",
        fontsize=8,
        color=INK,
        fontweight="bold",
    )
    labels.append("sum of heat out")
    ax.set_yticks(range(total + 1))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(min(0.0, cum) - 1.0, (p_in + e_in) * 1.32 + 1.0)
    ax.set_xlabel("orbit-mean heat, W (each bar starts where the previous ended)")
    ax.set_title(title, loc="left")


# ---------------------------------------------------------------------------------------
# Figure 8: sensitivity tornado.
# ---------------------------------------------------------------------------------------
def _tornado_data(
    rows: Sequence[Row], case: str, top: int
) -> tuple[str, float, float, list[tuple[str, float, float, str, str]]]:
    """Collect the tornado bars of one case.

    Inputs: rows (s1_screening.csv rows); case (str); top (int).
    Outputs: tuple (node, baseline temperature, baseline margin, bars); each bar is
    (variable, min delta, max delta, value at min, value at max), K, ranked by the largest
    absolute delta.
    Notes: the node is the one with the smallest baseline margin in that case.
    """
    base = [
        r
        for r in rows
        if r["case"] == case and r["variable"] == "baseline" and math.isfinite(num(r["margin_c"]))
    ]
    if not base:
        return "", math.nan, math.nan, []
    worst = min(base, key=lambda r: num(r["margin_c"]))
    node = worst["node"]
    hot = worst["limit_kind"] == "hot_operating"
    t0 = num(worst["t_max_c"] if hot else worst["t_min_c"])
    acc: dict[str, list[tuple[float, str]]] = {}
    for r in rows:
        if r["case"] != case or r["node"] != node or r["variable"] in ("baseline", ""):
            continue
        if r["limit_kind"] != worst["limit_kind"]:
            continue
        d = num(r["delta_c"])
        if math.isfinite(d):
            acc.setdefault(r["variable"], []).append((d, r["value"]))
    bars = []
    for var, items in acc.items():
        lo = min(items)
        hi = max(items)
        bars.append((var, min(lo[0], 0.0), max(hi[0], 0.0), lo[1], hi[1]))
    bars.sort(key=lambda b: -max(abs(b[1]), abs(b[2])))
    return node, t0, num(worst["margin_c"]), bars[:top]


def tornado_figure(screen_rows: Sequence[Row], top: int = 15) -> Figure:
    """Figure 8: top sensitivities of the worst-margin component in each screened case.

    Inputs: screen_rows (s1_screening.csv rows); top (int). Outputs: Figure, one panel per
    case.
    Notes: bars span the smallest to the largest change of the judged temperature (t_max
    hot, t_min cold) over the steps of one variable; the step names sit at the bar ends.
    The dashed line is the change at which the margin reaches zero.
    """
    cases = [c for c in ("B-HOT", "C-COLD", "A-OFF") if any(r["case"] == c for r in screen_rows)]
    ncol = max(len(cases), 1)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(6.2 * ncol, 8.6)
        axes = fig.subplots(1, ncol, squeeze=False)[0]
        if not cases:
            _no_data(axes[0], "screening rows")
        for ax, case in zip(axes, cases, strict=False):
            node, t0, margin, bars = _tornado_data(screen_rows, case, top)
            hot = case == "B-HOT"
            ys = np.arange(len(bars))
            for y, (var, lo, hi, vlo, vhi) in zip(ys, bars, strict=True):
                col = LEVER_COLOR if var in LEVER_VARIABLES else UNCERTAIN_COLOR
                ax.barh(y, hi - lo, left=lo, color=col, height=0.62)
                if lo < 0:
                    ax.text(
                        lo,
                        y,
                        f"{FINISH_LABELS.get(vlo, vlo)} ",
                        ha="right",
                        va="center",
                        fontsize=6.8,
                        color=INK,
                        path_effects=HALO,
                        zorder=6,
                    )
                if hi > 0:
                    ax.text(
                        hi,
                        y,
                        f" {FINISH_LABELS.get(vhi, vhi)}",
                        ha="left",
                        va="center",
                        fontsize=6.8,
                        color=INK,
                        path_effects=HALO,
                        zorder=6,
                    )
            ax.set_yticks(ys)
            ax.set_yticklabels(
                [VARIABLE_LABELS.get(b[0], b[0].replace("_", " ")) for b in bars], fontsize=8
            )
            ax.invert_yaxis()
            ax.axvline(0.0, color=INK, lw=0.9)
            if math.isfinite(margin):
                zero = margin if hot else -margin
                ax.axvline(zero, color=INK2, lw=1.1, ls=(0, (4, 2)), zorder=1)
                ax.text(
                    zero,
                    0.005,
                    " margin = 0",
                    transform=ax.get_xaxis_transform(),
                    ha="left",
                    va="bottom",
                    fontsize=7.5,
                    color=INK,
                )
            span = max([abs(b[1]) for b in bars] + [abs(b[2]) for b in bars] + [1.0])
            ax.set_xlim(-span * 1.45, span * 1.45)
            ax.set_xlabel(f"change of the steady {NODE_LABELS.get(node, node)} temperature, K")
            ax.set_title(
                f"{case}: {NODE_LABELS.get(node, node)} (baseline {t0:.1f} C, "
                f"margin {margin:+.1f} K)",
                loc="left",
                fontsize=9.5,
            )
        handles = [
            Patch(color=LEVER_COLOR, label="design lever"),
            Patch(color=UNCERTAIN_COLOR, label="uncertain input"),
        ]
        pts = {
            r["case"]: f"{r['case']} beta {num(r['beta_deg']):+.0f}"
            + ("" if r.get("attitude", "").startswith("XVV") else f" {r.get('attitude', '')}")
            for r in screen_rows
            if r["variable"] == "baseline"
        }
        points = ", ".join(pts[c] for c in cases if c in pts)
        _title(
            fig,
            "Which inputs move the worst-margin component most?",
            "One-at-a-time screening about the baseline: steady state (orbit-average loads) "
            f"at one point per case ({points}), nominal corner, top 15 variables. Steady "
            "state understates the hot-case maximum against the cyclic matrix. A-OFF bars are "
            "cold-environment values (the tray-finish bar too).",
            handles,
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 9: first power-on.
# ---------------------------------------------------------------------------------------
POWER_ON_PANELS: tuple[tuple[str, str, str, str, float], ...] = (
    ("Coldest lens", "lens_start_c", "hours_lens_m20", "lens_end_c", -20.0),
    ("Motor", "motor_start_c", "hours_motor_m20", "motor_end_c", -20.0),
    ("Visible camera", "vis_camera_start_c", "hours_vis_camera_m5", "vis_camera_end_c", -5.0),
)


def power_on_figure(power_rows: Sequence[Row]) -> Figure:
    """Figure 9: warm-up to the turn-on limits after the first power-on.

    Inputs: power_rows (s5b_power_on.csv rows), every design present is drawn.
    Outputs: Figure, one panel per component.
    Notes: start = steady unpowered on-facility cold state; then Jetson 25 W, instruments
    off. Only the start, the turn-on crossing and the end are tabulated, so the line
    joins the start and the crossing only; the text box gives the crossing time and the
    value at the end of the run per design and corner.
    """
    designs = _design_list(power_rows)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(16.0, 7.0)
        axes = fig.subplots(1, 3, sharey=True)
        if not power_rows:
            _no_data(axes[0], "power-on rows")
        x_max = 1.0
        for ax, (title, c0, ch, c1, lim) in zip(axes, POWER_ON_PANELS, strict=True):
            lines: list[str] = []
            for r in power_rows:
                d, corner = r["design"], r["corner"]
                h, dur = num(r[ch]), num(r["duration_h"])
                pts = [(0.0, num(r[c0]))]
                if math.isfinite(h):
                    pts.append((h, lim))
                    x_max = max(x_max, 1.3 * h)
                ax.plot(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    color=design_color(d),
                    ls="-" if corner == "NOMINAL" else (0, (4, 2)),
                    marker="o",
                    ms=4.5,
                    lw=1.8 if corner == "NOMINAL" else 1.1,
                )
                htxt = f"{h:.1f} h" if math.isfinite(h) else "not reached"
                lines.append(
                    f"{d} {corner.lower()}: {htxt}; {round(num(r[c1])):+d} C at {dur:.0f} h"
                )
            if lines:
                ax.text(
                    0.98,
                    0.02,
                    "\n".join(lines),
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7,
                    color=INK,
                    path_effects=HALO,
                )
            _hline_limit(ax, lim, f"turn-on {lim:.0f} C", "solid")
            ax.set_title(title, loc="left")
            ax.set_xlabel("hours after first power-on (Jetson 25 W)")
        for ax in axes:
            ax.set_xlim(0.0, x_max)
        axes[0].set_ylabel("temperature, deg C")
        betas = sorted({f"{num(r['beta_deg']):+.0f}" for r in power_rows})
        handles: list[Line2D | Patch] = [
            Line2D([], [], color=design_color(d), lw=2.0, label=d) for d in designs
        ]
        handles += [
            Line2D([], [], color=INK2, lw=1.8, label="nominal corner"),
            Line2D([], [], color=INK2, lw=1.1, ls=(0, (4, 2)), label="cold corner"),
        ]
        _title(
            fig,
            "How long after first power-on can the lenses, motor and visible camera be "
            "switched on?",
            f"From the unpowered on-facility cold steady state (beta {', '.join(betas)} deg), "
            "instruments off. Points: tabulated start and turn-on crossing; no full history "
            "is tabulated.",
            handles,
            4,
        )
    return fig


# ---------------------------------------------------------------------------------------
# Shared helpers of the design search (S6) and duty-cycle (S7) figures.
# ---------------------------------------------------------------------------------------
S6_LEVERS: tuple[str, ...] = (
    "port_kickplate_finish",
    "starboard_kickplate_finish",
    "jetson_outer_finish",
    "cavity_finish",
    "assembly_finish",
    "cover_finish",
    "plate_exposed_area_m2",
    "camera_strap_g_w_per_k",
    "heat_pipe",
)
STRAP_RAMP: tuple[str, ...] = ("#9ec5f4", "#3987e5", "#184f95", "#0d366b")
CAVITY_MARKERS: Mapping[str, str] = {"black_anodize": "o", "polished_al": "s"}
S7_HISTORY_NODES: frozenset[str] = frozenset(
    {"vis_camera", "vis_lens_barrel", "vis_lens_front", "motor_stator", "jetson"}
)
S7_TRANSIENT_NODES: tuple[str, ...] = ("vis_camera", "vis_lens_barrel", "motor_stator", "jetson")
REF_DUTIES: tuple[float, ...] = (0.25, 0.5, 0.75)
DUTY_GRAYS: Mapping[float, str] = {0.0: "#3b3a38", 0.25: "#b4b2a9", 0.5: "#7d7b75", 0.75: "#3b3a38"}
OTHER_HOT_NODES: tuple[str, ...] = ("swir_camera", "motor_stator", "jetson", "kick_port_jetson")


def truthy(text: str) -> bool:
    """Return True for a table boolean that reads true.

    Inputs: text (str). Outputs: bool.
    """
    return text.strip().lower() in ("true", "1", "yes")


def cold_ok(row: Row) -> bool:
    """Return whether a design-search row meets the cold-case criterion.

    Inputs: row (Row), s6_search.csv row.
    Outputs: bool.
    Notes: reads ``cold_ok`` (or any column starting with it) when present, otherwise the
    older ``feasible`` column, otherwise a non-negative cyclic cold lens margin.
    """
    for key in row:
        if key.startswith("cold_ok"):
            return truthy(row[key])
    if "feasible" in row:
        return truthy(row["feasible"])
    return num(row.get("cold_lens_margin_c", "")) >= 0.0


def hot_ok(row: Row) -> bool:
    """Return whether a design-search row closes the hot case at the reference duty.

    Inputs: row (Row). Outputs: bool.
    Notes: reads a column starting with ``hot_ok`` when present, otherwise the sign of the
    cyclic hot margin.
    """
    for key in row:
        if key.startswith("hot_ok"):
            return truthy(row[key])
    return num(row.get("hot_margin_c", "")) >= 0.0


def strap_value(text: str) -> float:
    """Return the camera strap end-to-end conductance of a table cell.

    Inputs: text (str), empty for the rated strap. Outputs: float, W/K (the rated strap is
    its nominal end-to-end value, rating plus bolted end).
    """
    v = num(text)
    return v if math.isfinite(v) else camera_strap_g_w_per_k(DesignConfig(), CORNER_NOMINAL)


def _strap_label(g: float, rated: float) -> str:
    """Return the legend text of one strap level.

    Inputs: g (float), W/K; rated (float), the rated strap end-to-end value, W/K.
    Outputs: str.
    """
    if abs(g - rated) < 1e-9:
        return f"strap as built ({g:.2f} W/K end to end)"
    return f"strap {g:g} W/K end to end"


def _strap_colors(rows: Sequence[Row]) -> dict[float, str]:
    """Map every strap level of the rows to a step of one sequential ramp.

    Inputs: rows. Outputs: dict[float, str], light = low conductance.
    """
    levels = sorted({strap_value(r.get("camera_strap_g_w_per_k", "")) for r in rows})
    return {g: STRAP_RAMP[min(i, len(STRAP_RAMP) - 1)] for i, g in enumerate(levels)}


def role_of(row: Row) -> str:
    """Return the role text of a design-search row ('' if none).

    Inputs: row (Row). Outputs: str.
    """
    return row.get("role", "").strip()


def _design_list(rows: Iterable[Row], column: str = "design") -> list[str]:
    """Return the designs of a table, baseline first, then in order of first appearance.

    Inputs: rows; column (str). Outputs: list[str].
    """
    seen: list[str] = []
    for r in rows:
        d = r.get(column, "")
        if d and d not in seen:
            seen.append(d)
    return sorted(seen, key=lambda d: (d != "BASELINE", seen.index(d)))


def _design_handles(designs: Sequence[str]) -> list[Line2D | Patch]:
    """Return one legend line per design (color and line style).

    Inputs: designs. Outputs: list of handles.
    """
    return [
        Line2D([], [], color=design_color(d), ls=design_style(d), lw=2.2, label=d) for d in designs
    ]


def _pareto(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the Pareto front of (cost, benefit) points: smaller cost, larger benefit.

    Inputs: points. Outputs: list of front points sorted by cost.
    """
    front: list[tuple[float, float]] = []
    best = -math.inf
    for c, b in sorted(points, key=lambda p: (p[0], -p[1])):
        if b > best:
            front.append((c, b))
            best = b
    return front


# ---------------------------------------------------------------------------------------
# Figure 10: design search.
# ---------------------------------------------------------------------------------------
def _search_scatter(
    ax: Axes,
    rows: Sequence[Row],
    xcol: str,
    colors: Mapping[float, str],
    dodge: bool,
) -> None:
    """Draw the cyclic-evaluated designs as hot margin against one column.

    Inputs: ax (Axes); rows (stage 2 rows); xcol (str); colors (strap -> color); dodge
    (bool), shift each strap level sideways (for the discrete plate area).
    Outputs: None. Hollow markers fail the cold criterion; named designs are labeled.
    """
    levels = sorted(colors)
    for r in rows:
        x = num(r.get(xcol, ""))
        y = num(r.get("hot_margin_c", ""))
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        g = strap_value(r.get("camera_strap_g_w_per_k", ""))
        if dodge:
            x += 0.0025 * (levels.index(g) - (len(levels) - 1) / 2.0)
        col = colors.get(g, FALLBACK_COLOR)
        mk = CAVITY_MARKERS.get(r.get("cavity_finish", ""), "^")
        ok = cold_ok(r)
        ax.plot(
            [x],
            [y],
            marker=mk,
            ms=6.5,
            ls="none",
            mec=col,
            mew=1.3,
            mfc=col if ok else SURFACE,
            alpha=0.9,
            zorder=4,
        )
        role = role_of(r)
        if role:
            ax.plot([x], [y], marker=mk, ms=11, ls="none", mec=INK, mfc="none", mew=1.4, zorder=5)
            ax.annotate(
                role.replace(";", ", "),
                (x, y),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                color=INK,
                path_effects=HALO,
                zorder=6,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7},
            )
    ax.axhline(0.0, color=INK, lw=1.2)
    ax.text(
        0.01,
        0.0,
        " hot margin = 0",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=8,
        color=INK,
        path_effects=HALO,
    )


def _search_handles(colors: Mapping[float, str], rows: Sequence[Row]) -> list[Line2D | Patch]:
    """Return the legend handles of the search scatter plots.

    Inputs: colors (strap -> color); rows. Outputs: list of handles.
    """
    rated = camera_strap_g_w_per_k(DesignConfig(), CORNER_NOMINAL)
    hs: list[Line2D | Patch] = [
        Patch(color=c, label=_strap_label(g, rated)) for g, c in sorted(colors.items())
    ]
    cavs = sorted({r.get("cavity_finish", "") for r in rows})
    hs += [
        Line2D(
            [],
            [],
            marker=CAVITY_MARKERS.get(c, "^"),
            ls="none",
            color=INK2,
            label=f"cavity {FINISH_LABELS.get(c, c)}",
        )
        for c in cavs
    ]
    hs += [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mec=INK2,
            mfc=SURFACE,
            label="hollow: fails the cold-case lens criterion",
        ),
        Line2D(
            [], [], marker="o", ms=11, ls="none", mec=INK, mfc="none", label="named design (role)"
        ),
    ]
    return hs


def search_plate_figure(search_rows: Sequence[Row]) -> Figure:
    """Figure 10a: cyclic hot margin against exposed plate area for the evaluated designs.

    Inputs: search_rows (s6_search.csv rows). Outputs: Figure.
    Notes: only stage 2 (cyclic) designs; points are shifted sideways by strap level so
    the discrete plate areas do not hide each other. The Pareto front (largest margin for
    a given plate area) is computed here from the plotted designs that meet the cold criterion.
    """
    rows = [r for r in search_rows if truthy(r.get("stage2", "false"))]
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(13.0, 8.0)
        ax = fig.subplots()
        if not rows:
            _no_data(ax, "cyclic (stage 2) design-search rows")
            return fig
        colors = _strap_colors(rows)
        _search_scatter(ax, rows, "plate_exposed_area_m2", colors, True)
        pts = [
            (num(r["plate_exposed_area_m2"]), num(r["hot_margin_c"]))
            for r in rows
            if math.isfinite(num(r.get("hot_margin_c", ""))) and cold_ok(r)
        ]
        front = _pareto(pts)
        if front:
            ax.step(
                [p[0] for p in front],
                [p[1] for p in front],
                where="post",
                color=INK,
                lw=1.4,
                ls=(0, (4, 2)),
                zorder=3,
            )
            ax.annotate(
                "Pareto front (cold criterion met)",
                front[-1],
                xytext=(-200, 10),
                textcoords="offset points",
                fontsize=8.5,
                color=INK,
                path_effects=HALO,
            )
        ax.set_xlabel("exposed mounting plate area, m^2 (points shifted sideways by strap)")
        ax.set_ylabel("hot-case worst raw margin, K (cyclic, reference duty)")
        n_ok = sum(1 for r in rows if hot_ok(r) and cold_ok(r))
        ax.set_title(
            f"{len(rows)} cyclic-evaluated designs; {n_ok} close the hot case and "
            "meet the cold lens criterion",
            loc="left",
        )
        _title(
            fig,
            "How much exposed plate area does each strap and cavity choice need to close "
            "the hot case?",
            "Cyclic B-HOT worst raw margin at the reference duty cycle, nominal corner, each "
            "design at its worst beta. Color: camera strap; marker: cavity finish.",
            _search_handles(colors, rows),
            3,
        )
    return fig


def _best(rows: Iterable[Row], col: str) -> float:
    """Return the largest finite value of one column, or NaN.

    Inputs: rows; col (str). Outputs: float.
    """
    vals = [num(r.get(col, "")) for r in rows]
    fin = [v for v in vals if math.isfinite(v)]
    return max(fin) if fin else math.nan


def lever_value_label(lever: str, value: str) -> str:
    """Return the display label of one lever value.

    Inputs: lever, value (str). Outputs: str.
    """
    vt = value if value else "as built"
    if lever == "camera_strap_g_w_per_k" and value:
        vt = f"{value} W/K"
    return f"{VARIABLE_LABELS.get(lever, lever).split(' (')[0]}: {FINISH_LABELS.get(vt, vt)}"


def lever_values(rows: Sequence[Row], lever: str) -> list[str]:
    """Return the values of one lever present in the table, in a natural order.

    Inputs: rows; lever (str). Outputs: list[str].
    """
    return sorted(
        {r.get(lever, "") for r in rows},
        key=lambda v: (strap_value(v) if lever == "camera_strap_g_w_per_k" else num(v), v),
    )


def search_lever_figure(search_rows: Sequence[Row]) -> Figure:
    """Figure 10b: best achievable hot margin per lever value, and the paired finish effects.

    Inputs: search_rows (s6_search.csv rows). Outputs: Figure, two panels.
    Notes: left: for each value of each lever (values read from the table), the largest
    cyclic hot margin among the evaluated designs that meet the cold criterion (filled,
    the decision value), among all evaluated designs (hollow), and the largest steady
    margin over every design (small gray). Right: for every pair of designs that differ
    only in one finish (port kickplate, starboard kickplate, Jetson outer face) between
    AZ-93 and silver Teflon 10 mil, the difference silver Teflon minus AZ-93, steady over
    all pairs and cyclic over the pairs where both designs were evaluated.
    """
    levers = [lv for lv in S6_LEVERS if any(lv in r for r in search_rows)]
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(17.0, 10.5)
        axes = fig.subplots(1, 2, width_ratios=(1.1, 1.0))
        if not search_rows:
            _no_data(axes[0], "design-search rows")
            _no_data(axes[1], "design-search rows")
            return fig
        ax = axes[0]
        pos: list[float] = []
        labs: list[str] = []
        y = 0.0
        for lv in levers:
            for v in lever_values(search_rows, lv):
                sel = [r for r in search_rows if r.get(lv, "") == v]
                cyc = [r for r in sel if truthy(r.get("stage2", "false"))]
                st = _best(sel, "hot_margin_steady_c")
                cy_all = _best(cyc, "hot_margin_c")
                cy_ok = _best([r for r in cyc if cold_ok(r)], "hot_margin_c")
                if math.isfinite(st):
                    ax.plot([st], [y], "o", color=UNCERTAIN_COLOR, ms=4.5, zorder=2)
                if math.isfinite(cy_all):
                    ax.plot([cy_all], [y], "o", mfc=SURFACE, mec=INK, ms=8, mew=1.4, zorder=3)
                if math.isfinite(cy_ok):
                    ax.plot([cy_ok], [y], "o", color=INK, ms=8, zorder=4)
                    ax.text(
                        cy_ok,
                        y - 0.32,
                        f"{cy_ok:+.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color=INK,
                        path_effects=HALO,
                        zorder=5,
                    )
                if math.isfinite(cy_ok) and math.isfinite(cy_all):
                    ax.plot([cy_ok, cy_all], [y, y], color=AXIS, lw=1.0, zorder=1)
                pos.append(y)
                labs.append(lever_value_label(lv, v))
                y += 1.0
            y += 0.6
        ax.set_yticks(pos)
        ax.set_yticklabels(labs, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0.0, color=INK, lw=1.1)
        ax.set_xlabel("best hot-case worst raw margin with this lever value, K")
        ax.set_title("Best achievable hot margin per lever value", loc="left")
        _paired_coating_panel(axes[1], search_rows)
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                color=INK,
                label="cyclic, designs that meet the cold lens criterion (decision value)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                mfc=SURFACE,
                mec=INK,
                label="cyclic, every evaluated design",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="none",
                color=UNCERTAIN_COLOR,
                ms=4.5,
                label="steady, every design (overstates)",
            ),
        ]
        _title(
            fig,
            "Which passive levers buy hot margin, and what does silver Teflon change against "
            "AZ-93?",
            "Reference duty cycle, nominal corner, cold criterion as tabulated (cold_ok or "
            "feasible). Right panel boxes: quartiles; whiskers: range; dots when fewer than "
            "five pairs.",
            handles,
        )
    return fig


PAIRED_LEVERS: tuple[tuple[str, str], ...] = (
    ("port_kickplate_finish", "port kickplate"),
    ("starboard_kickplate_finish", "starboard kickplate"),
    ("jetson_outer_finish", "Jetson outer face"),
)
PAIRED_METRICS: tuple[tuple[str, str, bool], ...] = (
    ("hot_margin_steady_c", "hot margin, steady", False),
    ("hot_margin_c", "hot margin, cyclic", True),
    ("cold_lens_margin_steady_c", "cold lens margin, steady", False),
    ("cold_lens_margin_c", "cold lens margin, cyclic", True),
    ("off_lens_min_c", "off-facility coldest lens", False),
    ("off_lens_max_c", "off-facility warmest lens", False),
)


def paired_effects(
    rows: Sequence[Row], lever: str, a: str = "az93", b: str = "silver_teflon_10mil"
) -> dict[str, list[float]]:
    """Return the paired differences b minus a of one finish lever, per outcome column.

    Inputs: rows (s6_search.csv rows); lever (str); a, b (str), the two finish keys.
    Outputs: dict column -> list of differences (K); cyclic columns use only pairs where
    both designs were evaluated with cyclic transients. Empty lists when the lever or a
    value is absent.
    """
    out: dict[str, list[float]] = {m[0]: [] for m in PAIRED_METRICS}
    if not rows or lever not in rows[0]:
        return out
    others = [lv for lv in S6_LEVERS if lv != lever and lv in rows[0]]
    by: dict[tuple[str, ...], dict[str, Row]] = {}
    for r in rows:
        by.setdefault(tuple(r.get(o, "") for o in others), {})[r.get(lever, "")] = r
    for pair in by.values():
        if a not in pair or b not in pair:
            continue
        ra, rb = pair[a], pair[b]
        for col, _, cyclic in PAIRED_METRICS:
            if cyclic and not (truthy(ra.get("stage2", "")) and truthy(rb.get("stage2", ""))):
                continue
            dv = num(rb.get(col, "")) - num(ra.get(col, ""))
            if math.isfinite(dv):
                out[col].append(dv)
    return out


def _paired_coating_panel(ax: Axes, rows: Sequence[Row]) -> None:
    """Draw the silver Teflon minus AZ-93 paired differences per finish lever and outcome.

    Inputs: ax (Axes); rows (s6_search.csv rows). Outputs: None.
    Notes: levers or outcomes without pairs are left out; a lever with only one of the
    two finishes (for example a Jetson face without AZ-93 rows) has no pairs.
    """
    data: list[list[float]] = []
    names: list[str] = []
    for lever, lname in PAIRED_LEVERS:
        eff = paired_effects(rows, lever)
        for col, mname, _ in PAIRED_METRICS:
            if eff[col]:
                data.append(eff[col])
                names.append(f"{lname}: {mname}")
    if not data:
        _no_data(ax, "paired AZ-93 / silver Teflon designs")
        return
    col_fill = finish_color("silver_teflon_10mil")
    for y, d in enumerate(data):
        arr = np.asarray(d, dtype=np.float64)  # np.ndarray[float64, (P,)]
        q = np.percentile(arr, [0, 25, 50, 75, 100])
        if arr.size >= 5:
            ax.plot([q[0], q[4]], [y, y], color=INK2, lw=1.0)
            ax.add_patch(
                Rectangle(
                    (q[1], y - 0.28), q[3] - q[1], 0.56, fc=col_fill, ec=INK2, lw=0.8, alpha=0.85
                )
            )
            ax.plot([q[2], q[2]], [y - 0.28, y + 0.28], color=INK, lw=1.8)
        else:
            ax.plot(arr, [y] * arr.size, "o", color=col_fill, mec=INK2, ms=6)
        ax.text(
            q[4],
            y,
            f"  median {q[2]:+.1f} (n={arr.size})",
            va="center",
            fontsize=7.5,
            color=INK,
            path_effects=HALO,
        )
    ax.set_yticks(list(range(len(data))))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0.0, color=INK, lw=1.1)
    span = max([abs(v) for d in data for v in d] + [1.0])
    ax.set_xlim(-span * 1.15, span * 2.0)
    ax.set_xlabel("silver Teflon 10 mil minus AZ-93 on one surface, all else equal, K")
    ax.set_title("Paired finish effect (the coating question)", loc="left")


def search_tradeoff_figure(search_rows: Sequence[Row]) -> Figure:
    """Figure 10c: hot margin against the cold and off-facility outcomes.

    Inputs: search_rows (s6_search.csv rows). Outputs: Figure, three panels sharing y.
    Notes: cyclic-evaluated designs; x = cyclic cold lens survival margin, off-facility
    warmest lens (hot environment) and off-facility coldest lens (steady survey of the
    scanned attitudes and betas).
    """
    rows = [r for r in search_rows if truthy(r.get("stage2", "false"))]
    panels = (
        ("cold_lens_margin_c", "on-facility cold lens survival margin, K", 0.0, "margin 0"),
        ("off_lens_max_c", "off-facility warmest lens, deg C", 60.0, "60 C lens limit"),
        ("off_lens_min_c", "off-facility coldest lens, deg C", -20.0, "-20 C lens limit"),
    )
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(17.0, 7.0)
        axes = fig.subplots(1, 3, sharey=True)
        if not rows:
            for ax in axes:
                _no_data(ax, "cyclic design-search rows")
            return fig
        colors = _strap_colors(rows)
        for ax, (col, xlabel, xline, xtext) in zip(axes, panels, strict=True):
            _search_scatter(ax, rows, col, colors, False)
            ax.axvline(xline, color=INK, lw=1.1, ls=(0, (4, 2)))
            ax.text(
                xline,
                1.0,
                xtext,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("hot-case worst raw margin, K (cyclic, reference duty)")
        _title(
            fig,
            "What do the designs that close the hot case give up in the cold case and "
            "off-facility?",
            "Cyclic-evaluated designs, nominal corner. Off-facility values: steady survey, "
            "unpowered, worst attitude and beta. Color: camera strap; marker: cavity finish.",
            _search_handles(colors, rows),
            3,
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figures 11 and 12: duty-cycle curves and largest sustainable duty cycle.
# ---------------------------------------------------------------------------------------
def _corner_band(
    ax: Axes,
    x: FloatArray,
    lo: tuple[FloatArray, FloatArray],
    hi: tuple[FloatArray, FloatArray],
    color: str,
) -> None:
    """Shade the band between two corner curves on the nominal curve's x values.

    Inputs: ax (Axes); x (FloatArray (N,)), nominal x values; lo, hi (tuple of x and y
    arrays), the cold and hot corner curves; color (str).
    Outputs: None. Nothing is drawn unless both corner curves have two or more points;
    the corners are interpolated onto the nominal x inside their own range only.
    """
    if x.size < 2 or lo[0].size < 2 or hi[0].size < 2:
        return
    m = (x >= max(lo[0][0], hi[0][0])) & (x <= min(lo[0][-1], hi[0][-1]))
    xs = x[m]
    if xs.size < 2:
        return
    ax.fill_between(
        xs, np.interp(xs, lo[0], lo[1]), np.interp(xs, hi[0], hi[1]), color=color, alpha=0.15, lw=0
    )


def _hot_runs(runs: Sequence[Row]) -> list[Row]:
    """Return the converged hot-case duty runs.

    Inputs: runs (s7_duty_runs.csv rows). Outputs: list[Row].
    """
    return [
        r
        for r in runs
        if r.get("case") == "B-HOT"
        and r.get("study", "S7-hot") == "S7-hot"
        and r.get("converged", "true") == "true"
    ]


def governing_hot_beta(runs: Sequence[Row], design: str, duty: float = 0.5) -> float:
    """Return the beta of the smallest hot margin of a design near a duty cycle.

    Inputs: runs (hot runs); design (str); duty (float), the reference duty cycle.
    Outputs: float, deg (NaN without runs).
    Notes: nominal corner, ONE pattern; the duty closest to the reference is used per beta.
    """
    best: dict[float, tuple[float, float]] = {}
    for r in runs:
        if r["design"] != design or r["corner"] != "NOMINAL" or r["pattern"] != "ONE":
            continue
        m = num(r.get("margin_c", ""))
        if not math.isfinite(m) or r.get("limit_kind") != "hot_operating":
            continue
        b, dd = num(r["beta_deg"]), abs(num(r["duty"]) - duty)
        cur = best.get(b)
        if cur is None or dd < cur[0] - 1e-9 or (abs(dd - cur[0]) < 1e-9 and m < cur[1]):
            best[b] = (dd, m)
    if not best:
        return math.nan
    return min(best, key=lambda b: best[b][1])


def _duty_curve(
    runs: Sequence[Row],
    design: str,
    corner: str,
    beta: float,
    nodes: Sequence[str],
    field: str,
    use_max: bool,
) -> tuple[FloatArray, FloatArray]:
    """Return a node-group value against the actual duty cycle (ONE pattern).

    Inputs: runs; design, corner (str); beta (float); nodes; field (str), t_max_c or
    margin_c; use_max (bool), reduce by max (True) or min.
    Outputs: tuple (duty (D,), value (D,)) sorted by duty; clipped duplicates merged.
    """
    acc: dict[float, float] = {}
    for r in runs:
        if (
            r["design"] != design
            or r["corner"] != corner
            or r["pattern"] != "ONE"
            or num(r["beta_deg"]) != beta
            or r["node"] not in nodes
        ):
            continue
        if field == "margin_c" and r.get("limit_kind") != "hot_operating":
            continue
        v = num(r.get(field, ""))
        if not math.isfinite(v):
            continue
        d = round(num(r.get("duty_actual", r["duty"])), 4)
        cur = acc.get(d)
        if cur is None or (v > cur if use_max else v < cur):
            acc[d] = v
    ds = sorted(acc)
    return np.array(ds, dtype=np.float64), np.array([acc[d] for d in ds], dtype=np.float64)


def governing_nodes(
    runs: Sequence[Row],
) -> dict[tuple[str, str, float, float], tuple[str, float]]:
    """Return the governing (smallest hot margin) node of every hot duty run.

    Inputs: runs (hot runs). Outputs: dict (design, corner, beta, actual duty) ->
    (node, margin K); ONE pattern only.
    """
    out: dict[tuple[str, str, float, float], tuple[str, float]] = {}
    for r in runs:
        if r.get("pattern") != "ONE" or r.get("limit_kind") != "hot_operating":
            continue
        m = num(r.get("margin_c", ""))
        if not math.isfinite(m):
            continue
        key = (
            r["design"],
            r["corner"],
            num(r["beta_deg"]),
            round(num(r.get("duty_actual", r["duty"])), 4),
        )
        cur = out.get(key)
        if cur is None or m < cur[1]:
            out[key] = (r["node"], m)
    return out


NODE_SHORT: Mapping[str, str] = {
    "vis_camera": "camera",
    "motor_stator": "motor",
    "swir_camera": "SWIR cam",
    "jetson": "Jetson",
    "kick_port_jetson": "port plate",
    "vis_lens_barrel": "lens",
    "vis_lens_front": "lens",
    "swir_lens": "SWIR lens",
}


def _cap_of(runs: Sequence[Row], beta: float) -> float:
    """Return the largest duty cycle that fits in the sunlit arc at a beta (ONE pattern).

    Inputs: runs; beta (float). Outputs: float (NaN if unknown).
    """
    for r in runs:
        if num(r["beta_deg"]) == beta and r["pattern"] == "ONE":
            v = num(r.get("max_fitting_duty", ""))
            if math.isfinite(v):
                return v
    return math.nan


def duty_curves_figure(runs: Sequence[Row], betas: Sequence[float] = (0.0, 60.0, 75.0)) -> Figure:
    """Figure 11: peak temperature of the limited nodes against duty cycle.

    Inputs: runs (s7_duty_runs.csv rows); betas (Sequence[float]), fixed-beta columns
    shown after the governing-beta column.
    Outputs: Figure, rows = visible camera / warmest lens / worst other node margin,
    columns = each design at its own governing beta, then the fixed betas.
    Notes: nominal corner lines, cold-to-hot corner band on the visible camera row, ONE
    pattern; x is the duty cycle after clipping to the sunlit arc, and the dotted vertical
    line is that cap.
    """
    hot = _hot_runs(runs)
    designs = _design_list(hot)
    gov = {d: governing_hot_beta(hot, d) for d in designs}
    gnodes = governing_nodes(hot)
    present = {num(r["beta_deg"]) for r in hot}
    cols: list[float | None] = [None] + [b for b in betas if b in present]
    rows_spec = (
        (
            ("vis_camera",),
            "t_max_c",
            True,
            "visible camera peak, deg C",
            _limit_c("vis_camera", "hot_operating"),
        ),
        (
            LENS_NODES,
            "t_max_c",
            True,
            "warmest lens peak, deg C",
            _limit_c("vis_lens_barrel", "hot_operating"),
        ),
        (
            OTHER_HOT_NODES,
            "margin_c",
            False,
            "worst margin of SWIR camera, motor,\nJetson die and port plate, K",
            0.0,
        ),
    )
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(4.2 * len(cols) + 1.0, 11.0)
        axes = fig.subplots(len(rows_spec), len(cols), sharex=True, sharey="row", squeeze=False)
        if not designs:
            _no_data(axes[0, 0], "S7 hot duty runs")
        for j, col in enumerate(cols):
            for i, (nodes, field, use_max, ylabel, lim) in enumerate(rows_spec):
                ax = axes[i, j]
                for d in designs:
                    beta = gov[d] if col is None else col
                    if not math.isfinite(beta):
                        continue
                    x, y = _duty_curve(hot, d, "NOMINAL", beta, nodes, field, use_max)
                    xl, yl = _duty_curve(hot, d, "COLD", beta, nodes, field, use_max)
                    xh, yh = _duty_curve(hot, d, "HOT", beta, nodes, field, use_max)
                    if i == 0:
                        _corner_band(ax, x, (xl, yl), (xh, yh), design_color(d))
                    ax.plot(
                        x, y, color=design_color(d), ls=design_style(d), lw=1.9, marker="o", ms=2.5
                    )
                    if field == "margin_c":
                        for corner, mk in (("NOMINAL", "P"), ("HOT", "X")):
                            for (gd, gc, gb, gdu), (gn, gm) in gnodes.items():
                                if gd == d and gc == corner and gb == beta and gn != "vis_camera":
                                    ax.plot(
                                        [gdu],
                                        [gm],
                                        mk,
                                        ms=8,
                                        mec=INK,
                                        mfc=design_color(d),
                                        zorder=6,
                                    )
                    if col is None:
                        cap = _cap_of(hot, beta)
                        if math.isfinite(cap) and cap < 1.0:
                            ax.axvline(cap, color=design_color(d), lw=0.9, ls=(0, (1, 2)))
                if col is not None:
                    cap = _cap_of(hot, col)
                    if math.isfinite(cap):
                        ax.axvline(cap, color=INK, lw=1.0, ls=(0, (1, 2)))
                        ax.text(
                            cap,
                            0.98,
                            " sunlit-arc cap",
                            transform=ax.get_xaxis_transform(),
                            fontsize=7,
                            va="top",
                            ha="right" if cap > 0.8 else "left",
                            color=INK,
                            path_effects=HALO,
                        )
                if field == "margin_c":
                    _hline_limit(ax, 0.0, "margin 0", "solid")
                else:
                    _hline_limit(ax, lim, f"{lim:.0f} C limit", "solid")
                if j == 0:
                    ax.set_ylabel(ylabel)
                if i == 0:
                    ttl = (
                        "each design at its governing beta"
                        if col is None
                        else f"beta {col:+.0f} deg"
                    )
                    ax.set_title(ttl, loc="left")
                if i == len(rows_spec) - 1:
                    ax.set_xlabel("duty cycle (fraction of time at full power)")
                ax.set_xlim(0.0, 1.0)
        gtext = ", ".join(f"{d} {gov[d]:+.0f}" for d in designs if math.isfinite(gov[d]))
        _title(
            fig,
            "How hot do the limited components get as the duty cycle rises?",
            "Orbit maxima, one imaging window per orbit centred on noon, nominal corner "
            f"(top row band: cold to hot corner). Governing beta (deg): {gtext}. Bottom row "
            "markers: runs where a node other than the visible camera has the smallest margin "
            "(plus: nominal corner, cross: hot corner, plotted at that node's margin).",
            _design_handles(designs)
            + [
                Line2D(
                    [],
                    [],
                    marker="P",
                    ls="none",
                    mec=INK,
                    mfc=MUTED,
                    ms=8,
                    label="other node governs, nominal",
                ),
                Line2D(
                    [],
                    [],
                    marker="X",
                    ls="none",
                    mec=INK,
                    mfc=MUTED,
                    ms=8,
                    label="other node governs, hot corner",
                ),
            ],
            4,
        )
    return fig


def sustainable_figure(sust_rows: Sequence[Row], fit_rows: Sequence[Row]) -> Figure:
    """Figure 12: largest sustainable duty cycle against beta and per imaging pattern.

    Inputs: sust_rows (s7_sustainable.csv rows); fit_rows (s7_duty_fit.csv rows).
    Outputs: Figure, two panels.
    Notes: left: ONE pattern against beta, nominal line, cold-to-hot corner band, hollow
    markers where the sunlit arc (not a temperature) sets the value, and the sunlit-arc
    cap as its own line. Right: the patterns at the design's governing beta when the
    table has patterns there, otherwise at the beta that has them (stated per design).
    """
    designs = _design_list(sust_rows)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(16.0, 7.2)
        axes = fig.subplots(1, 2, width_ratios=(1.35, 1.0))
        ax = axes[0]
        if not designs:
            _no_data(ax, "sustainable duty rows")
            _no_data(axes[1], "sustainable duty rows")
            return fig
        cap = sorted(
            (num(r["beta_deg"]), num(r["max_fitting_duty"]))
            for r in fit_rows
            if r.get("pattern") == "ONE"
        )
        if cap:
            ax.plot(
                [c[0] for c in cap],
                [c[1] for c in cap],
                color=INK,
                lw=1.4,
                ls=(0, (1, 2)),
                label="sunlit-arc cap (one window)",
            )
        for d in designs:
            pts: dict[str, dict[float, Row]] = {}
            for r in sust_rows:
                if r["design"] == d and r["pattern"] == "ONE":
                    pts.setdefault(r["corner"], {})[num(r["beta_deg"])] = r
            nom = pts.get("NOMINAL", {})
            bs = sorted(nom)
            lo, hi = pts.get("COLD", {}), pts.get("HOT", {})
            bb = [b for b in bs if b in lo and b in hi]
            if bb:
                ax.fill_between(
                    bb,
                    [num(hi[b]["sustainable_duty"]) for b in bb],
                    [num(lo[b]["sustainable_duty"]) for b in bb],
                    color=design_color(d),
                    alpha=0.09,
                    lw=0,
                )
            ax.plot(
                bs,
                [num(nom[b]["sustainable_duty"]) for b in bs],
                color=design_color(d),
                ls=design_style(d),
                lw=2.0,
                label=d,
            )
            for b in bs:
                arc = nom[b].get("limited_by", "") == "sunlit_arc"
                ax.plot(
                    [b],
                    [num(nom[b]["sustainable_duty"])],
                    "o",
                    ms=5.5,
                    mec=design_color(d),
                    mfc=SURFACE if arc else design_color(d),
                )
        for r in sust_rows:
            gn = r.get("governing_node", "")
            if r["pattern"] != "ONE" or gn in ("", "vis_camera"):
                continue
            if r.get("limited_by", "") != "hot_limit":
                continue
            xb, yv = num(r["beta_deg"]), num(r["sustainable_duty"])
            ax.plot([xb], [yv], "X", ms=9, mec=INK, mfc=design_color(r["design"]), zorder=7)
            ax.annotate(
                f"{NODE_SHORT.get(gn, gn)} ({r['corner'].lower()})",
                (xb, yv),
                xytext=(6, -10),
                textcoords="offset points",
                fontsize=7,
                color=INK,
                path_effects=HALO,
            )
        ax.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)))
        ax.text(
            1.0,
            0.5,
            " 50 percent (owner's representative value)",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=INK2,
            path_effects=HALO,
        )
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("solar beta angle, deg")
        ax.set_ylabel("largest sustainable duty cycle (one window per orbit)")
        ax.set_title("Against beta (filled: temperature-limited; hollow: sunlit arc)", loc="left")
        ax.legend(loc="lower left", fontsize=8)
        _pattern_panel(axes[1], sust_rows, designs)
        _title(
            fig,
            "What is the largest duty cycle each design can sustain?",
            "Every limited node inside its hot operating limit, interpolated between cyclic "
            "runs. Line: nominal corner; band and whiskers: cold to hot corner. Cross: a "
            "node other than the visible camera sets the value (node and corner named).",
        )
    return fig


def _pattern_panel(ax: Axes, sust_rows: Sequence[Row], designs: Sequence[str]) -> None:
    """Draw the sustainable duty per imaging pattern, one group per pattern.

    Inputs: ax (Axes); sust_rows; designs. Outputs: None.
    """
    patterns = [
        p for p in ("ONE", "TWO", "FOUR", "ALT2") if any(r["pattern"] == p for r in sust_rows)
    ]
    width = 0.8 / max(len(designs), 1)
    for k, d in enumerate(designs):
        rows = [r for r in sust_rows if r["design"] == d]
        multi = {num(r["beta_deg"]) for r in rows if r["pattern"] != "ONE"}
        if not multi:
            continue
        beta = max(multi, key=lambda b: (abs(b), b))
        sel = {(r["pattern"], r["corner"]): r for r in rows if num(r["beta_deg"]) == beta}
        for i, p in enumerate(patterns):
            x = i - 0.4 + width * (k + 0.5)
            nom = sel.get((p, "NOMINAL"))
            if nom is None:
                continue
            v = num(nom["sustainable_duty"])
            lo = num(sel[(p, "HOT")]["sustainable_duty"]) if (p, "HOT") in sel else v
            hi = num(sel[(p, "COLD")]["sustainable_duty"]) if (p, "COLD") in sel else v
            ax.plot([x, x], [lo, hi], color=design_color(d), lw=1.4)
            arc = nom.get("limited_by", "") == "sunlit_arc"
            ax.plot(
                [x],
                [v],
                "o",
                ms=7,
                mec=design_color(d),
                mfc=SURFACE if arc else design_color(d),
                label=f"{d} (beta {beta:+.0f})" if i == 0 else None,
            )
    ax.set_xticks(range(len(patterns)))
    names = {
        "ONE": "one window",
        "TWO": "two windows",
        "FOUR": "four windows",
        "ALT2": "every second orbit",
    }
    ax.set_xticklabels([names.get(p, p) for p in patterns])
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("largest sustainable duty cycle")
    ax.set_title("Per imaging pattern (hollow: set by the sunlit arc)", loc="left")
    ax.legend(loc="upper right", fontsize=7.5)


# ---------------------------------------------------------------------------------------
# Figure 13: duty-cycle transients.
# ---------------------------------------------------------------------------------------
def _history_series(
    hist: Sequence[Row], case: str
) -> dict[tuple[str, float, float, str], tuple[float, list[tuple[float, float]]]]:
    """Group history rows by (design, beta, duty, node).

    Inputs: hist (s7_histories.csv rows); case (str).
    Outputs: dict -> (duty_actual, sorted (minutes, deg C) points).
    """
    out: dict[tuple[str, float, float, str], tuple[float, list[tuple[float, float]]]] = {}
    for r in hist:
        if r.get("case") != case or r.get("pattern", "ONE") != "ONE":
            continue
        key = (r["design"], num(r["beta_deg"]), num(r["duty"]), r["node"])
        cur = out.setdefault(key, (num(r.get("duty_actual", r["duty"])), []))
        cur[1].append((num(r["t_s"]) / 60.0, num(r["temp_c"])))
    for v in out.values():
        v[1].sort()
    return out


def _duty_color(duty: float, design: str) -> str:
    """Return the line color of one duty cycle in the transient figures.

    Inputs: duty (float); design (str). Outputs: str: grays for the reference duties, the
    design color for any other (the largest sustainable) duty.
    """
    for ref, col in DUTY_GRAYS.items():
        if abs(duty - ref) < 1e-6:
            return col
    return design_color(design)


def duty_transient_figure(
    hist: Sequence[Row],
    intervals: Sequence[Row],
    runs: Sequence[Row],
    beta: float | None,
    sust_rows: Sequence[Row] = (),
) -> Figure:
    """Figure 13: last-period histories of each design at several duty cycles.

    Inputs: hist (s7_histories.csv rows); intervals (s7_intervals.csv rows); runs
    (s7_duty_runs.csv rows, for the governing beta); beta (float | None), None = each
    design at its governing hot beta; sust_rows (s7_sustainable.csv rows), optional, to
    name a governing node other than the visible camera in the row label.
    Outputs: Figure, rows = designs, columns = visible camera, visible lens barrel, motor,
    Jetson die.
    Notes: grays = 25 / 50 / 75 percent, colored = largest sustainable duty; the strips at
    the bottom of each panel are the imaging windows of each duty; gray band = eclipse.
    """
    series = _history_series(hist, "B-HOT")
    hot = _hot_runs(runs)
    designs = _design_list(hist)
    designs = [d for d in designs if any(k[0] == d for k in series)]
    with matplotlib.rc_context(STYLE):
        nrow = max(len(designs), 1)
        fig = _new_figure(17.0, 2.45 * nrow + 1.8)
        axes = fig.subplots(nrow, len(S7_TRANSIENT_NODES), sharex=True, squeeze=False)
        if not designs:
            _no_data(axes[0, 0], "S7 hot-case histories")
        for i, d in enumerate(designs):
            b = governing_hot_beta(hot, d) if beta is None else beta
            keys = sorted({k[2] for k in series if k[0] == d and k[1] == b})
            other = sorted(
                {
                    f"{NODE_SHORT.get(r['governing_node'], r['governing_node'])} "
                    f"({r['corner'].lower()})"
                    for r in sust_rows
                    if r["design"] == d
                    and num(r["beta_deg"]) == b
                    and r.get("pattern", "ONE") == "ONE"
                    and r.get("governing_node", "") not in ("", "vis_camera")
                }
            )
            gov_txt = f"\nlimit set by {', '.join(other)}" if other else ""
            for j, node in enumerate(S7_TRANSIENT_NODES):
                ax = axes[i, j]
                for duty in keys:
                    item = series.get((d, b, duty, node))
                    if item is None:
                        continue
                    act, pts = item
                    sust = all(abs(duty - ref) > 1e-6 for ref in DUTY_GRAYS)
                    ax.plot(
                        [p[0] for p in pts],
                        [p[1] for p in pts],
                        color=_duty_color(duty, d),
                        lw=2.2 if sust else 1.4,
                        ls=design_style(d) if sust else "-",
                    )
                _hline_limit(ax, _limit_c(node, "hot_operating"), "hot operating", "solid")
                _shade_s7(ax, intervals, "B-HOT", d, b, keys)
                if i == 0:
                    ax.set_title(NODE_LABELS.get(node, node), loc="left")
                if j == 0:
                    ax.set_ylabel(f"{d}\nbeta {b:+.0f} deg{gov_txt}\ndeg C", fontsize=8)
                if i == nrow - 1:
                    ax.set_xlabel("time from orbit noon, min")
                ax.set_xlim(0.0, PERIOD_MIN)
        handles: list[Line2D | Patch] = [
            Line2D([], [], color=c, lw=1.6, label=f"duty {ref:.0%}")
            for ref, c in DUTY_GRAYS.items()
            if ref > 0
        ]
        handles += [
            Line2D([], [], color=INK2, lw=2.4, label="largest sustainable duty (design color)"),
            Patch(color=ECLIPSE_FILL, label="eclipse"),
            Patch(color=MUTED, label="imaging windows: bottom strips, one per duty"),
        ]
        where = "its governing hot beta" if beta is None else f"beta {beta:+.0f} deg"
        _title(
            fig,
            f"How does each design swing over one orbit at {where} as the duty cycle changes?",
            "Last converged orbit, B-HOT, nominal corner, one window per orbit. A duty that "
            "does not fit the sunlit arc is clipped (actual duty in the tables).",
            handles,
        )
    return fig


def _shade_s7(
    ax: Axes,
    intervals: Sequence[Row],
    case: str,
    design: str,
    beta: float,
    duties: Sequence[float],
) -> None:
    """Shade eclipse and draw one imaging strip per duty in a band below the data.

    Inputs: ax (Axes); intervals (s7_intervals.csv rows); case, design (str); beta
    (float); duties (Sequence[float]). Outputs: None.
    Notes: call it after the lines are drawn: it lowers the y limit to make a free band
    for the strips, so the strips never cover a temperature trace.
    """
    sel = [
        r
        for r in intervals
        if r["case"] == case
        and r["design"] == design
        and num(r["beta_deg"]) == beta
        and r.get("pattern", "ONE") == "ONE"
    ]
    done: set[tuple[float, float]] = set()
    for r in sel:
        t0, t1 = num(r["t_start_s"]) / 60.0, num(r["t_end_s"]) / 60.0
        if r["kind"] == "eclipse" and (t0, t1) not in done:
            ax.axvspan(t0, t1, color=ECLIPSE_FILL, lw=0, zorder=0)
            done.add((t0, t1))
    n = max(len(duties), 1)
    lo, hi = ax.get_ylim()
    band = 0.028 * n + 0.02
    ax.set_ylim(lo - (hi - lo) * band / (1.0 - band), hi)
    for k, duty in enumerate(sorted(duties)):
        for r in sel:
            if r["kind"] != "imaging" or abs(num(r["duty"]) - duty) > 1e-6:
                continue
            t0, t1 = num(r["t_start_s"]) / 60.0, num(r["t_end_s"]) / 60.0
            ax.axvspan(
                t0,
                t1,
                ymin=0.008 + 0.028 * k,
                ymax=0.026 + 0.028 * k,
                color=_duty_color(duty, design),
                lw=0,
                zorder=1,
            )


# ---------------------------------------------------------------------------------------
# Figure 14: cold case.
# ---------------------------------------------------------------------------------------
def _cold_runs(runs: Sequence[Row]) -> list[Row]:
    """Return the converged cold-case duty runs.

    Inputs: runs (s7_duty_runs.csv rows). Outputs: list[Row].
    """
    return [
        r
        for r in runs
        if r.get("case") == "C-COLD"
        and r.get("study", "S7-cold") == "S7-cold"
        and r.get("converged", "true") == "true"
    ]


def governing_cold_beta(cold: Sequence[Row], design: str) -> float:
    """Return the beta with the coldest lens at duty 0 and the reference Jetson power.

    Inputs: cold (cold runs); design (str). Outputs: float (NaN without runs).
    """
    best: dict[float, float] = {}
    for r in cold:
        if (
            r["design"] != design
            or r["corner"] != "NOMINAL"
            or num(r["duty"]) != 0.0
            or r["node"] not in LENS_NODES
            or r["jetson_sun_w"] != r["jetson_eclipse_w"]
        ):
            continue
        if abs(num(r["jetson_sun_w"]) - 10.0) > 1e-6:
            continue
        b = num(r["beta_deg"])
        best[b] = min(best.get(b, math.inf), num(r["t_min_c"]))
    return min(best, key=lambda b: best[b]) if best else math.nan


def _power_curve(
    cold: Sequence[Row],
    design: str,
    corner: str,
    beta: float | None,
    nodes: Sequence[str],
    heater: bool,
) -> tuple[FloatArray, FloatArray]:
    """Return the node-group minimum against Jetson power (instrument off).

    Inputs: cold; design, corner (str); beta (float | None), None = the minimum over every
    beta in the table; nodes; heater (bool), False = constant power in sun and eclipse
    (x = that power), True = 10 W in sun with x W in eclipse.
    Outputs: tuple (power (P,), minimum (P,)).
    """
    acc: dict[float, float] = {}
    for r in cold:
        if (
            r["design"] != design
            or r["corner"] != corner
            or (beta is not None and num(r["beta_deg"]) != beta)
            or num(r["duty"]) != 0.0
            or r["node"] not in nodes
        ):
            continue
        ps, pe = num(r["jetson_sun_w"]), num(r["jetson_eclipse_w"])
        if heater != (ps != pe):
            continue
        x = pe if heater else ps
        acc[x] = min(acc.get(x, math.inf), num(r["t_min_c"]))
    if heater:
        for r in cold:
            if (
                r["design"] == design
                and r["corner"] == corner
                and (beta is None or num(r["beta_deg"]) == beta)
                and num(r["duty"]) == 0.0
                and r["node"] in nodes
                and num(r["jetson_sun_w"]) == 10.0
                and num(r["jetson_eclipse_w"]) == 10.0
            ):
                acc[10.0] = min(acc.get(10.0, math.inf), num(r["t_min_c"]))
    xs = sorted(acc)
    return np.array(xs, dtype=np.float64), np.array([acc[x] for x in xs], dtype=np.float64)


def heater_mode_minimum(
    cold: Sequence[Row], design: str, corner: str, nodes: Sequence[str]
) -> tuple[float, float, float]:
    """Return the worst minimum over betas with the largest eclipse-heater setting.

    Inputs: cold (cold runs); design, corner (str); nodes.
    Outputs: tuple (sun W, eclipse W, minimum deg C) of the run with the largest eclipse
    power among the runs whose eclipse power exceeds the sun power; NaNs if none.
    """
    best: dict[tuple[float, float], float] = {}
    for r in cold:
        if r["design"] != design or r["corner"] != corner or r["node"] not in nodes:
            continue
        ps, pe = num(r["jetson_sun_w"]), num(r["jetson_eclipse_w"])
        if num(r["duty"]) != 0.0 or not pe > ps:
            continue
        key = (ps, pe)
        best[key] = min(best.get(key, math.inf), num(r["t_min_c"]))
    if not best:
        return math.nan, math.nan, math.nan
    key = max(best, key=lambda k: (k[1], -k[0]))
    return key[0], key[1], best[key]


def min_power_over_betas(
    jet_rows: Sequence[Row], design: str, corner: str, criterion: str
) -> tuple[float, float]:
    """Return the largest smallest-power over the betas of one design, corner and criterion.

    Inputs: jet_rows (s7_cold_jetson.csv rows); design, corner, criterion (str).
    Outputs: tuple (W, beta deg); NaN W if never met or absent; inf if not met at a beta.
    """
    worst = (-math.inf, math.nan)
    found = False
    for r in jet_rows:
        if r["design"] != design or r["corner"] != corner or r["criterion"] != criterion:
            continue
        found = True
        p = num(r["min_jetson_w"])
        p = p if math.isfinite(p) else math.inf
        if p > worst[0]:
            worst = (p, num(r["beta_deg"]))
    return worst if found else (math.nan, math.nan)


def cold_power_figure(runs: Sequence[Row], jet_rows: Sequence[Row]) -> Figure:
    """Figure 14a: coldest lens and visible camera against Jetson power, instrument off.

    Inputs: runs (s7_duty_runs.csv rows); jet_rows (s7_cold_jetson.csv rows).
    Outputs: Figure, two panels.
    Notes: lines are the minimum over every cold beta in the table (nominal corner), the
    band runs from the cold-corner to the hot-corner minimum over betas; solid = constant
    Jetson power in sun and eclipse, dashed thin = 10 W in sun and the plotted power in
    eclipse only. The vertical line marks the 10 W idle. Diamonds: the smallest constant
    power that meets the limit at every tabulated beta (largest over betas), nominal
    corner; the text gives it for the nominal and cold corners and says whether the
    largest eclipse-heater setting meets the limit.
    """
    cold = _cold_runs(runs)
    designs = _design_list(cold)
    gov = {d: governing_cold_beta(cold, d) for d in designs}
    betas = sorted({num(r["beta_deg"]) for r in cold})
    panels = (
        (LENS_NODES, "coldest lens minimum, deg C", -20.0, "-20 C lens survival", "lens_above_-20"),
        (
            ("vis_camera",),
            "visible camera minimum, deg C",
            -5.0,
            "-5 C camera turn-on",
            "vis_camera_above_-5",
        ),
    )
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(16.0, 8.0)
        axes = fig.subplots(1, 2, sharex=True)
        if not designs:
            _no_data(axes[0], "S7 cold runs")
        for ax, (nodes, ylabel, lim, ltext, crit) in zip(axes, panels, strict=True):
            lines: list[str] = []
            for d in designs:
                x, y = _power_curve(cold, d, "NOMINAL", None, nodes, False)
                xl, yl = _power_curve(cold, d, "COLD", None, nodes, False)
                xh, yh = _power_curve(cold, d, "HOT", None, nodes, False)
                _corner_band(ax, x, (xl, yl), (xh, yh), design_color(d))
                ax.plot(x, y, color=design_color(d), ls=design_style(d), lw=2.0, marker="o", ms=3)
                xe, ye = _power_curve(cold, d, "NOMINAL", None, nodes, True)
                if xe.size > 1:
                    ax.plot(
                        xe,
                        ye,
                        color=design_color(d),
                        lw=1.0,
                        ls=(0, (3, 2)),
                        marker="s",
                        ms=3,
                        mfc=SURFACE,
                    )
                pn, bn = min_power_over_betas(jet_rows, d, "NOMINAL", crit)
                pc, _ = min_power_over_betas(jet_rows, d, "COLD", crit)
                if math.isfinite(pn):
                    ax.plot([pn], [lim], "D", ms=8, mec=INK, mfc=design_color(d), zorder=6)
                ps, pe, tm = heater_mode_minimum(cold, d, "NOMINAL", nodes)
                htxt = ""
                if math.isfinite(tm):
                    ok = "meets" if tm >= lim else "misses"
                    htxt = f"; {ps:g}/{pe:g} W heater {ok} ({tm:+.1f} C)"
                ptxt = f"{pn:.1f} W" if math.isfinite(pn) else "not met"
                ctxt = f", cold corner {pc:.1f} W" if math.isfinite(pc) else ""
                lines.append(f"{d}: {ptxt} (beta {bn:+.0f}){ctxt}{htxt}")
            if lines:
                ax.text(
                    0.02,
                    0.98,
                    "smallest constant Jetson power, worst beta (nominal):\n" + "\n".join(lines),
                    transform=ax.transAxes,
                    va="top",
                    fontsize=7.5,
                    color=INK,
                    path_effects=HALO,
                )
            ax.axvline(10.0, color=INK2, lw=1.0, ls=(0, (2, 2)))
            ax.text(
                10.0,
                0.0,
                " 10 W idle",
                transform=ax.get_xaxis_transform(),
                fontsize=7.5,
                va="bottom",
                color=INK,
                path_effects=HALO,
            )
            _hline_limit(ax, lim, ltext, "solid")
            ax.set_xlabel("Jetson power, W (instrument off)")
            ax.set_ylabel(ylabel + " (worst beta)")
            ax.set_title(ylabel.split(",")[0] + ", worst over the cold betas", loc="left")
        btext = ", ".join(f"{d} {gov[d]:+.0f}" for d in designs if math.isfinite(gov[d]))
        handles = _design_handles(designs) + [
            Line2D(
                [],
                [],
                color=INK2,
                lw=1.0,
                ls=(0, (3, 2)),
                marker="s",
                mfc=SURFACE,
                label="10 W in sun, plotted power in eclipse",
            ),
            Line2D(
                [],
                [],
                marker="D",
                ls="none",
                mec=INK,
                mfc=MUTED,
                label="smallest constant power that meets the limit",
            ),
        ]
        _title(
            fig,
            "How much Jetson power keeps the lenses and the visible camera warm in the cold case?",
            "C-COLD, cameras and motor off, cyclic. Lines: minimum over the cold betas in the "
            f"table ({', '.join(f'{b:+.0f}' for b in betas)} deg); band: cold to hot corner. "
            f"Governing cold beta at 10 W, nominal (deg): {btext}.",
            handles,
            4,
        )
    return fig


def cold_history_figure(
    hist: Sequence[Row], intervals: Sequence[Row], runs: Sequence[Row]
) -> Figure:
    """Figure 14b: cold-case histories at the governing cold beta.

    Inputs: hist (s7_histories.csv rows); intervals; runs (s7_duty_runs.csv rows).
    Outputs: Figure, rows = designs, columns = visible lens front, visible camera, Jetson.
    Notes: Jetson 10 W idle; lines = imaging duty cycles in the cold environment (0 = no
    imaging).
    """
    series = _history_series(hist, "C-COLD")
    cold = _cold_runs(runs)
    designs = [d for d in _design_list(hist) if any(k[0] == d for k in series)]
    nodes = ("vis_lens_front", "vis_camera", "jetson")
    with matplotlib.rc_context(STYLE):
        nrow = max(len(designs), 1)
        fig = _new_figure(15.0, 2.5 * nrow + 1.8)
        axes = fig.subplots(nrow, len(nodes), sharex=True, squeeze=False)
        if not designs:
            _no_data(axes[0, 0], "S7 cold-case histories")
        for i, d in enumerate(designs):
            bs = sorted({k[1] for k in series if k[0] == d})
            b = governing_cold_beta(cold, d)
            if b not in bs:
                b = bs[0]
            duties = sorted({k[2] for k in series if k[0] == d and k[1] == b})
            for j, node in enumerate(nodes):
                ax = axes[i, j]
                for duty in duties:
                    item = series.get((d, b, duty, node))
                    if item is not None:
                        ax.plot(
                            [p[0] for p in item[1]],
                            [p[1] for p in item[1]],
                            color=_duty_color(duty, d),
                            lw=1.6,
                            ls=(0, (1, 1.5)) if duty == 0.0 else "-",
                        )
                _cold_limits(ax, node)
                _shade_s7(ax, intervals, "C-COLD", d, b, duties)
                if i == 0:
                    ax.set_title(NODE_LABELS.get(node, node), loc="left")
                if j == 0:
                    ax.set_ylabel(f"{d}\nbeta {b:+.0f} deg\ndeg C")
                if i == nrow - 1:
                    ax.set_xlabel("time from orbit noon, min")
                ax.set_xlim(0.0, PERIOD_MIN)
        handles: list[Line2D | Patch] = [
            Line2D(
                [],
                [],
                color=c,
                lw=1.6,
                ls=(0, (1, 1.5)) if ref == 0.0 else "-",
                label=f"imaging duty {ref:.0%}",
            )
            for ref, c in DUTY_GRAYS.items()
        ]
        handles.append(Patch(color=ECLIPSE_FILL, label="eclipse"))
        _title(
            fig,
            "How cold do the lenses and the visible camera get over one orbit in the cold case?",
            "Last converged orbit, C-COLD, nominal corner, Jetson 10 W, each design at its "
            "coldest beta; strips at the bottom: imaging windows.",
            handles,
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 15: start-up and environment change.
# ---------------------------------------------------------------------------------------
def startup_figure(
    start_rows: Sequence[Row], nodes: Sequence[str] = ("vis_camera", "vis_lens_barrel", "jetson")
) -> Figure:
    """Figure 15a: orbit-by-orbit approach from idle to the 50 percent pattern.

    Inputs: start_rows (s7_startup.csv rows); nodes (Sequence[str]).
    Outputs: Figure, one panel per node; dots = orbit maxima, dashed = new cyclic maximum.
    """
    designs = _design_list(start_rows)
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(15.0, 5.8)
        axes = fig.subplots(1, len(nodes), sharex=True, squeeze=False)[0]
        if not designs:
            _no_data(axes[0], "start-up rows")
        for ax, node in zip(axes, nodes, strict=True):
            for d in designs:
                sel = sorted(
                    (num(r["orbit"]), num(r["t_max_c"]), num(r["cyclic_t_max_c"]))
                    for r in start_rows
                    if r["design"] == d and r["node"] == node
                )
                if not sel:
                    continue
                ax.plot(
                    [s[0] for s in sel],
                    [s[1] for s in sel],
                    color=design_color(d),
                    ls=design_style(d),
                    marker="o",
                    ms=4,
                    lw=1.6,
                )
                ax.axhline(sel[-1][2], color=design_color(d), lw=0.9, ls=(0, (4, 2)))
            _hline_limit(ax, _limit_c(node, "hot_operating"), "hot operating", "solid")
            ax.set_title(NODE_LABELS.get(node, node), loc="left")
            ax.set_xlabel("orbit after switching to 50 percent duty")
            ax.set_xlim(0.0, 15.5)
        axes[0].set_ylabel("orbit maximum, deg C")
        betas = sorted({f"{r['design']} {num(r['beta_deg']):+.0f}" for r in start_rows})
        _title(
            fig,
            "How many orbits does the payload take to settle after imaging starts?",
            "From the idle cyclic state to 50 percent duty (one window), nominal corner, at "
            f"the hot governing beta (deg): {', '.join(betas)}. Dashed: new cyclic maximum; "
            "first 15 orbits shown.",
            _design_handles(designs),
        )
    return fig


def beta_step_figure(
    env_rows: Sequence[Row], nodes: Sequence[str] = ("vis_camera", "vis_lens_barrel", "jetson")
) -> Figure:
    """Figure 15b: temperature history through a beta step at the sustainable duty.

    Inputs: env_rows (s7_env_change.csv rows); nodes (Sequence[str]).
    Outputs: Figure: per design a beta strip and one panel of node temperatures.
    Notes: gray bands = eclipse (sunlit = 0); limit lines of each node in its color.
    """
    designs = _design_list(env_rows)
    node_cols = ("#3b3a38", "#0072b2", "#d55e00")
    with matplotlib.rc_context(STYLE):
        nd = max(len(designs), 1)
        fig = _new_figure(15.0, 3.4 * nd + 2.0)
        ratios = [r for _ in range(nd) for r in (1.0, 3.2)]
        axes = fig.subplots(2 * nd, 1, sharex=True, height_ratios=ratios, squeeze=False)[:, 0]
        if not designs:
            _no_data(axes[1], "beta-step rows")
        for k, d in enumerate(designs):
            sel = [r for r in env_rows if r["design"] == d]
            bax, ax = axes[2 * k], axes[2 * k + 1]
            byt: dict[float, Row] = {}
            for r in sel:
                byt.setdefault(num(r["t_s"]), r)
            ts = sorted(byt)
            bax.plot(
                [t / 3600.0 for t in ts],
                [num(byt[t]["beta_deg"]) for t in ts],
                color=INK,
                lw=1.6,
                drawstyle="steps-post",
            )
            bax.set_ylabel("beta, deg")
            duty = num(sel[0]["duty"]) if sel else math.nan
            bax.set_title(f"{d}, duty {duty:.0%}", loc="left")
            start = None
            for t in ts:
                dark = byt[t].get("sunlit", "1") == "0"
                if dark and start is None:
                    start = t
                if not dark and start is not None:
                    ax.axvspan(start / 3600.0, t / 3600.0, color=ECLIPSE_FILL, lw=0, zorder=0)
                    start = None
            for node, col in zip(nodes, node_cols, strict=False):
                pts = sorted((num(r["t_s"]), num(r["temp_c"])) for r in sel if r["node"] == node)
                ax.plot(
                    [p[0] / 3600.0 for p in pts],
                    [p[1] for p in pts],
                    color=col,
                    lw=1.2,
                    label=NODE_LABELS.get(node, node),
                )
                lim = _limit_c(node, "hot_operating")
                ax.axhline(lim, color=col, lw=1.0, ls=(0, (4, 2)))
                ax.text(
                    1.0,
                    lim,
                    f" {lim:.0f} C {NODE_LABELS.get(node, node)} limit",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="bottom",
                    fontsize=7.5,
                    color=INK,
                    path_effects=HALO,
                )
            ax.set_ylabel("deg C")
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, ncol=3)
        axes[-1].set_xlabel("time from the start of the run, h")
        _title(
            fig,
            "What happens when beta moves while imaging at the largest sustainable duty cycle?",
            "B-HOT, nominal corner, one window per orbit; dashed lines: hot operating limits; "
            "gray: eclipse.",
        )
    return fig


# ---------------------------------------------------------------------------------------
# Figure 16: off-facility extremes of the named designs (optional table).
# ---------------------------------------------------------------------------------------
OPTIONAL_STEMS: tuple[str, ...] = ("fig16_offfacility_named_designs",)
OFF_MIN_COLUMNS: tuple[str, ...] = (
    "coldest_lens_c",
    "t_lens_min_c",
    "lens_min_c",
    "off_lens_min_c",
)
OFF_MAX_COLUMNS: tuple[str, ...] = (
    "warmest_lens_c",
    "t_lens_max_c",
    "lens_max_c",
    "off_lens_max_c",
)


def _first_column(row: Row, names: Sequence[str]) -> str:
    """Return the first of several column names present in a row ('' if none).

    Inputs: row; names. Outputs: str.
    """
    return next((n for n in names if n in row), "")


def offfacility_named_figure(rows: Sequence[Row]) -> Figure:
    """Figure 16: off-facility coldest and warmest lens per named design and corner.

    Inputs: rows of the off-facility table of the named designs (any table with a design
    or finish_set column, a corner column, an optional tray and env column and lens
    minimum / maximum columns; several attitude rows per group are reduced to the
    extreme).
    Outputs: Figure, two panels (coldest lens, warmest lens).
    Notes: filled markers = on the transfer tray, hollow = no tray; marker shape = corner.
    The coldest lens uses the cold-environment rows and the warmest lens the
    hot-environment rows when an env column exists.
    """
    first = rows[0] if rows else {}
    dcol = "design" if "design" in first else "finish_set"
    cmin = _first_column(first, OFF_MIN_COLUMNS)
    cmax = _first_column(first, OFF_MAX_COLUMNS)
    designs = _design_list(rows, dcol) if rows else []
    corners = [c for c in ("COLD", "NOMINAL", "HOT") if any(r.get("corner") == c for r in rows)]
    trays = sorted({r.get("tray", "") for r in rows})
    shapes = {"COLD": "v", "NOMINAL": "o", "HOT": "^"}
    with matplotlib.rc_context(STYLE):
        fig = _new_figure(15.0, 7.0)
        axes = fig.subplots(1, 2, sharex=True)
        if not designs or not (cmin or cmax):
            _no_data(axes[0], "off-facility table of the named designs")
            return fig
        panels = (
            (
                axes[0],
                cmin,
                False,
                "COLD",
                -20.0,
                "-20 C lens datasheet limit",
                "coldest lens, deg C",
            ),
            (axes[1], cmax, True, "HOT", 60.0, "60 C lens hot limit", "warmest lens, deg C"),
        )
        nslot = max(len(corners) * max(len(trays), 1), 1)
        for ax, col, use_max, env, lim, ltext, ylabel in panels:
            if not col:
                _no_data(ax, ylabel)
                continue
            for i, d in enumerate(designs):
                k = 0
                for corner in corners:
                    for tray in trays:
                        sel = [
                            num(r[col])
                            for r in rows
                            if r.get(dcol) == d
                            and r.get("corner") == corner
                            and r.get("tray", "") == tray
                            and r.get("env", env) == env
                            and math.isfinite(num(r.get(col, "")))
                        ]
                        if sel:
                            v = max(sel) if use_max else min(sel)
                            x = i - 0.38 + 0.76 * (k + 0.5) / nslot
                            filled = tray not in ("", "adiabatic", "false")
                            ax.plot(
                                [x],
                                [v],
                                shapes.get(corner, "o"),
                                ms=8,
                                mec=design_color(d),
                                mfc=design_color(d) if filled else SURFACE,
                                mew=1.5,
                            )
                        k += 1
            _hline_limit(ax, lim, ltext, "solid")
            ax.set_xticks(range(len(designs)))
            ax.set_xticklabels(designs, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(ylabel.split(",")[0], loc="left")
        handles: list[Line2D | Patch] = [
            Line2D([], [], marker=shapes[c], ls="none", color=INK2, label=f"{c.lower()} corner")
            for c in corners
        ]
        handles += [
            Line2D([], [], marker="o", ls="none", mec=INK2, mfc=INK2, label="on the tray"),
            Line2D([], [], marker="o", ls="none", mec=INK2, mfc=SURFACE, label="no tray"),
        ]
        _title(
            fig,
            "How cold and how warm do the named designs get off-facility?",
            "Unpowered, worst attitude and beta of the table per design, corner and mount; "
            "coldest lens in the cold environment, warmest lens in the hot environment.",
            handles,
        )
    return fig


# ---------------------------------------------------------------------------------------
# Numbers for results/figures/README.md, computed from the same rows as the figures.
# ---------------------------------------------------------------------------------------
def _f(v: float, unit: str = "", sign: bool = False) -> str:
    """Format one number for the figure notes ('n/a' for NaN).

    Inputs: v (float); unit (str); sign (bool), always show the sign. Outputs: str.
    """
    if not math.isfinite(v):
        return "n/a"
    txt = f"{v:+.1f}" if sign else f"{v:.1f}"
    return f"{txt} {unit}".rstrip()


def notes_matrix(matrix_rows: Sequence[Row]) -> list[str]:
    """Numbers of figure 1 and 3: worst nominal margin per design and case.

    Inputs: matrix_rows (s2_matrix.csv rows). Outputs: list[str], one line per case.
    """
    allowed = {c[0]: c[2] for c in MATRIX_CASES}
    worst: dict[tuple[str, str], tuple[float, str]] = {}
    for r in matrix_rows:
        if r["corner"] != "NOMINAL" or r.get("limit_kind", "") not in allowed.get(r["case"], ()):
            continue
        m = num(r.get("margin_c", ""))
        key = (r["case"], r["design"])
        if math.isfinite(m) and (key not in worst or m < worst[key][0]):
            worst[key] = (m, NODE_LABELS.get(r["node"], r["node"]))
    out = []
    for case, name, _ in MATRIX_CASES:
        items = [f"{d} {_f(m, 'K', True)} ({n})" for (c, d), (m, n) in worst.items() if c == case]
        if items:
            out.append(f"{name.replace(chr(10), ' ')}, worst nominal margin: " + "; ".join(items))
    return out


def notes_ae_map(map_rows: Sequence[Row]) -> list[str]:
    """Numbers of figure 2: ranges over the absorptance-emittance map.

    Inputs: map_rows (s3_maps.csv rows). Outputs: list[str].
    """
    sel = _where(map_rows, {"study": "S3iii"})
    _, _, zh = _grid(
        _where(sel, {"case": "B-HOT"}),
        "kickplate_absorptance",
        "kickplate_emittance",
        ("vis_camera",),
        "t_max_c",
        True,
        math.inf,
    )
    _, _, zc = _grid(
        _where(sel, {"case": "C-COLD"}),
        "kickplate_absorptance",
        "kickplate_emittance",
        LENS_NODES,
        "t_min_c",
        False,
        math.inf,
    )
    out = []
    if np.isfinite(zh).any():
        out.append(
            f"visible camera maximum over the map: {_f(float(np.nanmin(zh)), 'C')} to "
            f"{_f(float(np.nanmax(zh)), 'C')} (limit 45 C)"
        )
    if np.isfinite(zc).any():
        out.append(
            f"coldest lens minimum over the map: {_f(float(np.nanmin(zc)), 'C')} to "
            f"{_f(float(np.nanmax(zc)), 'C')} (limit -20 C)"
        )
    return out


def notes_history(history_rows: Sequence[Row]) -> list[str]:
    """Numbers of figure 4: visible camera peak and minimum per case, design and beta.

    Inputs: history_rows (s5c_orbit_histories.csv rows). Outputs: list[str].
    """
    acc: dict[tuple[str, str, float], list[float]] = {}
    for r in history_rows:
        if r["node"] == "vis_camera":
            acc.setdefault((r["case"], r["design"], num(r["beta_deg"])), []).append(
                num(r["temp_c"])
            )
    return [
        f"{c} {d} beta {b:+.0f}: visible camera {_f(min(v), 'C')} to {_f(max(v), 'C')}"
        for (c, d, b), v in sorted(acc.items())
    ]


def _crossing(xs: Sequence[float], ys: Sequence[float], level: float) -> float:
    """Return the first x where y crosses a level by linear interpolation (NaN if none).

    Inputs: xs, ys (Sequence[float]), sorted by x; level (float). Outputs: float.
    """
    for k in range(1, len(xs)):
        y0, y1 = ys[k - 1], ys[k]
        if (y0 - level) * (y1 - level) <= 0 and y0 != y1:
            return xs[k - 1] + (level - y0) * (xs[k] - xs[k - 1]) / (y1 - y0)
    return math.nan


def notes_maps(map_rows: Sequence[Row]) -> dict[str, list[str]]:
    """Numbers of figures 5a to 5d.

    Inputs: map_rows (s3_maps.csv rows). Outputs: dict stem -> list[str].
    """
    out: dict[str, list[str]] = {}
    xs, ys, z = _grid(
        _where(map_rows, {"study": "S3i", "case": "B-HOT"}),
        "camera_strap_g_w_per_k",
        "imaging_min_per_orbit",
        ("vis_camera",),
        "t_max_c",
        True,
        PERIOD_MIN,
    )
    lines = []
    for j, x in enumerate(xs):
        c = _crossing(list(ys), list(z[:, j]), 45.0)
        lines.append(f"strap {x:g} W/K: 45 C reached at {_f(c, 'imaging min')}")
    out["fig05a_strap_vs_imaging"] = lines
    lines = []
    s2 = _where(map_rows, {"study": "S3ii", "case": "B-HOT"})
    for fin in sorted({r["design"] for r in s2}):
        xs, ys, z = _grid(
            _where(s2, {"design": fin}),
            "plate_exposed_area_m2",
            "imaging_min_per_orbit",
            ("vis_camera",),
            "t_max_c",
            True,
            PERIOD_MIN,
        )
        parts = [
            f"{x:g} m^2 {_f(_crossing(list(ys), list(z[:, j]), 45.0), 'min')}"
            for j, x in enumerate(xs)
        ]
        lines.append(f"{FINISH_LABELS.get(fin, fin)}: imaging minutes at 45 C: " + ", ".join(parts))
    out["fig05b_plate_area_vs_imaging"] = lines
    lines = []
    s4 = _where(map_rows, {"study": "S3iv"})
    for case, nodes, field, use_max in (
        ("B-HOT", ("vis_camera",), "t_max_c", True),
        ("C-COLD", LENS_NODES, "t_min_c", False),
    ):
        xs, ys, z = _grid(
            _where(s4, {"case": case}),
            "assembly_emittance",
            "cavity_emittance",
            nodes,
            field,
            use_max,
            math.inf,
        )
        if np.isfinite(z).any():
            ia, ja = (int(v) for v in np.unravel_index(int(np.nanargmin(z)), z.shape))
            ib, jb = (int(v) for v in np.unravel_index(int(np.nanargmax(z)), z.shape))
            lines.append(
                f"{case}: {_f(float(z[ia, ja]), 'C')} at assembly {xs[ja]:g} / cavity "
                f"{ys[ia]:g}; {_f(float(z[ib, jb]), 'C')} at {xs[jb]:g} / {ys[ib]:g}"
            )
    out["fig05c_assembly_vs_cavity_emittance"] = lines
    lines = []
    s5 = _where(map_rows, {"study": "S3v"})
    for case in ("B-HOT", "C-COLD"):
        xs, ys, q = _grid(
            _where(s5, {"case": case}),
            "mount_g_w_per_k",
            "facility_c",
            ("vis_camera",),
            "q_facility_conducted_w",
            True,
            math.inf,
        )
        if np.isfinite(q).any():
            lines.append(
                f"{case}: conduction into the facility {_f(float(np.nanmin(q)), 'W')} "
                f"to {_f(float(np.nanmax(q)), 'W')} over the map"
            )
    out["fig05d_mount_vs_facility"] = lines
    return out


def notes_survey(runs: Sequence[Row]) -> dict[str, list[str]]:
    """Numbers of figures 6a to 6c.

    Inputs: runs (s4_offfacility_runs.csv rows). Outputs: dict stem -> list[str].
    """
    out: dict[str, list[str]] = {
        "fig06a_offfacility_cold_survival": [],
        "fig06b_offfacility_warm": [],
        "fig06c_attitude_beta_map": [],
    }
    for s in [x for x in OFF_SETS if any(r["finish_set"] == x for r in runs)]:
        for tray in ("adiabatic", "tray"):
            v = _off_values(runs, s, tray, "COLD", "NOMINAL", "t_lens_min_c", False)
            w = _off_values(runs, s, tray, "COLD", "NOMINAL", "t_lens_min_c", True)
            if v:
                fr = [float(_survival(v, np.array([t]), True)[0]) for t in COLD_THRESHOLDS_C]
                fw = [float(_survival(w, np.array([t]), True)[0]) for t in COLD_THRESHOLDS_C]
                out["fig06a_offfacility_cold_survival"].append(
                    f"{s}, {tray}: runs above -20/-30/-40/-50/-60 C "
                    + "/".join(f"{x:.0%}" for x in fr)
                    + "; attitudes at coldest beta "
                    + "/".join(f"{x:.0%}" for x in fw)
                    + f"; coldest {_f(min(v), 'C')}"
                )
            for corner in ("NOMINAL", "HOT"):
                h = _off_values(runs, s, tray, "HOT", corner, "t_lens_max_c", False)
                if h:
                    below = float(_survival(h, np.array([60.0]), False)[0])
                    out["fig06b_offfacility_warm"].append(
                        f"{s}, {tray}, {corner.lower()}: warmest lens {_f(max(h), 'C')}, "
                        f"{below:.0%} of runs below 60 C"
                    )
    sel = [
        r
        for r in runs
        if r["finish_set"] == "BASELINE"
        and r["tray"] == "adiabatic"
        and r["env"] == "COLD"
        and r["corner"] == "NOMINAL"
        and r["attitude_kind"] == "axis"
    ]
    if sel:
        lo = min(sel, key=lambda r: num(r["t_lens_min_c"]))
        hi = max(sel, key=lambda r: num(r["t_lens_min_c"]))
        for tag, r in (("coldest", lo), ("warmest", hi)):
            out["fig06c_attitude_beta_map"].append(
                f"{tag} cell: {_f(num(r['t_lens_min_c']), 'C')} at {r['attitude']}, beta "
                f"{num(r['beta_deg']):+.0f}, Sun-side face {r['face_sun_normal']}"
            )
    return out


def notes_simple(
    cool_rows: Sequence[Row],
    map_rows: Sequence[Row],
    flow_rows: Sequence[Row],
    screen_rows: Sequence[Row],
    power_rows: Sequence[Row],
) -> dict[str, list[str]]:
    """Numbers of figures 6d, 6e, 7, 8 and 9.

    Inputs: the cooldown, map, heat-flow, screening and power-on rows.
    Outputs: dict stem -> list[str].
    """
    out: dict[str, list[str]] = {}
    lines = []
    for r in cool_rows:
        if r["corner"] == "NOMINAL" and r["finish_set"] == "BASELINE":
            lines.append(
                f"BASELINE {r['point']} {r['tray']}: -20 C after {_f(num(r['hours_to_m20']), 'h')},"
                f" -50 C after {_f(num(r['hours_to_m50']), 'h')}, steady "
                f"{_f(num(r['lens_steady_c']), 'C')}"
            )
    h20 = [num(r["hours_to_m20"]) for r in cool_rows if math.isfinite(num(r["hours_to_m20"]))]
    if h20:
        lines.append(f"time to -20 C over every row: {_f(min(h20), 'h')} to {_f(max(h20), 'h')}")
    out["fig06d_cooldown"] = lines
    lines = []
    s6 = _where(map_rows, {"study": "S3vi"})
    for case, nodes, field, use_max in (
        ("A-OFF", LENS_NODES, "t_min_c", False),
        ("A-OFF-WARM", LENS_NODES, "t_max_c", True),
    ):
        for fin in sorted({r["value2"] for r in s6 if r["variable"] == "tray_g_w_per_k"}):
            v = [
                num(r[field])
                for r in s6
                if r["case"] == case
                and r["value2"] == fin
                and r["node"] in nodes
                and math.isfinite(num(r[field]))
            ]
            if v:
                lines.append(
                    f"{case}, tray {FINISH_LABELS.get(fin, fin)}: lens "
                    f"{_f(min(v), 'C')} to {_f(max(v), 'C')}"
                )
        ref = [
            num(r[field])
            for r in s6
            if r["case"] == case and r["variable"] == "tray" and r["node"] in nodes
        ]
        if ref:
            lines.append(f"{case}, no tray: {_f(max(ref) if use_max else min(ref), 'C')}")
    out["fig06e_tray_map"] = lines
    lines = []
    for case in sorted({r["case"] for r in flow_rows}):
        mean = {r["flow"]: num(r["q_mean_w"]) for r in flow_rows if r["case"] == case}
        outs = sorted(_flow_groups(mean), key=lambda t: -abs(t[1]))[:3]
        lines.append(
            f"{case}: in {_f(mean.get('power:internal', math.nan), 'W')} internal + "
            f"{_f(mean.get('env:absorbed', math.nan), 'W')} absorbed; largest out: "
            + ", ".join(f"{n} {_f(q, 'W')}" for n, q in outs)
        )
    out["fig07_heat_flows"] = lines
    lines = []
    for case in ("B-HOT", "C-COLD", "A-OFF"):
        node, t0, margin, bars = _tornado_data(screen_rows, case, 3)
        if node:
            lines.append(
                f"{case} {NODE_LABELS.get(node, node)} {_f(t0, 'C')} (steady, margin "
                f"{_f(margin, 'K', True)}): "
                + "; ".join(
                    f"{VARIABLE_LABELS.get(b[0], b[0])} {b[1]:+.1f} to {b[2]:+.1f} K" for b in bars
                )
            )
    out["fig08_sensitivity_tornado"] = lines
    out["fig09_first_power_on"] = [
        f"{r['design']} {r['corner'].lower()}: lens {_f(num(r['hours_lens_m20']), 'h')}, "
        f"motor {_f(num(r['hours_motor_m20']), 'h')}, visible camera "
        f"{_f(num(r['hours_vis_camera_m5']), 'h')}"
        for r in power_rows
    ]
    return out


def notes_search(search_rows: Sequence[Row]) -> dict[str, list[str]]:
    """Numbers of figures 10a to 10c.

    Inputs: search_rows (s6_search.csv rows). Outputs: dict stem -> list[str].
    """
    st2 = [r for r in search_rows if truthy(r.get("stage2", "false"))]
    n_ok = sum(1 for r in st2 if hot_ok(r) and cold_ok(r))
    a = [
        f"{len(search_rows)} designs, {len(st2)} cyclic-evaluated, {n_ok} close the hot "
        "case and meet the cold criterion"
    ]
    c = []
    for r in search_rows:
        role = role_of(r)
        if not role:
            continue
        a.append(
            f"{role}: hot {_f(num(r.get('hot_margin_c', '')), 'K', True)}, plate "
            f"{r.get('plate_exposed_area_m2', '')} m^2, strap "
            f"{r.get('camera_strap_g_w_per_k', '') or 'as built'}"
        )
        c.append(
            f"{role}: cold lens {_f(num(r.get('cold_lens_margin_c', '')), 'K', True)}, "
            f"off-facility {_f(num(r.get('off_lens_min_c', '')), 'C')} to "
            f"{_f(num(r.get('off_lens_max_c', '')), 'C')}"
        )
    b = []
    for lv in [x for x in S6_LEVERS if any(x in r for r in search_rows)]:
        parts = []
        for v in lever_values(search_rows, lv):
            ok = [r for r in st2 if r.get(lv, "") == v and cold_ok(r)]
            parts.append(
                f"{lever_value_label(lv, v).split(': ')[1]} "
                f"{_f(_best(ok, 'hot_margin_c'), 'K', True)}"
            )
        b.append(
            f"{VARIABLE_LABELS.get(lv, lv)} (best cyclic, cold criterion met): " + ", ".join(parts)
        )
    for lever, lname in PAIRED_LEVERS:
        eff = paired_effects(search_rows, lever)
        parts = [
            f"{mname} {float(np.median(eff[col])):+.1f} K (n={len(eff[col])})"
            for col, mname, _ in PAIRED_METRICS
            if eff[col]
        ]
        if parts:
            b.append(f"silver Teflon minus AZ-93, {lname}, median: " + "; ".join(parts))
    return {
        "fig10a_search_hot_vs_plate": a,
        "fig10b_search_lever_effects": b,
        "fig10c_search_tradeoffs": c,
    }


def notes_duty(
    runs: Sequence[Row],
    sust_rows: Sequence[Row],
    jet_rows: Sequence[Row],
    start_rows: Sequence[Row],
    env_rows: Sequence[Row],
) -> dict[str, list[str]]:
    """Numbers of figures 11 to 15.

    Inputs: duty runs, sustainable, cold Jetson, start-up and beta-step rows.
    Outputs: dict stem -> list[str].
    """
    hot = _hot_runs(runs)
    cold = _cold_runs(runs)
    out: dict[str, list[str]] = {}
    l11 = []
    for d in _design_list(hot):
        b = governing_hot_beta(hot, d)
        x, y = _duty_curve(hot, d, "NOMINAL", b, ("vis_camera",), "t_max_c", True)
        l11.append(
            f"{d} (beta {b:+.0f}): visible camera reaches 45 C at duty "
            f"{_f(_crossing(list(x), list(y), 45.0))}"
        )
    others = sorted(
        {
            f"{d} {c.lower()} beta {b:+.0f} duty {du:.2f}: {NODE_SHORT.get(n, n)}"
            for (d, c, b, du), (n, _) in governing_nodes(hot).items()
            if n != "vis_camera"
        }
    )
    if others:
        l11.append(f"runs where another node governs: {len(others)}, e.g. " + "; ".join(others[:4]))
    out["fig11_duty_curves"] = l11
    l12 = []
    for d in _design_list(sust_rows):
        for corner in ("NOMINAL", "HOT"):
            sel = [
                r
                for r in sust_rows
                if r["design"] == d and r["corner"] == corner and r["pattern"] == "ONE"
            ]
            if sel:
                w = min(sel, key=lambda r: num(r["sustainable_duty"]))
                gn = w.get("governing_node", "") or w.get("limited_by", "")
                l12.append(
                    f"{d} {corner.lower()}: {_f(num(w['sustainable_duty']))} at beta "
                    f"{num(w['beta_deg']):+.0f} ({gn})"
                )
    out["fig12_sustainable_duty"] = l12
    l13 = []
    for d in _design_list(hot):
        b = governing_hot_beta(hot, d)
        x, y = _duty_curve(hot, d, "NOMINAL", b, ("vis_camera",), "t_max_c", True)
        if x.size:
            k = int(np.argmin(np.abs(x - 0.5)))
            l13.append(
                f"{d} (beta {b:+.0f}): visible camera peak {_f(float(y[k]), 'C')} at "
                f"duty {x[k]:.2f}"
            )
    out["fig13a_duty_transients_governing_beta"] = l13
    l14 = []
    for d in _design_list(cold):
        x, y = _power_curve(cold, d, "NOMINAL", None, ("vis_camera",), False)
        xl, yl = _power_curve(cold, d, "NOMINAL", None, LENS_NODES, False)
        xc, yc = _power_curve(cold, d, "COLD", None, LENS_NODES, False)
        at10 = [float(y[k]) for k in range(x.size) if abs(x[k] - 10.0) < 1e-6]
        l10 = [float(yl[k]) for k in range(xl.size) if abs(xl[k] - 10.0) < 1e-6]
        c10 = [float(yc[k]) for k in range(xc.size) if abs(xc[k] - 10.0) < 1e-6]
        pl, bl = min_power_over_betas(jet_rows, d, "NOMINAL", "lens_above_-20")
        pv, bv = min_power_over_betas(jet_rows, d, "NOMINAL", "vis_camera_above_-5")
        ps, pe, tm = heater_mode_minimum(cold, d, "NOMINAL", ("vis_camera",))
        l14.append(
            f"{d} at 10 W idle, worst beta: visible camera "
            f"{_f(at10[0] if at10 else math.nan, 'C')},"
            f" lens {_f(l10[0] if l10 else math.nan, 'C')} (cold corner "
            f"{_f(c10[0] if c10 else math.nan, 'C')}); needs {_f(pl, 'W')} for the lens "
            f"(beta {bl:+.0f}) and {_f(pv, 'W')} for the camera (beta {bv:+.0f}); "
            f"{ps:g}/{pe:g} W heater camera {_f(tm, 'C')}"
        )
    out["fig14a_cold_jetson_power"] = l14
    l15 = []
    for d in _design_list(start_rows):
        orb = sorted(
            (num(r["orbit"]), num(r["t_max_c"]), num(r["cyclic_t_max_c"]))
            for r in start_rows
            if r["design"] == d and r["node"] == "vis_camera"
        )
        if orb:
            settle = next((o for o, t, c in orb if abs(t - c) <= 0.1), math.nan)
            over = max(t - c for _, t, c in orb)
            l15.append(
                f"{d}: visible camera within 0.1 K of the cyclic maximum "
                f"({_f(orb[-1][2], 'C')}) from orbit {settle:.0f}; overshoot "
                f"{over:+.2f} K"
            )
    out["fig15a_startup"] = l15
    l15b = []
    for d in _design_list(env_rows):
        sel = [r for r in env_rows if r["design"] == d and r["node"] == "vis_camera"]
        if sel:
            top = max(sel, key=lambda r: num(r["temp_c"]))
            l15b.append(
                f"{d}: visible camera peak {_f(num(top['temp_c']), 'C')} at beta "
                f"{num(top['beta_deg']):+.0f}, duty {num(top['duty']):.2f}"
            )
    out["fig15b_beta_step"] = l15b
    return out


def notes_offnamed(rows: Sequence[Row]) -> list[str]:
    """Numbers of figure 16: coldest and warmest lens per named design.

    Inputs: rows of the off-facility named-design table. Outputs: list[str].
    """
    if not rows:
        return []
    dcol = "design" if "design" in rows[0] else "finish_set"
    cmin = _first_column(rows[0], OFF_MIN_COLUMNS)
    cmax = _first_column(rows[0], OFF_MAX_COLUMNS)
    out = []
    for d in _design_list(rows, dcol):
        sel = [r for r in rows if r.get(dcol) == d]
        lo = [num(r[cmin]) for r in sel if cmin and math.isfinite(num(r.get(cmin, "")))]
        hi = [num(r[cmax]) for r in sel if cmax and math.isfinite(num(r.get(cmax, "")))]
        out.append(
            f"{d}: coldest lens {_f(min(lo) if lo else math.nan, 'C')}, warmest "
            f"{_f(max(hi) if hi else math.nan, 'C')} (every corner and mount)"
        )
    return out


FIGURE_TEXT: Mapping[str, str] = {
    "fig01_decision_matrix": (
        "Rows are the registry designs; columns are the limited components in the on-facility "
        "hot (B-HOT) and cold (C-COLD) cases and the off-facility cold (A-OFF) and warm "
        "(A-OFF-WARM) extremes. The large number is the worst raw margin at the nominal "
        "corner over all betas; the small text is the range over the cold, nominal and hot "
        "corners; red is outside the limit and T marks a turn-on limit. The right-hand "
        "columns give the conducted heat into the facility, the specular finishes and the "
        "coldest taped face against the -40 C adhesive rating. Read it row by row. Supports "
        "decisions 1 and 2."
    ),
    "fig02_kickplate_absorptance_emittance": (
        "Filled contours of the B-HOT visible camera maximum and the C-COLD coldest lens "
        "minimum over kickplate absorptance and emittance, limit contours thick, the -5 C "
        "camera turn-on dashed. Each finish is a dot at its new nominal value, an arrow to "
        "its aged value and a box for its band, cut at the map edge (the cut side names the "
        "band end). Supports decision 1."
    ),
    "fig03_temperature_vs_beta": (
        "One panel per limited component: solid lines are the B-HOT orbit maximum, dashed "
        "lines the C-COLD orbit minimum, per kickplate finish, nominal corner; the blue band "
        "is the baseline from its cold to its hot corner. Supports decision 1. The numbers "
        "are those of figure 1."
    ),
    "fig04_orbit_histories": (
        "One converged orbit of the lenses, visible camera, motor and Jetson for the baseline "
        "and the registry design BEST, hot and cold cases at selected betas, eclipse and "
        "imaging shaded, limit lines drawn. Supports decision 2."
    ),
    "fig05a_strap_vs_imaging": (
        "Visible camera maximum (B-HOT, beta 75, AZ-93) over the camera strap end-to-end "
        "conductance and the imaging minutes per orbit; the thick contour is 45 C and the "
        "star the baseline. Supports decision 2."
    ),
    "fig05b_plate_area_vs_imaging": (
        "Visible camera (top) and port plate under the Jetson (bottom) maxima over the "
        "exposed mounting-plate area and the imaging minutes, one column per kickplate "
        "finish. Supports decisions 1 and 2."
    ),
    "fig05c_assembly_vs_cavity_emittance": (
        "B-HOT visible camera maximum and C-COLD coldest lens over the imaging-assembly and "
        "cavity emittances at a fixed 0.70 absorptance. Supports decision 2 (cavity and "
        "assembly finish)."
    ),
    "fig05d_mount_vs_facility": (
        "Conducted heat into the facility (fill) over the plate-to-facility conductance and "
        "the facility temperature, with the governing temperature limit (thick) and the "
        "ASSUMED 5 W facility allowance (dotted). Supports decision 2 (mount conductance "
        "against heat into the facility)."
    ),
    "fig06a_offfacility_cold_survival": (
        "Curves: share of all (attitude, beta) runs, unpowered and steady, whose coldest "
        "lens stays above T, per finish set, without and with the tray. The table has two "
        "blocks: the same share of runs, and the share of attitudes that stay above T when "
        "each sits at its coldest beta. Read either at the re-tested lens limit. Supports "
        "decision 3."
    ),
    "fig06b_offfacility_warm": (
        "Share of (attitude, beta) runs whose warmest lens stays below T in the hot "
        "environment, against the 60 C limit. Supports decision 3."
    ),
    "fig06c_attitude_beta_map": (
        "Coldest lens for the 24 axis-aligned attitudes (rows sorted coldest first, labeled "
        "by the faces toward the Earth and the velocity vector) and the survey betas, "
        "baseline, no tray; each cell names the face toward the Sun-side orbit normal. "
        "Supports decision 3 (what orientation to ask NASA to avoid)."
    ),
    "fig06d_cooldown": (
        "Coldest lens after leaving the airlock at a uniform 20 C, baseline, nominal corner; "
        "lines join the tabulated threshold crossings, dotted lines are the steady "
        "asymptotes. Supports decision 3."
    ),
    "fig06e_tray_map": (
        "Coldest and warmest lens against the tray finish and the plate-to-tray "
        "conductance, baseline design, with the no-tray reference in the panel title. "
        "Supports decision 3."
    ),
    "fig07_heat_flows": (
        "Orbit-mean energy balance of the baseline: the top bar is the heat in, the bars "
        "below are where it leaves and sum to the total; the right panels show the internal "
        "conduction paths. Supports decision 2."
    ),
    "fig08_sensitivity_tornado": (
        "One-at-a-time steady screening of the worst-margin component of B-HOT, C-COLD and "
        "A-OFF, at one beta per case; dark bars are design levers, light bars uncertain "
        "inputs; the dashed line is where the margin reaches zero. Steady state understates "
        "the hot-case maximum against the cyclic matrix; the A-OFF bars are cold-environment "
        "values. Supports decisions 2 and 3."
    ),
    "fig09_first_power_on": (
        "Warm-up after the first power-on (Jetson 25 W, instruments off) from the unpowered "
        "on-facility cold steady state, every design in the table; the lines join the start "
        "and the turn-on crossing. Supports the operations plan after installation."
    ),
    "fig10a_search_hot_vs_plate": (
        "Cyclic hot margin at the reference duty against the exposed plate area for every "
        "cyclic-evaluated design; color is the strap, marker the cavity, hollow markers "
        "fail the cold criterion, named designs are labeled from the role column, the "
        "dashed step is the Pareto front among cold-ok designs. Supports decision 2."
    ),
    "fig10b_search_lever_effects": (
        "Left: per lever value, the best cyclic hot margin among designs that meet the cold "
        "criterion (filled, the decision value), among all evaluated designs (hollow) and "
        "the steady best (gray). Right: paired silver Teflon minus AZ-93 effects per surface, "
        "steady and cyclic. Supports decision 1 (the coating question) and decision 2."
    ),
    "fig10c_search_tradeoffs": (
        "Cyclic hot margin against the cold lens margin and the off-facility warmest and "
        "coldest lens for the cyclic-evaluated designs. Supports decisions 2 and 3."
    ),
    "fig11_duty_curves": (
        "Visible camera peak, warmest lens peak and the worst margin of the other limited "
        "nodes against the duty cycle, each design at its governing beta and at fixed betas; "
        "crosses mark runs where another node governs. Supports decision 2 (imaging time)."
    ),
    "fig12_sustainable_duty": (
        "Largest sustainable duty cycle against beta (band: cold to hot corner, hollow: set "
        "by the sunlit arc, cross: another node governs) and per imaging pattern. Supports "
        "decision 2."
    ),
    "fig13a_duty_transients_governing_beta": (
        "Last converged orbit of each design at 25, 50 and 75 percent duty and at its largest "
        "sustainable duty, at its governing hot beta (13a), beta 0 (13b) and beta 75 (13c); "
        "eclipse gray, imaging windows as strips below the traces; the row label names any "
        "node other than the visible camera that sets the sustainable duty."
    ),
    "fig13b_duty_transients_beta0": "As figure 13a at beta 0.",
    "fig13c_duty_transients_beta75": "As figure 13a at beta 75.",
    "fig14a_cold_jetson_power": (
        "Coldest lens and visible camera against the Jetson power with the instrument off, "
        "minimum over every cold beta in the table, band from the cold to the hot corner, "
        "the 10 W idle marked; the text gives the smallest constant power per design at its "
        "worst beta and whether the largest eclipse-heater setting meets the limit. "
        "Supports decision 2 (Jetson schedule)."
    ),
    "fig14b_cold_histories": (
        "Cold-case orbit of the visible lens front, visible camera and Jetson per design at "
        "its governing cold beta, Jetson 10 W, at the imaging duties in the table."
    ),
    "fig15a_startup": (
        "Orbit-by-orbit maximum after switching from idle to 50 percent duty at the hot "
        "governing beta, with each design's new cyclic maximum dashed."
    ),
    "fig15b_beta_step": (
        "Temperature history through a beta step at the largest sustainable duty for the "
        "designs in the table, beta strip on top, limits dashed, eclipse gray."
    ),
    "fig16_offfacility_named_designs": (
        "Off-facility coldest and warmest lens per named design, corner and mount against "
        "the -20 C datasheet line and the 60 C hot limit. Supports decision 3."
    ),
}


def figures_readme(notes: Mapping[str, Sequence[str]], stems: Sequence[str]) -> str:
    """Return results/figures/README.md: one paragraph per figure and its table numbers.

    Inputs: notes (Mapping stem -> lines), numbers computed from the tables by the
    ``notes_*`` functions; stems (Sequence[str]), the figures written.
    Outputs: str (ASCII Markdown).
    Notes: the prose carries no result numbers; every number is in the generated list
    under it, so the README cannot disagree with the tables it was built from.
    """
    lines = [
        "# Figures",
        "",
        "Generated by `run_study.py plots` from `../tables/`; do not edit by hand. Each "
        "figure is a PNG (200 dpi) and an SVG. No margin is applied: values are raw "
        "predictions against the GIVEN limits; temperatures deg C, margins K (positive = "
        "inside the limit). A finish keeps one color in every figure (AZ-93 blue, silver "
        "Teflon 10 mil orange, 5 mil sky blue, clear anodize green, black anodize wine); "
        "named designs keep their color and line style; a design added later gets a fixed "
        "gray. The lists under each paragraph are computed from the tables at generation "
        "time.",
        "",
    ]
    lines[2] = textwrap.fill(lines[2], 90)
    for stem in stems:
        lines += [f"## {stem}", "", textwrap.fill(FIGURE_TEXT.get(stem, ""), 90), ""]
        for n in notes.get(stem, ()):
            lines.append(textwrap.fill(f"- {n}", 90, subsequent_indent="  "))
        lines.append("")
    lines += [
        "## Gaps",
        "",
        "- The cooldown and power-on tables hold threshold crossings and end values, not "
        "histories; figures 6d and 9 show those points.",
        "- The heat-flow table holds the absorbed environmental heat as one total.",
        "- Figure 16 is drawn only when the off-facility table of the named designs exists.",
        "",
    ]
    return "\n".join(lines)
