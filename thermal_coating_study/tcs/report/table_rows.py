"""Row data classes of the result tables and their conversion to and from CSV cells.

One class per table kind (notes R25, R32). Field names are the CSV column names, in
column order; ``*_COLUMNS`` gives the header. Temperatures are deg C (``*_c``),
temperature differences kelvin (``*_k``), powers watts, times seconds.

Non-obvious behaviour:
    - ``CaseRow.kind`` is a ``CaseKind``; the table holds the file word
      (``steady_sweep``, ``cyclic_sweep``, ``transient``), mapped explicitly both ways.
      ``FlowRow.kind`` likewise (``conductor``, ``radiation``, ``power``, ``env_solar``,
      ``env_albedo``, ``env_earth_ir``, ``surface_net_to_space``).
    - ``None`` is an empty cell: a limit the node does not have, a rate on a steady row,
      an orientation in a station environment, a duty the case does not vary.
    - ``HistoryRow`` holds the node temperatures as a tuple in the column order of its
      table (``History.nodes``); the node columns are named by node id.
    - ``cells()`` formats with ``table_cells.fmt_float`` (notes R18); ``from_cells``
      parses one data line whose cells are in header order.

Satisfies: spec 5.11, 5.12, notes R14, R18, R25, R32 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass
from typing import Self

from ..inputs.env_schema import CaseKind
from .table_cells import (
    FloatKind,
    fmt_bool,
    fmt_float,
    fmt_int,
    fmt_text,
    parse_bool,
    parse_float,
    parse_int,
    parse_opt_bool,
    parse_opt_float,
    parse_opt_int,
    parse_opt_text,
)

T = FloatKind.TEMP
P = FloatKind.POWER


def case_kind_word(kind: CaseKind) -> str:
    """File word of a case kind. Inputs: kind (CaseKind). Outputs: str."""
    if kind is CaseKind.STEADY_SWEEP:
        return "steady_sweep"
    if kind is CaseKind.CYCLIC_SWEEP:
        return "cyclic_sweep"
    return "transient"


def parse_case_kind(word: str) -> CaseKind:
    """Case kind from its file word. Inputs: word (str). Outputs: CaseKind."""
    if word == "steady_sweep":
        return CaseKind.STEADY_SWEEP
    if word == "cyclic_sweep":
        return CaseKind.CYCLIC_SWEEP
    if word == "transient":
        return CaseKind.TRANSIENT
    raise ValueError(f"case kind '{word}' is not steady_sweep, cyclic_sweep or transient.")


class FlowKind(enum.Enum):
    """Kind of a row of a flow table (notes R25)."""

    CONDUCTOR = "CONDUCTOR"
    RADIATION = "RADIATION"
    POWER = "POWER"
    ENV_SOLAR = "ENV_SOLAR"
    ENV_ALBEDO = "ENV_ALBEDO"
    ENV_EARTH_IR = "ENV_EARTH_IR"
    SURFACE_NET_TO_SPACE = "SURFACE_NET_TO_SPACE"


def flow_kind_word(kind: FlowKind) -> str:
    """File word of a flow kind: the member name in lower case.

    Inputs: kind (FlowKind). Outputs: str.
    """
    return kind.value.lower()


def parse_flow_kind(word: str) -> FlowKind:
    """Flow kind from its file word. Inputs: word (str). Outputs: FlowKind."""
    for kind in FlowKind:
        if flow_kind_word(kind) == word:
            return kind
    raise ValueError(f"flow kind '{word}' is not one of {[flow_kind_word(k) for k in FlowKind]}.")


CASE_COLUMNS: tuple[str, ...] = (
    "environment", "life", "case", "kind", "schedule", "coating", "point", "orientation",
    "beta_deg", "duty", "duty_actual", "branch", "node", "t_min_c", "t_max_c", "t_mean_c",
    "t_steady_c", "max_rate_c_per_min", "limit_cold_c", "limit_hot_c", "margin_cold_k",
    "margin_hot_k", "converged", "cycle_error_k", "energy_imbalance", "q_mount_mean_w",
    "q_mount_max_w",
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class CaseRow:
    """One row of ``tables/<case>.csv``: one coating, point, branch and node.

    Inputs:
        environment, life, case (str); kind (CaseKind);
        schedule (str): schedule id in force after inheritance (notes R4);
        coating, point (str): coating id; point name (``point_name``);
        orientation (int | None); beta_deg, duty (float | None): None when the case
            has no such axis (orientation in a station environment);
        duty_actual (float | None): imaging window over the period after clipping;
        branch (int): steady branch, 0 for the first (notes R12);
        node (str);
        t_min_c, t_max_c, t_mean_c (float): over the orbit or run; for a steady row all
            three equal ``t_steady_c``;
        t_steady_c (float | None): steady value of the point;
        max_rate_c_per_min (float | None): largest |dT/dt|; None on steady rows (R14);
        limit_cold_c, limit_hot_c (float | None): the limit that applies (R15);
        margin_cold_k (float | None): ``t_min_c - limit_cold_c``;
        margin_hot_k (float | None): ``limit_hot_c - t_max_c``;
        converged (bool | None); cycle_error_k (float | None);
        energy_imbalance (float | None): relative, rule E1;
        q_mount_mean_w, q_mount_max_w (float | None): mount flow, positive from the
            payload into the environment node; repeated on every row of the point.
    """

    environment: str
    life: str
    case: str
    kind: CaseKind
    schedule: str
    coating: str
    point: str
    orientation: int | None
    beta_deg: float | None
    duty: float | None
    duty_actual: float | None
    branch: int
    node: str
    t_min_c: float
    t_max_c: float
    t_mean_c: float
    t_steady_c: float | None
    max_rate_c_per_min: float | None
    limit_cold_c: float | None
    limit_hot_c: float | None
    margin_cold_k: float | None
    margin_hot_k: float | None
    converged: bool | None
    cycle_error_k: float | None
    energy_imbalance: float | None
    q_mount_mean_w: float | None
    q_mount_max_w: float | None

    def cells(self) -> list[str]:
        """Cells in ``CASE_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_text(self.environment), fmt_text(self.life), fmt_text(self.case),
            case_kind_word(self.kind), fmt_text(self.schedule), fmt_text(self.coating),
            fmt_text(self.point), fmt_int(self.orientation),
            fmt_float(self.beta_deg, FloatKind.ANGLE), fmt_float(self.duty, FloatKind.SHARE),
            fmt_float(self.duty_actual, FloatKind.SHARE), fmt_int(self.branch),
            fmt_text(self.node), fmt_float(self.t_min_c, T), fmt_float(self.t_max_c, T),
            fmt_float(self.t_mean_c, T), fmt_float(self.t_steady_c, T),
            fmt_float(self.max_rate_c_per_min, T), fmt_float(self.limit_cold_c, T),
            fmt_float(self.limit_hot_c, T), fmt_float(self.margin_cold_k, T),
            fmt_float(self.margin_hot_k, T), fmt_bool(self.converged),
            fmt_float(self.cycle_error_k, FloatKind.RATIO),
            fmt_float(self.energy_imbalance, FloatKind.RATIO),
            fmt_float(self.q_mount_mean_w, P), fmt_float(self.q_mount_max_w, P),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line. Inputs: c (list[str]): cells in column order."""
        return cls(
            c[0], c[1], c[2], parse_case_kind(c[3]), c[4], c[5], c[6], parse_opt_int(c[7]),
            parse_opt_float(c[8]), parse_opt_float(c[9]), parse_opt_float(c[10]),
            parse_int(c[11], "branch"), c[12], parse_float(c[13], "t_min_c"),
            parse_float(c[14], "t_max_c"), parse_float(c[15], "t_mean_c"),
            parse_opt_float(c[16]), parse_opt_float(c[17]), parse_opt_float(c[18]),
            parse_opt_float(c[19]), parse_opt_float(c[20]), parse_opt_float(c[21]),
            parse_opt_bool(c[22]), parse_opt_float(c[23]), parse_opt_float(c[24]),
            parse_opt_float(c[25]), parse_opt_float(c[26]),
        )  # fmt: skip


SUMMARY_COLUMNS: tuple[str, ...] = (
    "environment", "life", "case", "coating", "node", "t_max_c", "at_max", "t_min_c",
    "at_min", "t_steady_max_c", "t_steady_min_c", "max_rate_c_per_min", "limit_cold_c",
    "limit_hot_c", "margin_cold_k", "margin_hot_k", "q_mount_mean_w", "q_mount_max_w",
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class SummaryRow:
    """One row of ``summary.csv``: one environment, life, case, coating and node.

    Inputs:
        environment, life, case, coating, node (str);
        t_max_c (float), at_max (str): highest maximum and its point;
        t_min_c (float), at_min (str): lowest minimum and its point;
        t_steady_max_c, t_steady_min_c (float | None): extremes of the steady values;
        max_rate_c_per_min (float | None): largest rate over the case;
        limit_cold_c, limit_hot_c (float | None): the limits that apply (R15);
        margin_cold_k, margin_hot_k (float | None): of the extremes against them;
        q_mount_mean_w, q_mount_max_w (float | None): largest over the case's points.
    """

    environment: str
    life: str
    case: str
    coating: str
    node: str
    t_max_c: float
    at_max: str
    t_min_c: float
    at_min: str
    t_steady_max_c: float | None
    t_steady_min_c: float | None
    max_rate_c_per_min: float | None
    limit_cold_c: float | None
    limit_hot_c: float | None
    margin_cold_k: float | None
    margin_hot_k: float | None
    q_mount_mean_w: float | None
    q_mount_max_w: float | None

    def cells(self) -> list[str]:
        """Cells in ``SUMMARY_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_text(self.environment), fmt_text(self.life), fmt_text(self.case),
            fmt_text(self.coating), fmt_text(self.node), fmt_float(self.t_max_c, T),
            fmt_text(self.at_max), fmt_float(self.t_min_c, T), fmt_text(self.at_min),
            fmt_float(self.t_steady_max_c, T), fmt_float(self.t_steady_min_c, T),
            fmt_float(self.max_rate_c_per_min, T), fmt_float(self.limit_cold_c, T),
            fmt_float(self.limit_hot_c, T), fmt_float(self.margin_cold_k, T),
            fmt_float(self.margin_hot_k, T), fmt_float(self.q_mount_mean_w, P),
            fmt_float(self.q_mount_max_w, P),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line. Inputs: c (list[str]): cells in column order."""
        return cls(
            c[0], c[1], c[2], c[3], c[4], parse_float(c[5], "t_max_c"), c[6],
            parse_float(c[7], "t_min_c"), c[8], parse_opt_float(c[9]), parse_opt_float(c[10]),
            parse_opt_float(c[11]), parse_opt_float(c[12]), parse_opt_float(c[13]),
            parse_opt_float(c[14]), parse_opt_float(c[15]), parse_opt_float(c[16]),
            parse_opt_float(c[17]),
        )  # fmt: skip


HISTORY_FIXED_COLUMNS: tuple[str, ...] = ("coating", "t_s", "sunlit", "mode")


@dataclass(slots=True, frozen=True)
class HistoryRow:
    """One solver output step of one coating in ``<case>__<point>_history.csv``.

    Inputs:
        coating (str);
        t_s (float): one-orbit histories: seconds from orbit noon over one period
            (0 to the period); transients: seconds from the start of the run;
        sunlit (bool); mode (str): power mode in force;
        temps_c (tuple[float, ...]): deg C, in the order of ``History.nodes``.
    """

    coating: str
    t_s: float
    sunlit: bool
    mode: str
    temps_c: tuple[float, ...]

    def cells(self) -> list[str]:
        """Cells in header order. Outputs: list[str]."""
        head = [fmt_text(self.coating), fmt_float(self.t_s, FloatKind.TIME)]
        head += [fmt_bool(self.sunlit), fmt_text(self.mode)]
        return head + [fmt_float(value, T) for value in self.temps_c]

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line. Inputs: c (list[str]): cells in column order."""
        temps = tuple(parse_float(cell, "node temperature") for cell in c[4:])
        return cls(c[0], parse_float(c[1], "t_s"), parse_bool(c[2], "sunlit"), c[3], temps)


@dataclass(slots=True, frozen=True)
class History:
    """A whole history table.

    Inputs: nodes (tuple[str, ...]): node columns in order;
        rows (tuple[HistoryRow, ...]): every coating, every output step.
    """

    nodes: tuple[str, ...]
    rows: tuple[HistoryRow, ...]


FLOW_COLUMNS: tuple[str, ...] = ("coating", "kind", "id", "a", "b", "mean_w", "min_w", "max_w")


@dataclass(slots=True, frozen=True)
class FlowRow:
    """One row of ``flows_<case>__<point>.csv``.

    Inputs:
        coating (str); kind (FlowKind); id (str): conductor, link or node id;
        a, b (str | None): ends; positive flow from a to b; None where there is no
            such end (a power or environment load has only ``a``);
        mean_w, min_w, max_w (float): over the orbit; equal for a steady point.
    """

    coating: str
    kind: FlowKind
    id: str
    a: str | None
    b: str | None
    mean_w: float
    min_w: float
    max_w: float

    def cells(self) -> list[str]:
        """Cells in ``FLOW_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_text(self.coating), flow_kind_word(self.kind), fmt_text(self.id),
            fmt_text(self.a), fmt_text(self.b), fmt_float(self.mean_w, P),
            fmt_float(self.min_w, P), fmt_float(self.max_w, P),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line. Inputs: c (list[str]): cells in column order."""
        return cls(
            c[0], parse_flow_kind(c[1]), c[2], parse_opt_text(c[3]), parse_opt_text(c[4]),
            parse_float(c[5], "mean_w"), parse_float(c[6], "min_w"), parse_float(c[7], "max_w"),
        )  # fmt: skip
