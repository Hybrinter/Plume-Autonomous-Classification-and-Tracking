"""Row data classes of the result tables and their conversion to and from CSV cells.

One class per table kind. Field names are the CSV column names, in column order;
``*_COLUMNS`` gives the header. Temperatures are deg C (``*_c``), temperature
differences kelvin (``*_k``), powers watts, times seconds (``settle_time_h``: hours).
The flow table rows are in ``flow_rows``.

Non-obvious behaviour:
    - ``SummaryRow.kind`` is a ``CaseKind`` of the case file schema (one enum for the
      inputs and the tables); the table holds the file word (``bound_hot``,
      ``bound_cold``, ``orbit``, ``transient``), mapped by ``case_kind_word`` and
      ``parse_case_kind``. ``regime`` likewise (``limits.regime_word``).
    - ``None`` is an empty cell: a cell that does not apply to the kind of the case (the
      life, beta, schedule and duty of a bound; the mode of an orbit; the mean
      temperatures of a bound, whose ``t_max_c`` and ``t_min_c`` both hold the bound
      temperature), a limit the node does not have, an orientation in a station
      environment.
    - ``HistoryRow`` holds the node temperatures as a tuple in the column order of its
      table (``History.nodes``); the node columns are named by node id.
    - ``PeakRow.orbit`` is 1-based; ``d_max_k``, ``d_min_k`` and ``settled`` are None for
      a set-duration transient (no reference).
    - ``cells()`` formats with ``table_cells.fmt_float``; ``from_cells`` parses one data
      line whose cells are in header order and raises ValueError for a bad cell.

Classes: SummaryRow, MarginRow, HistoryRow, History, PeakRow. Functions:
case_kind_word, parse_case_kind.

Satisfies: spec 3.3, 3.4, 6 (thermal tool redesign).
"""

from dataclasses import dataclass
from typing import Self

from ..inputs.case_schema import CaseKind
from .limits import Regime, parse_regime, regime_word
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
A = FloatKind.ANGLE


def case_kind_word(kind: CaseKind) -> str:
    """File word of a case kind: the member name in lower case.

    Inputs: kind (CaseKind). Outputs: str.
    """
    return kind.value.lower()


def parse_case_kind(word: str) -> CaseKind:
    """Case kind from its file word.

    Inputs: word (str). Outputs: CaseKind. Notes: raises ValueError for an unknown word.
    """
    for kind in CaseKind:
        if case_kind_word(kind) == word:
            return kind
    raise ValueError(f"case kind '{word}' is not one of {[case_kind_word(k) for k in CaseKind]}.")


SUMMARY_COLUMNS: tuple[str, ...] = (
    "environment", "case", "kind", "regime", "flux", "life", "pose", "attitude",
    "orientation", "orientation_index", "beta_deg", "schedule", "duty", "mode", "node",
    "t_max_c", "t_min_c", "t_mean_c", "t_orbit_mean_c", "max_rate_c_per_min", "limit_cold_c",
    "limit_hot_c", "margin_cold_k", "margin_hot_k", "converged", "orbits", "settle_orbit",
    "settle_time_h", "energy_imbalance", "q_mount_mean_w", "q_mount_max_w", "envelope_load_w",
    "envelope_beta_deg", "envelope_angle_deg",
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class SummaryRow:
    """One row of ``summary.csv``: one case, flux set and node.

    Inputs:
        environment, case (str); kind (CaseKind); regime (Regime);
        flux (str): flux set id (a bound has one row per flux set);
        life (str | None): ``bol`` / ``eol``; None for a bound;
        pose (str); attitude (str | None): station environments;
        orientation (str | None): free environments, e.g. ``x=ram z=nadir``;
        orientation_index (int | None): 0 to 23, free environments;
        beta_deg, duty (float | None); schedule (str | None): None for a bound;
        mode (str | None): power mode of a bound; None for an orbit or a transient;
        node (str);
        t_max_c, t_min_c (float): peaks over the orbit or run; both the bound value for a
            bound;
        t_mean_c (float | None): time mean over the orbit or run; None for a bound;
        t_orbit_mean_c (float | None): orbit-mean steady state; None for a bound;
        max_rate_c_per_min (float | None): largest |dT/dt|; None for a bound;
        limit_cold_c, limit_hot_c (float | None): the limits that apply in the regime;
        margin_cold_k (float | None): ``t_min_c - limit_cold_c``;
        margin_hot_k (float | None): ``limit_hot_c - t_max_c``;
        converged (bool | None); orbits (int | None): orbits integrated;
        settle_orbit (int | None), settle_time_h (float | None): ``until_settled`` only;
        energy_imbalance (float | None): relative, rule E1;
        q_mount_mean_w, q_mount_max_w (float | None): mount flow, repeated on every row;
        envelope_load_w, envelope_beta_deg, envelope_angle_deg (float | None): hot bound
            only: the envelope load of the node and the beta and orbit angle where it
            occurs.
    """

    environment: str
    case: str
    kind: CaseKind
    regime: Regime
    flux: str
    life: str | None
    pose: str
    attitude: str | None
    orientation: str | None
    orientation_index: int | None
    beta_deg: float | None
    schedule: str | None
    duty: float | None
    mode: str | None
    node: str
    t_max_c: float
    t_min_c: float
    t_mean_c: float | None
    t_orbit_mean_c: float | None
    max_rate_c_per_min: float | None
    limit_cold_c: float | None
    limit_hot_c: float | None
    margin_cold_k: float | None
    margin_hot_k: float | None
    converged: bool | None
    orbits: int | None
    settle_orbit: int | None
    settle_time_h: float | None
    energy_imbalance: float | None
    q_mount_mean_w: float | None
    q_mount_max_w: float | None
    envelope_load_w: float | None
    envelope_beta_deg: float | None
    envelope_angle_deg: float | None

    def cells(self) -> list[str]:
        """Cells in ``SUMMARY_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_text(self.environment), fmt_text(self.case), case_kind_word(self.kind),
            regime_word(self.regime), fmt_text(self.flux), fmt_text(self.life),
            fmt_text(self.pose), fmt_text(self.attitude), fmt_text(self.orientation),
            fmt_int(self.orientation_index), fmt_float(self.beta_deg, A),
            fmt_text(self.schedule), fmt_float(self.duty, FloatKind.SHARE),
            fmt_text(self.mode), fmt_text(self.node), fmt_float(self.t_max_c, T),
            fmt_float(self.t_min_c, T), fmt_float(self.t_mean_c, T),
            fmt_float(self.t_orbit_mean_c, T), fmt_float(self.max_rate_c_per_min, T),
            fmt_float(self.limit_cold_c, T), fmt_float(self.limit_hot_c, T),
            fmt_float(self.margin_cold_k, T), fmt_float(self.margin_hot_k, T),
            fmt_bool(self.converged), fmt_int(self.orbits), fmt_int(self.settle_orbit),
            fmt_float(self.settle_time_h, FloatKind.HOURS),
            fmt_float(self.energy_imbalance, FloatKind.RATIO),
            fmt_float(self.q_mount_mean_w, P), fmt_float(self.q_mount_max_w, P),
            fmt_float(self.envelope_load_w, P), fmt_float(self.envelope_beta_deg, A),
            fmt_float(self.envelope_angle_deg, A),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line.

        Inputs: c (list[str]): cells in ``SUMMARY_COLUMNS`` order. Outputs: SummaryRow.
        """
        f = parse_opt_float
        return cls(
            c[0], c[1], parse_case_kind(c[2]), parse_regime(c[3]), c[4], parse_opt_text(c[5]),
            c[6], parse_opt_text(c[7]), parse_opt_text(c[8]), parse_opt_int(c[9]), f(c[10]),
            parse_opt_text(c[11]), f(c[12]), parse_opt_text(c[13]), c[14],
            parse_float(c[15], "t_max_c"), parse_float(c[16], "t_min_c"), f(c[17]), f(c[18]),
            f(c[19]), f(c[20]), f(c[21]), f(c[22]), f(c[23]), parse_opt_bool(c[24]),
            parse_opt_int(c[25]), parse_opt_int(c[26]), f(c[27]), f(c[28]), f(c[29]),
            f(c[30]), f(c[31]), f(c[32]), f(c[33]),
        )  # fmt: skip


MARGIN_COLUMNS: tuple[str, ...] = (
    "environment", "regime", "node", "bound_hot_c", "bound_cold_c", "peak_max_c",
    "peak_max_case", "peak_min_c", "peak_min_case", "limit_cold_c", "limit_hot_c",
    "margin_cold_k", "margin_hot_k",
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class MarginRow:
    """One row of ``margins.csv``: one environment, regime and node.

    Inputs:
        environment (str); regime (Regime); node (str);
        bound_hot_c (float | None): highest hot bound over the bound cases and flux sets;
        bound_cold_c (float | None): lowest cold bound likewise;
        peak_max_c (float | None), peak_max_case (str | None): highest repeating-orbit
            peak and the case that sets it;
        peak_min_c (float | None), peak_min_case (str | None): lowest likewise;
        limit_cold_c, limit_hot_c (float | None): the limits that apply in the regime;
        margin_cold_k (float | None): ``peak_min_c - limit_cold_c``;
        margin_hot_k (float | None): ``limit_hot_c - peak_max_c``.
    """

    environment: str
    regime: Regime
    node: str
    bound_hot_c: float | None
    bound_cold_c: float | None
    peak_max_c: float | None
    peak_max_case: str | None
    peak_min_c: float | None
    peak_min_case: str | None
    limit_cold_c: float | None
    limit_hot_c: float | None
    margin_cold_k: float | None
    margin_hot_k: float | None

    def cells(self) -> list[str]:
        """Cells in ``MARGIN_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_text(self.environment), regime_word(self.regime), fmt_text(self.node),
            fmt_float(self.bound_hot_c, T), fmt_float(self.bound_cold_c, T),
            fmt_float(self.peak_max_c, T), fmt_text(self.peak_max_case),
            fmt_float(self.peak_min_c, T), fmt_text(self.peak_min_case),
            fmt_float(self.limit_cold_c, T), fmt_float(self.limit_hot_c, T),
            fmt_float(self.margin_cold_k, T), fmt_float(self.margin_hot_k, T),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line.

        Inputs: c (list[str]): cells in ``MARGIN_COLUMNS`` order. Outputs: MarginRow.
        """
        f = parse_opt_float
        return cls(
            c[0], parse_regime(c[1]), c[2], f(c[3]), f(c[4]), f(c[5]), parse_opt_text(c[6]),
            f(c[7]), parse_opt_text(c[8]), f(c[9]), f(c[10]), f(c[11]), f(c[12]),
        )  # fmt: skip


HISTORY_FIXED_COLUMNS: tuple[str, ...] = ("t_s", "sunlit", "mode")


@dataclass(slots=True, frozen=True)
class HistoryRow:
    """One solver output step in ``history.csv``.

    Inputs:
        t_s (float): orbit: seconds from orbit noon over one period (0 to the period);
            transient: seconds from the start of the run;
        sunlit (bool); mode (str): power mode in force;
        temps_c (tuple[float, ...]): deg C, in the order of ``History.nodes``.
    """

    t_s: float
    sunlit: bool
    mode: str
    temps_c: tuple[float, ...]

    def cells(self) -> list[str]:
        """Cells in header order. Outputs: list[str]."""
        head = [fmt_float(self.t_s, FloatKind.TIME), fmt_bool(self.sunlit), fmt_text(self.mode)]
        return head + [fmt_float(value, T) for value in self.temps_c]

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line.

        Inputs: c (list[str]): cells in header order. Outputs: HistoryRow.
        """
        temps = tuple(parse_float(cell, "node temperature") for cell in c[3:])
        return cls(parse_float(c[0], "t_s"), parse_bool(c[1], "sunlit"), c[2], temps)


@dataclass(slots=True, frozen=True)
class History:
    """A whole history table.

    Inputs: nodes (tuple[str, ...]): node columns in order;
        rows (tuple[HistoryRow, ...]): every output step, in time order.
    """

    nodes: tuple[str, ...]
    rows: tuple[HistoryRow, ...]


PEAK_COLUMNS: tuple[str, ...] = (
    "orbit", "node", "t_max_c", "t_min_c", "d_max_k", "d_min_k", "settled",
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class PeakRow:
    """One row of ``peaks.csv`` of a transient: one orbit and node.

    Inputs:
        orbit (int): 1-based orbit number; node (str);
        t_max_c, t_min_c (float): peaks of the node over that orbit;
        d_max_k, d_min_k (float | None): peak minus the reference peak, signed;
        settled (bool | None): both distances within the settle tolerance;
            ``d_*`` and ``settled`` are None for a set-duration transient.
    """

    orbit: int
    node: str
    t_max_c: float
    t_min_c: float
    d_max_k: float | None
    d_min_k: float | None
    settled: bool | None

    def cells(self) -> list[str]:
        """Cells in ``PEAK_COLUMNS`` order. Outputs: list[str]."""
        return [
            fmt_int(self.orbit), fmt_text(self.node), fmt_float(self.t_max_c, T),
            fmt_float(self.t_min_c, T), fmt_float(self.d_max_k, T), fmt_float(self.d_min_k, T),
            fmt_bool(self.settled),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line.

        Inputs: c (list[str]): cells in ``PEAK_COLUMNS`` order. Outputs: PeakRow.
        """
        return cls(
            parse_int(c[0], "orbit"), c[1], parse_float(c[2], "t_max_c"),
            parse_float(c[3], "t_min_c"), parse_opt_float(c[4]), parse_opt_float(c[5]),
            parse_opt_bool(c[6]),
        )  # fmt: skip
