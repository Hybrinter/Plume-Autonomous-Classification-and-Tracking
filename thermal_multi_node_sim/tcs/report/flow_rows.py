"""Rows of a heat-flow table (``flows.csv`` of a case) and their CSV cells.

Non-obvious behaviour:
    - ``FlowRow.kind`` is a ``FlowKind``; the table holds the file word, the member name in
      lower case (``conductor``, ``radiation``, ``power``, ``env_solar``, ``env_albedo``,
      ``env_earth_ir``, ``surface_net_to_space``).
    - A row has no finish or life column: one table belongs to one solved case and flux set.
    - ``None`` is an empty cell: a load has only the end ``a``, the node it enters.

Classes: FlowKind, FlowRow. Functions: flow_kind_word, parse_flow_kind.

Satisfies: spec 5.4 (heat-flow table), 6 (``flows.csv``).
"""

import enum
from dataclasses import dataclass
from typing import Self

from .table_cells import FloatKind, fmt_float, fmt_text, parse_float, parse_opt_text

FLOW_COLUMNS: tuple[str, ...] = ("kind", "id", "a", "b", "mean_w", "min_w", "max_w")


class FlowKind(enum.Enum):
    """Kind of a row of a flow table."""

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
    """Flow kind from its file word.

    Inputs: word (str). Outputs: FlowKind. Notes: raises ValueError for an unknown word.
    """
    for kind in FlowKind:
        if flow_kind_word(kind) == word:
            return kind
    raise ValueError(f"flow kind '{word}' is not one of {[flow_kind_word(k) for k in FlowKind]}.")


@dataclass(slots=True, frozen=True)
class FlowRow:
    """One row of a heat-flow table.

    Inputs (fields):
        kind (FlowKind); id (str): conductor, link, node or surface id;
        a, b (str | None): ends; positive flow from a to b; None where there is no such
            end (a power or environment load has only ``a``);
        mean_w, min_w, max_w (float): over the orbit, W; equal for a steady point.
    """

    kind: FlowKind
    id: str
    a: str | None
    b: str | None
    mean_w: float
    min_w: float
    max_w: float

    def cells(self) -> list[str]:
        """Cells in ``FLOW_COLUMNS`` order. Outputs: list[str]."""
        p = FloatKind.POWER
        return [
            flow_kind_word(self.kind), fmt_text(self.id), fmt_text(self.a), fmt_text(self.b),
            fmt_float(self.mean_w, p), fmt_float(self.min_w, p), fmt_float(self.max_w, p),
        ]  # fmt: skip

    @classmethod
    def from_cells(cls, c: list[str]) -> Self:
        """Row from one data line.

        Inputs: c (list[str]): cells in ``FLOW_COLUMNS`` order. Outputs: FlowRow.
        Notes: raises ValueError for a bad cell.
        """
        return cls(
            parse_flow_kind(c[0]), c[1], parse_opt_text(c[2]), parse_opt_text(c[3]),
            parse_float(c[4], "mean_w"), parse_float(c[5], "min_w"), parse_float(c[6], "max_w"),
        )  # fmt: skip
