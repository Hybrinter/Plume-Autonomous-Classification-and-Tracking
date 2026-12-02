"""File order of the rows of ``summary.csv`` (spec 6).

Non-obvious behaviour:
    - ``sorted_summary`` orders the rows by case (case-file order), then flux set (study
      order), then node (network order). The environment needs no key of its own: a case
      belongs to one environment.
    - The sort is stable, so rows with the same case, flux set and node keep their input
      order (there should be none).
    - A case, flux set or node that is not in its order list raises ValueError: the
      producer and the order lists disagree, and a silent order would hide that.

Functions: sorted_summary.

Satisfies: spec 6 ``summary.csv`` (thermal tool redesign).
"""

from collections.abc import Sequence

from .table_rows import SummaryRow


def _position(positions: dict[str, int], name: str, what: str) -> int:
    """Position of a name in its order list.

    Inputs: positions (dict[str, int]): name to position; name (str); what (str): for the
        message. Outputs: int. Notes: raises ValueError when the name is not in the list.
    """
    if name not in positions:
        raise ValueError(f"summary row {what} '{name}' is not in the {what} order.")
    return positions[name]


def sorted_summary(
    rows: Sequence[SummaryRow],
    case_order: Sequence[str],
    flux_order: Sequence[str],
    node_order: Sequence[str],
) -> list[SummaryRow]:
    """Summary rows in file order.

    Inputs: rows (Sequence[SummaryRow]); case_order (Sequence[str]): case ids in
        case-file order; flux_order (Sequence[str]): flux set ids in study order;
        node_order (Sequence[str]): node ids in network order (payload, then environment
        nodes).
    Outputs: list[SummaryRow]: sorted by case, flux set, node; see the module docstring.
    """
    cases = {name: i for i, name in enumerate(case_order)}
    fluxes = {name: i for i, name in enumerate(flux_order)}
    nodes = {name: i for i, name in enumerate(node_order)}

    def key(row: SummaryRow) -> tuple[int, int, int]:
        """Sort key of a row. Inputs: row (SummaryRow). Outputs: tuple[int, int, int]."""
        return (
            _position(cases, row.case, "case"),
            _position(fluxes, row.flux, "flux"),
            _position(nodes, row.node, "node"),
        )

    return sorted(rows, key=key)
