"""Cell formatting and parsing for the result tables (notes R17, R18).

Every number that goes into a result table passes through ``fmt_float`` with a
``FloatKind``; every cell read back passes through one of the ``parse_*`` functions.

Non-obvious behaviour:
    - ``None`` is written as an empty cell and an empty cell is read as ``None``.
    - A value that rounds to zero is written without a sign (``0.000``, never ``-0.000``),
      so the same state gives the same bytes whatever the sign of the rounding noise.
    - Non-finite values are written as ``nan``, ``inf`` or ``-inf`` (readable by
      ``float``); the case solvers should not produce them, but a table never hides one.
    - Booleans are written ``true`` / ``false``.
    - The precision per kind follows notes R18: temperatures (and temperature
      differences and rates) to 0.001, powers to 1e-6 W, shares (duty, view factors) to
      1e-6, conductances to 6 significant digits. ``RATIO`` (relative errors) and
      ``ANGLE`` use 6 significant digits; ``TIME`` uses 0.001 s; ``HOURS`` (times
      in hours) uses 1e-6 h.

Satisfies: spec 6 (result tables; thermal tool redesign).
"""

import enum
import math


class FloatKind(enum.Enum):
    """Formatting class of a table number (notes R18)."""

    TEMP = "TEMP"
    POWER = "POWER"
    SHARE = "SHARE"
    CONDUCTANCE = "CONDUCTANCE"
    RATIO = "RATIO"
    ANGLE = "ANGLE"
    TIME = "TIME"
    HOURS = "HOURS"


def _fixed(value: float, decimals: int) -> str:
    """Fixed-point text without a negative zero.

    Inputs: value (float): finite; decimals (int). Outputs: str.
    """
    text = f"{value:.{decimals}f}"
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text


def _significant(value: float, digits: int) -> str:
    """Text with ``digits`` significant digits, no negative zero.

    Inputs: value (float): finite; digits (int). Outputs: str.
    """
    text = f"{value:.{digits}g}"
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text


def fmt_float(value: float | None, kind: FloatKind) -> str:
    """Format one table number.

    Inputs: value (float | None); kind (FloatKind). Outputs: str; empty for None.
    Notes: the single formatting helper of notes R18; see the module docstring.
    """
    if value is None:
        return ""
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0.0 else "-inf"
    if kind is FloatKind.TEMP or kind is FloatKind.TIME:
        return _fixed(value, 3)
    if kind is FloatKind.POWER or kind is FloatKind.SHARE or kind is FloatKind.HOURS:
        return _fixed(value, 6)
    return _significant(value, 6)


def fmt_int(value: int | None) -> str:
    """Format an integer cell. Inputs: value (int | None). Outputs: str; empty for None."""
    return "" if value is None else str(value)


def fmt_bool(value: bool | None) -> str:
    """Format a boolean cell. Inputs: value (bool | None). Outputs: ``true``/``false``/``""``."""
    if value is None:
        return ""
    return "true" if value else "false"


def fmt_text(value: str | None) -> str:
    """Format a text cell. Inputs: value (str | None). Outputs: str; empty for None.

    Notes: text with ``,``, a quote or a line end is rejected, because ids never
    contain them and a quoted cell would make the tables harder to read by hand.
    """
    if value is None:
        return ""
    if any(ch in value for ch in ',"\r\n'):
        raise ValueError(f"table cell '{value}' contains ',' or a quote or a line end.")
    return value


def parse_opt_float(cell: str) -> float | None:
    """Read a number cell. Inputs: cell (str). Outputs: float | None (None when empty)."""
    return None if cell == "" else float(cell)


def parse_float(cell: str, column: str) -> float:
    """Read a number cell that must be present.

    Inputs: cell (str); column (str): for the message. Outputs: float.
    """
    if cell == "":
        raise ValueError(f"table column '{column}' is empty where a number is required.")
    return float(cell)


def parse_opt_int(cell: str) -> int | None:
    """Read an integer cell. Inputs: cell (str). Outputs: int | None."""
    return None if cell == "" else int(cell)


def parse_int(cell: str, column: str) -> int:
    """Read an integer cell that must be present. Inputs: cell, column (str). Outputs: int."""
    if cell == "":
        raise ValueError(f"table column '{column}' is empty where an integer is required.")
    return int(cell)


def parse_opt_bool(cell: str) -> bool | None:
    """Read a boolean cell. Inputs: cell (str). Outputs: bool | None."""
    if cell == "":
        return None
    if cell == "true":
        return True
    if cell == "false":
        return False
    raise ValueError(f"table cell '{cell}' is not 'true' or 'false'.")


def parse_bool(cell: str, column: str) -> bool:
    """Read a boolean cell that must be present. Inputs: cell, column (str). Outputs: bool."""
    value = parse_opt_bool(cell)
    if value is None:
        raise ValueError(f"table column '{column}' is empty where true/false is required.")
    return value


def parse_opt_text(cell: str) -> str | None:
    """Read a text cell. Inputs: cell (str). Outputs: str | None (None when empty)."""
    return None if cell == "" else cell
