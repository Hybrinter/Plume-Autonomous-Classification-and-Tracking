"""Point names used in table cells and file names (notes R23), and their inverse.

A point name joins with ``_`` the parts a case varies, in the order orientation, beta,
duty: ``att07``, ``beta+75`` / ``beta+0`` / ``beta-45``, ``duty050``. A transient (or a
point with no part at all) is ``run``.

Non-obvious behaviour:
    - The caller decides which parts appear: pass None for an axis the case does not
      vary, even if the point has a value for it (notes R23 "leaving out what the case
      does not vary").
    - Beta is always signed; zero is ``+0`` (also for -0.0). A non-integer value writes
      ``p`` for the decimal point: 37.5 -> ``beta+37p5``.
    - Duty is in percent with at least three integer digits: 0.5 -> ``duty050``,
      1.0 -> ``duty100``, 0.125 -> ``duty012p5``. Values are rounded to 1e-6 before
      writing so 0.29 (28.999999999999996 percent) gives ``duty029``.
    - ``parse_point_name`` returns duty as percent / 100 and beta as written, so
      ``parse_point_name(point_name(...))`` gives back the values for any value with at
      most six decimals.

Satisfies: notes R23 (thermal tool redesign).
"""

import re
from dataclasses import dataclass

RUN_POINT = "run"
_PART = re.compile(r"^(att)(\d+)$|^(beta)([+-])(\d+(?:p\d+)?)$|^(duty)(\d+(?:p\d+)?)$")


@dataclass(slots=True, frozen=True)
class PointKey:
    """The parts of a point name; None for a part the name does not have.

    Inputs: orientation (int | None); beta_deg (float | None); duty (float | None).
    """

    orientation: int | None
    beta_deg: float | None
    duty: float | None


def _number_text(value: float) -> str:
    """Non-negative number as text with ``p`` for the decimal point.

    Inputs: value (float): >= 0. Outputs: str, e.g. ``75``, ``37p5``.
    """
    rounded = round(value, 6)
    if rounded == int(rounded):
        return str(int(rounded))
    text = f"{rounded:.6f}".rstrip("0")
    return text.replace(".", "p")


def point_name(orientation: int | None, beta_deg: float | None, duty: float | None) -> str:
    """Name of a point.

    Inputs: orientation (int | None): 0 to 23; beta_deg (float | None); duty
        (float | None): 0 to 1. None leaves the part out.
    Outputs: str, e.g. ``beta+0``, ``beta-75_duty100``, ``att07_beta-45``; ``run`` when
        every part is None.
    """
    parts: list[str] = []
    if orientation is not None:
        if orientation < 0:
            raise ValueError(f"orientation {orientation} is negative; use 0 to 23.")
        parts.append(f"att{orientation:02d}")
    if beta_deg is not None:
        sign = "-" if round(beta_deg, 6) < 0.0 else "+"
        parts.append(f"beta{sign}{_number_text(abs(beta_deg))}")
    if duty is not None:
        if duty < 0.0:
            raise ValueError(f"duty {duty} is negative; use 0 to 1.")
        text = _number_text(duty * 100.0)
        whole, _, frac = text.partition("p")
        parts.append(f"duty{whole.zfill(3)}" + (f"p{frac}" if frac else ""))
    return "_".join(parts) if parts else RUN_POINT


def _number_value(text: str) -> float:
    """Inverse of ``_number_text``. Inputs: text (str). Outputs: float."""
    return float(text.replace("p", "."))


def parse_point_name(name: str) -> PointKey:
    """Parts of a point name.

    Inputs: name (str). Outputs: PointKey; all None for ``run``.
    Notes: raises ValueError for a name that is not a point name (wrong part, part
    twice, parts out of order).
    """
    if name == RUN_POINT:
        return PointKey(None, None, None)
    orientation: int | None = None
    beta: float | None = None
    duty: float | None = None
    order = -1
    for part in name.split("_"):
        match = _PART.match(part)
        if match is None:
            raise ValueError(f"'{name}' is not a point name (part '{part}').")
        if match.group(1) is not None and order < 0:
            orientation, order = int(match.group(2)), 0
        elif match.group(3) is not None and order < 1:
            magnitude = _number_value(match.group(5))
            beta, order = (-magnitude if match.group(4) == "-" else magnitude), 1
        elif match.group(6) is not None and order < 2:
            duty, order = _number_value(match.group(7)) / 100.0, 2
        else:
            raise ValueError(f"'{name}' is not a point name (part '{part}' out of order).")
    return PointKey(orientation, beta, duty)


def is_point_name(name: str) -> bool:
    """True when ``name`` parses as a point name. Inputs: name (str). Outputs: bool."""
    try:
        parse_point_name(name)
    except ValueError:
        return False
    return True
