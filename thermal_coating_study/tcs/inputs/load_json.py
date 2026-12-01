"""Strict JSON parsing: duplicate keys remembered, NaN and Infinity refused.

Non-obvious behaviour:
    - ``parse_json`` uses ``object_pairs_hook`` to build ``JsonObject`` (a ``dict``
      that remembers keys written twice; the last value wins, at the first position).
    - ``AXES`` maps the axis names of the files to unit vectors; an unsigned name
      (``"y"``) is the positive axis.

Satisfies: spec 5.2, rule S1 (thermal tool redesign).
"""

import json

from .shape_schema import Vec3

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]

AXES: dict[str, Vec3] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}


class JsonObject(dict[str, Json]):
    """A JSON object that remembers keys written more than once.

    Inputs: pairs (list[tuple[str, Json]]): the key/value pairs in file order.
    Notes: built by ``json.loads(object_pairs_hook=JsonObject)``.
    """

    __slots__ = ("duplicates",)

    def __init__(self, pairs: list[tuple[str, Json]]) -> None:
        """Fill the dict and record duplicate keys.

        Inputs: pairs (list[tuple[str, Json]]). Outputs: None.
        """
        super().__init__()
        self.duplicates: list[str] = []
        for key, value in pairs:
            if key in self:
                self.duplicates.append(key)
            self[key] = value


def _reject_constant(word: str) -> None:
    """Refuse ``NaN`` / ``Infinity`` while parsing.

    Inputs: word (str). Outputs: never returns. Notes: raises ValueError.
    """
    raise ValueError(f"'{word}' is not a JSON number")


def parse_json(text: str) -> tuple[Json, str | None]:
    """Parse JSON text.

    Inputs: text (str).
    Outputs: tuple[Json, str | None]: the value and None, or None and an error text.
    """
    try:
        value: Json = json.loads(
            text, object_pairs_hook=JsonObject, parse_constant=_reject_constant
        )
    except ValueError as exc:
        return None, str(exc)
    return value, None
