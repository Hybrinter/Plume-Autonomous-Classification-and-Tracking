"""Strict JSON reading helpers shared by the graph, environment and study loaders.

Non-obvious behaviour:
    - Parsing (``parse_json``, ``JsonObject``) is in ``load_json``.
    - ``Fields`` wraps one JSON object. Every accessor marks its key as read; ``done``
      then reports every key that was not read as unknown (rule S2). So the allowed key
      set of a record is exactly what its reader asks for, including the keys of the
      shape or kind it turned out to be.
    - A missing required key or a wrong type is an S2 ERROR and sets ``Sink.failed``;
      the accessor returns a placeholder so reading can go on and report more findings.
      The entry functions return None for the object when ``failed`` is set.
    - Object ids are ``<file>:<path>``; a list item is labelled by its ``id`` (or
      ``case`` / ``node``) when it has one, else by its index.

Satisfies: spec 5.2, rules S1 and S2 (thermal tool redesign).
"""

import datetime
import enum
import re
from dataclasses import dataclass, field

from ..types import Finding, Severity, c_to_k
from .graph_schema import Provenance
from .load_json import AXES, Json, JsonObject
from .shape_schema import Coord, Direction, Vec3

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
PLACEHOLDER_DATE = datetime.date(2000, 1, 1)


@dataclass(slots=True)
class Sink:
    """Collects findings of one file.

    Inputs: source (str): file name used as the prefix of object ids.
    Notes: ``failed`` is set by any S1 parse error or S2 structural error.
    """

    source: str
    findings: list[Finding] = field(default_factory=list)
    failed: bool = False

    def add(self, rule: str, severity: Severity, path: str, message: str) -> None:
        """Record one finding.

        Inputs: rule (str); severity (Severity); path (str); message (str).
        Outputs: None. Notes: an ERROR of rule S1 or S2 sets ``failed``.
        """
        self.findings.append(Finding(rule, severity, f"{self.source}:{path}", message))
        if severity is Severity.ERROR and rule in ("S1", "S2"):
            self.failed = True


def _join(path: str, key: str) -> str:
    """Join a path and a key. Inputs: path, key (str). Outputs: str."""
    return key if not path else f"{path}.{key}"


def _is_number(value: Json) -> bool:
    """True for int or float but not bool. Inputs: value (Json). Outputs: bool."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def item_label(value: Json, index: int) -> str:
    """Label of a list item for an object id.

    Inputs: value (Json); index (int). Outputs: str: ``id``, ``case`` or ``node`` value,
    or the index.
    """
    if isinstance(value, dict):
        for key in ("id", "case", "node"):
            found = value.get(key)
            if isinstance(found, str):
                return found
    return str(index)


class Fields:
    """Strict accessor for one JSON object (see the module notes).

    Inputs: sink (Sink); raw (Json): the value that must be an object; path (str).
    """

    __slots__ = ("sink", "path", "data", "used")

    def __init__(self, sink: Sink, raw: Json, path: str) -> None:
        """Check that ``raw`` is an object and report duplicate keys.

        Inputs: sink (Sink); raw (Json); path (str). Outputs: None.
        """
        self.sink = sink
        self.path = path
        self.used: list[str] = []
        if isinstance(raw, dict):
            self.data: dict[str, Json] = raw
            if isinstance(raw, JsonObject):
                for key in raw.duplicates:
                    sink.add(
                        "S1",
                        Severity.ERROR,
                        _join(path, key),
                        f"key '{key}' is written twice in one object; keep one.",
                    )
        else:
            self.data = {}
            sink.add("S2", Severity.ERROR, path or "(file)", "must be a JSON object { ... }.")

    def at(self, key: str) -> str:
        """Object id of a key. Inputs: key (str). Outputs: str."""
        return _join(self.path, key)

    def has(self, key: str) -> bool:
        """True if the key is written; marks it read. Inputs: key (str). Outputs: bool."""
        if key not in self.used:
            self.used.append(key)
        return key in self.data

    def bad(self, key: str, expected: str) -> None:
        """Report a wrong type or value. Inputs: key, expected (str). Outputs: None."""
        self.sink.add("S2", Severity.ERROR, self.at(key), f"'{key}' must be {expected}.")

    def _get(self, key: str, required: bool) -> Json:
        """Raw value, or None (reported if required). Inputs: key; required. Outputs: Json."""
        if self.has(key):
            return self.data[key]
        if required:
            self.sink.add(
                "S2",
                Severity.ERROR,
                self.at(key),
                f"required key '{key}' is missing; add it.",
            )
        return None

    def raw(self, key: str) -> Json:
        """Raw value of an optional key (None when absent). Inputs: key. Outputs: Json."""
        return self._get(key, False)

    def text(self, key: str) -> str:
        """Required string. Inputs: key (str). Outputs: str ("" on error)."""
        value = self._get(key, True)
        if isinstance(value, str):
            return value
        if value is not None:
            self.bad(key, "a string")
        return ""

    def opt_text(self, key: str) -> str | None:
        """Optional string. Inputs: key (str). Outputs: str | None."""
        value = self._get(key, False)
        if value is None or isinstance(value, str):
            return value
        self.bad(key, "a string")
        return None

    def number(self, key: str) -> float:
        """Required number. Inputs: key (str). Outputs: float (0.0 on error)."""
        value = self.opt_number(key, True)
        return 0.0 if value is None else value

    def opt_number(self, key: str, required: bool = False) -> float | None:
        """Optional number. Inputs: key (str); required (bool). Outputs: float | None."""
        value = self._get(key, required)
        if value is None:
            return None
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        self.bad(key, "a number")
        return None

    def temp(self, key: str) -> float:
        """Required temperature written in deg C. Inputs: key. Outputs: float (kelvin)."""
        return c_to_k(self.number(key))

    def opt_temp(self, key: str) -> float | None:
        """Optional temperature in deg C. Inputs: key. Outputs: float | None (kelvin)."""
        value = self.opt_number(key)
        return None if value is None else c_to_k(value)

    def date(self, key: str) -> datetime.date:
        """Required calendar date written ``YYYY-MM-DD``.

        Inputs: key (str). Outputs: datetime.date (``PLACEHOLDER_DATE`` on error).
        Notes: a string of another form, or a day that does not exist (``2028-02-30``),
        is S2.
        """
        value = self._get(key, True)
        if value is None:
            return PLACEHOLDER_DATE
        if isinstance(value, str) and _DATE.fullmatch(value) is not None:
            try:
                return datetime.date.fromisoformat(value)
            except ValueError:
                pass
        self.bad(key, "a date written YYYY-MM-DD")
        return PLACEHOLDER_DATE

    def integer(self, key: str) -> int:
        """Required integer. Inputs: key (str). Outputs: int (0 on error)."""
        value = self.opt_integer(key, True)
        return 0 if value is None else value

    def opt_integer(self, key: str, required: bool = False) -> int | None:
        """Optional integer. Inputs: key (str); required (bool). Outputs: int | None."""
        value = self._get(key, required)
        if value is None:
            return None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        self.bad(key, "a whole number")
        return None

    def boolean(self, key: str) -> bool:
        """Required true/false. Inputs: key (str). Outputs: bool (False on error)."""
        value = self._get(key, True)
        if isinstance(value, bool):
            return value
        if value is not None:
            self.bad(key, "true or false")
        return False

    def numbers(
        self, key: str, size: int | None = None, required: bool = True
    ) -> tuple[float, ...]:
        """List of numbers (a single number is accepted when ``size`` is None).

        Inputs: key (str); size (int | None): exact length, or None for any length;
            required (bool).
        Outputs: tuple[float, ...]; zeros of ``size`` (or empty) on error.
        """
        value = self._get(key, required)
        placeholder = tuple(0.0 for _ in range(size or 0))
        if value is None:
            return placeholder
        if size is None and _is_number(value):
            assert isinstance(value, int | float)
            return (float(value),)
        if isinstance(value, list) and all(_is_number(item) for item in value):
            if size is None or len(value) == size:
                return tuple(float(item) for item in value if isinstance(item, int | float))
        what = "a number or a list of numbers" if size is None else f"a list of {size} numbers"
        self.bad(key, what)
        return placeholder

    def vec3(self, key: str) -> Vec3:
        """Required ``[x, y, z]``. Inputs: key (str). Outputs: Vec3."""
        values = self.numbers(key, 3)
        return (values[0], values[1], values[2])

    def pair(self, key: str) -> tuple[float, float]:
        """Required ``[lo, hi]``. Inputs: key (str). Outputs: tuple[float, float]."""
        values = self.numbers(key, 2)
        return (values[0], values[1])

    def coord(self, key: str) -> Coord:
        """Required number or ``[lo, hi]`` span. Inputs: key. Outputs: Coord."""
        value = self._get(key, True)
        if value is None:
            return 0.0
        if _is_number(value):
            assert isinstance(value, int | float)
            return float(value)
        return self.pair(key)

    def ints(self, key: str) -> tuple[int, ...]:
        """Optional integer or list of integers. Inputs: key. Outputs: tuple[int, ...]."""
        value = self._get(key, False)
        if value is None:
            return ()
        if isinstance(value, int) and not isinstance(value, bool):
            return (value,)
        if isinstance(value, list) and all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        ):
            return tuple(item for item in value if isinstance(item, int))
        self.bad(key, "a whole number or a list of whole numbers")
        return ()

    def texts(self, key: str, required: bool = False) -> tuple[str, ...]:
        """List of strings. Inputs: key (str); required (bool). Outputs: tuple[str, ...]."""
        value = self._get(key, required)
        if value is None:
            return ()
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return tuple(item for item in value if isinstance(item, str))
        self.bad(key, "a list of strings")
        return ()

    def view_xy(self) -> tuple[int, int] | None:
        """Optional ``view_xy`` cell. Outputs: tuple[int, int] | None."""
        value = self._get("view_xy", False)
        if value is None:
            return None
        if (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        ):
            first, second = value
            assert isinstance(first, int) and isinstance(second, int)
            return (first, second)
        self.bad("view_xy", "a list of 2 whole numbers")
        return None

    def direction(self, key: str, required: bool = True) -> Direction | None:
        """Axis name (``+x`` ... ``-z``, or ``x``/``y``/``z``) or a 3-vector.

        Inputs: key (str); required (bool).
        Outputs: Direction | None (a +z placeholder on error when required).
        """
        value = self._get(key, required)
        placeholder = Direction("+z", AXES["+z"]) if required else None
        if value is None:
            return placeholder
        if isinstance(value, str):
            if value in AXES:
                return Direction(value, AXES[value])
        elif isinstance(value, list):
            values = self.numbers(key, 3)
            return Direction(None, (values[0], values[1], values[2]))
        self.bad(key, "an axis name such as '+y' or a list of 3 numbers")
        return placeholder

    def word[E: enum.Enum](
        self, key: str, choices: dict[str, E], required: bool = True
    ) -> E | None:
        """A word from a fixed set, mapped to an enum member.

        Inputs: key (str); choices (dict[str, E]): file word -> member; required (bool).
        Outputs: E | None: the member; the first choice as placeholder on error when
            required, else None.
        """
        value = self._get(key, required)
        placeholder = next(iter(choices.values())) if required else None
        if value is None:
            return placeholder
        if isinstance(value, str) and value in choices:
            return choices[value]
        self.bad(key, "one of " + ", ".join(f"'{word}'" for word in choices))
        return placeholder

    def sub(self, key: str, required: bool = True) -> Fields | None:
        """Nested object. Inputs: key (str); required (bool). Outputs: Fields | None."""
        value = self._get(key, required)
        if value is None:
            return Fields(self.sink, {}, self.at(key)) if required else None
        return Fields(self.sink, value, self.at(key))

    def items(self, key: str, required: bool = False) -> list[tuple[Json, str]]:
        """Items of a list. Inputs: key (str); required (bool).

        Outputs: list[tuple[Json, str]]: each item with its object id path.
        """
        value = self._get(key, required)
        if value is None:
            return []
        if not isinstance(value, list):
            self.bad(key, "a list [ ... ]")
            return []
        base = self.at(key)
        return [(item, f"{base}[{item_label(item, i)}]") for i, item in enumerate(value)]

    def entries(self, key: str, required: bool = False) -> list[tuple[str, Json, str]]:
        """Entries of a map keyed by id. Inputs: key (str); required (bool).

        Outputs: list[tuple[str, Json, str]]: id, value and object id path.
        """
        sub = self.sub(key, required)
        if sub is None:
            return []
        result: list[tuple[str, Json, str]] = []
        for name in list(sub.data):
            sub.has(name)
            result.append((name, sub.data[name], sub.at(name)))
        return result

    def prov(self) -> Provenance:
        """Read the optional ``tag``, ``src`` and ``note``. Outputs: Provenance."""
        return Provenance(self.opt_text("tag"), self.opt_text("src"), self.opt_text("note"))

    def done(self) -> None:
        """Report every key that no accessor read as unknown (S2). Outputs: None."""
        for key in self.data:
            if key not in self.used:
                allowed = ", ".join(self.used)
                self.sink.add(
                    "S2",
                    Severity.ERROR,
                    self.at(key),
                    f"unknown key '{key}'; correct the spelling or remove it "
                    f"(allowed here: {allowed}).",
                )
