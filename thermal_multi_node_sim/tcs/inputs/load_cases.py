"""Read a parsed case file (schema ``tcs-cases/1``) into ``CaseFile``.

Non-obvious behaviour:
    - The keys a case takes depend on its kind (table ``KIND_KEYS``, spec 4.1). A key
      that some kind takes but this kind does not is S2 with its own message; a key that
      no kind takes is an unknown key (S2) as in every other file.
    - Required: ``id``, ``title``, ``kind`` on every case; ``environment`` and ``pose``
      on bounds and ``orbit`` cases (a transient may take them by ``like``); ``mode`` on
      bounds; ``beta_deg``, ``flux``, ``schedule`` and ``life`` on ``orbit`` cases
      (``duty`` is optional: left out, the schedule's duty); ``start`` on transients.
    - Exactly one of: ``beta_search_deg`` and ``beta_deg`` on a ``bound_hot``; the stop
      forms ``duration_h``, ``duration_orbits`` and ``until_settled`` on a transient;
      ``uniform_c``, ``state_file`` and ``end_of`` in ``start`` (``state_file`` also
      needs ``default_c``). Any other count is S2.
    - Words are mapped to enums here (``kind``, ``attitude``, ``life``, the two
      ``orientation`` directions); a word outside its set is S2. Value ranges (beta,
      duty, perpendicular directions, durations, temperatures) are rule S5 in
      ``validate_cases``.
    - ``*_c`` values become kelvin, ``duration_h`` seconds.
    - ``CaseFile.source`` is ``Path(sink.source)``; ``tcs.inputs.load`` replaces it with
      the full path of the file.

Functions: read_cases.

Satisfies: spec 3.3, 4.1, rules S1 and S2 (thermal tool redesign).
"""

from pathlib import Path

from ..types import Life, Severity
from .case_schema import (
    CaseDef,
    CaseFile,
    CaseKind,
    LvlhDirection,
    Orientation,
    Settle,
    Start,
    StartKind,
)
from .load_env import ATTITUDES
from .load_graph import check_schema
from .load_json import Json
from .load_reader import Fields, Sink

CASES_SCHEMA = "tcs-cases/1"
SECONDS_PER_HOUR = 3600.0
KINDS = {
    "bound_hot": CaseKind.BOUND_HOT,
    "bound_cold": CaseKind.BOUND_COLD,
    "orbit": CaseKind.ORBIT,
    "transient": CaseKind.TRANSIENT,
}
KIND_WORDS = {kind: word for word, kind in KINDS.items()}
LIVES = {"bol": Life.BOL, "eol": Life.EOL}
DIRECTIONS = {member.value.lower(): member for member in LvlhDirection}
_COMMON = ("id", "title", "kind", "environment", "pose", "attitude", "orientation")
_PROV = ("tag", "src", "note")
_POINT = ("beta_deg", "flux", "schedule", "duty", "life")
STOP_KEYS = ("duration_h", "duration_orbits", "until_settled")
START_FORMS = ("uniform_c", "state_file", "end_of")
KIND_KEYS: dict[CaseKind, frozenset[str]] = {
    CaseKind.BOUND_HOT: frozenset(
        _COMMON + _PROV + ("mode", "beta_search_deg", "beta_deg", "heatflow")
    ),
    CaseKind.BOUND_COLD: frozenset(_COMMON + _PROV + ("mode", "heatflow")),
    CaseKind.ORBIT: frozenset(_COMMON + _PROV + _POINT + ("heatflow",)),
    CaseKind.TRANSIENT: frozenset(
        _COMMON + _PROV + _POINT + ("like", "start", "history") + STOP_KEYS
    ),
}
ALL_KEYS: frozenset[str] = frozenset().union(*KIND_KEYS.values())
_NO_START = Start(StartKind.UNIFORM, None, None, None, None)


def _read_orientation(g: Fields) -> Orientation:
    """Read ``{"x": ..., "z": ...}``. Inputs: g (Fields). Outputs: Orientation."""
    x = g.word("x", DIRECTIONS) or LvlhDirection.RAM
    z = g.word("z", DIRECTIONS) or LvlhDirection.NADIR
    g.done()
    return Orientation(x, z)


def _read_start(sink: Sink, g: Fields) -> Start:
    """Read ``start``: exactly one of the three forms.

    Inputs: sink (Sink); g (Fields): the ``start`` object. Outputs: Start.
    Notes: with more than one form the first is read and the others are only reported;
    with none the placeholder ``_NO_START`` is returned (the file has failed).
    """
    forms = [key for key in START_FORMS if key in g.data]
    if len(forms) != 1:
        sink.add(
            "S2",
            Severity.ERROR,
            g.path,
            "'start' needs exactly one of 'uniform_c', 'state_file' and 'end_of'; "
            f"it has {len(forms)}.",
        )
    for extra in forms[1:]:
        g.has(extra)
    start: Start
    if not forms:
        start = _NO_START
    elif forms[0] == "uniform_c":
        start = Start(StartKind.UNIFORM, g.temp("uniform_c"), None, None, None)
    elif forms[0] == "state_file":
        start = Start(StartKind.STATE_FILE, None, g.text("state_file"), g.temp("default_c"), None)
    else:
        start = Start(StartKind.END_OF, None, None, None, g.text("end_of"))
    g.done()
    return start


def _read_settle(g: Fields) -> Settle:
    """Read ``until_settled``. Inputs: g (Fields). Outputs: Settle."""
    settle = Settle(g.text("reference"), g.opt_integer("max_orbits"))
    g.done()
    return settle


def _exactly_one(sink: Sink, f: Fields, keys: tuple[str, ...], what: str) -> None:
    """S2 unless exactly one of ``keys`` is written.

    Inputs: sink (Sink); f (Fields): the case; keys (tuple[str, ...]); what (str): the
        kind word for the message. Outputs: None.
    """
    count = sum(1 for key in keys if key in f.data)
    if count != 1:
        names = ", ".join(f"'{key}'" for key in keys)
        sink.add(
            "S2",
            Severity.ERROR,
            f.path,
            f"a '{what}' case needs exactly one of {names}; it has {count}.",
        )


def _check_kind_keys(sink: Sink, f: Fields, kind: CaseKind) -> None:
    """S2 for each key that another kind takes but this kind does not.

    Inputs: sink (Sink); f (Fields); kind (CaseKind). Outputs: None.
    Notes: the key is marked read so that ``done`` does not report it again.
    """
    allowed = KIND_KEYS[kind]
    for key in [key for key in f.data if key in ALL_KEYS and key not in allowed]:
        f.has(key)
        sink.add(
            "S2",
            Severity.ERROR,
            f.at(key),
            f"a '{KIND_WORDS[kind]}' case does not take '{key}'; remove it.",
        )


def _flag(f: Fields, key: str) -> bool:
    """Optional true/false, False when absent. Inputs: f; key (str). Outputs: bool."""
    return f.boolean(key) if key in f.data else False


def _beta_search(f: Fields) -> tuple[float, ...] | None:
    """Read ``beta_search_deg`` (a list). Inputs: f (Fields). Outputs: tuple | None."""
    if not f.has("beta_search_deg"):
        return None
    if not isinstance(f.data["beta_search_deg"], list):
        f.bad("beta_search_deg", "a list of numbers")
        return ()
    return f.numbers("beta_search_deg")


def _read_case(sink: Sink, raw: Json, path: str) -> CaseDef:
    """Read one case. Inputs: sink (Sink); raw (Json); path (str). Outputs: CaseDef."""
    f = Fields(sink, raw, path)
    cid, title = f.text("id"), f.text("title")
    written = f.data.get("kind")
    kind = f.word("kind", KINDS) or CaseKind.ORBIT
    if isinstance(written, str) and written in KINDS:
        _check_kind_keys(sink, f, kind)
    allowed = KIND_KEYS[kind]
    transient = kind is CaseKind.TRANSIENT
    environment = f.opt_text("environment") if transient else f.text("environment")
    pose = f.opt_text("pose") if transient else f.text("pose")
    attitude = f.word("attitude", ATTITUDES, False)
    g = f.sub("orientation", False)
    orientation = None if g is None else _read_orientation(g)
    bound = kind in (CaseKind.BOUND_HOT, CaseKind.BOUND_COLD)
    mode = f.text("mode") if bound else None
    search = _beta_search(f) if "beta_search_deg" in allowed else None
    if kind is CaseKind.BOUND_HOT:
        _exactly_one(sink, f, ("beta_search_deg", "beta_deg"), "bound_hot")
    point = "flux" in allowed
    orbit = kind is CaseKind.ORBIT
    beta = f.opt_number("beta_deg", orbit) if "beta_deg" in allowed else None
    flux = f.text("flux") if orbit else f.opt_text("flux") if point else None
    schedule = f.text("schedule") if orbit else f.opt_text("schedule") if point else None
    duty = f.opt_number("duty") if point else None
    life = f.word("life", LIVES, orbit) if point else None
    like = f.opt_text("like") if transient else None
    start: Start | None = None
    settle: Settle | None = None
    duration_s: float | None = None
    duration_orbits: int | None = None
    if transient:
        g = f.sub("start")
        start = _read_start(sink, g) if g is not None and "start" in f.data else _NO_START
        _exactly_one(sink, f, STOP_KEYS, "transient")
        hours = f.opt_number("duration_h")
        duration_s = None if hours is None else hours * SECONDS_PER_HOUR
        duration_orbits = f.opt_integer("duration_orbits")
        h = f.sub("until_settled", False)
        settle = None if h is None else _read_settle(h)
    history = _flag(f, "history") if transient else False
    heatflow = _flag(f, "heatflow") if "heatflow" in allowed else False
    case = CaseDef(
        cid, title, kind, environment, pose, attitude, orientation, mode, search, beta,
        flux, schedule, duty, life, like, start, duration_s, duration_orbits, settle,
        history, heatflow, f.prov(),
    )  # fmt: skip
    f.done()
    return case


def read_cases(sink: Sink, raw: Json) -> CaseFile:
    """Read a whole parsed case file.

    Inputs: sink (Sink); raw (Json).
    Outputs: CaseFile with ``source`` = ``Path(sink.source)``; meaningful only when
        ``sink.failed`` is False.
    """
    f = Fields(sink, raw, "")
    check_schema(f, CASES_SCHEMA)
    name = f.text("name")
    description = f.opt_text("description") or ""
    cases = tuple(_read_case(sink, item, path) for item, path in f.items("cases", True))
    f.done()
    return CaseFile(Path(sink.source), name, description, cases)
