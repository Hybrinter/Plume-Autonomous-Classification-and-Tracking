"""Canonical layout of graph, environment, study, case and config files (``fmt``, rule S8).

The writer works on the raw parsed JSON, so nothing is converted or lost: numbers keep
their written type (an integer stays an integer) and every key stays.

Layout rules:
    - Top level: one key per line, in a fixed order per file kind (chosen by ``schema``);
      keys the order does not know follow in written order.
    - A top-level list of objects, or a top-level map whose values are all objects, is
      written one record per line (materials, finishes, poses, power rows, nodes,
      conductors, sky regions, cases, flux sets, schedules). Other top-level values stay
      on one line.
    - Inside a record, a non-empty ``mass``, ``surfaces`` or ``parts`` list is expanded
      one item per line, three columns deeper than the record; the keys before the
      first expanded list share the record's first line.
    - Keys of nested objects follow one global order (``HEAD`` then unknown keys in
      written order then ``TAIL``), so provenance comes last on every line. ``HEAD``
      holds the record orders of every file kind as subsequences: a case record
      (``id, title, kind, environment, pose, attitude, orientation, mode,
      beta_search_deg, beta_deg, flux, schedule, duty, life, like, start, duration_h,
      duration_orbits, until_settled, history, heatflow``), a case ``start``
      (``uniform_c, state_file, default_c, end_of``), ``until_settled`` (``reference,
      max_orbits``), ``orientation`` (``x, z``), a mission window (``start, end``) and a
      boundary temperature (``high, low``).
    - Floats are written with ``repr`` (shortest text that reads back to the same
      float), integers as integers, strings with ASCII escapes. ``\\n`` line ends and
      one trailing newline. ``format_text(format_text(t)) == format_text(t)``.

Satisfies: spec 5.2, 5.7, 5.13 (``fmt``), rule S8 (thermal tool redesign).
"""

import json
import math
from pathlib import Path

from .load_json import Json, JsonObject, parse_json

TOP_ORDER: dict[str, tuple[str, ...]] = {
    "tcs-graph/1": (
        "schema", "name", "description", "frame", "totals", "materials", "finishes",
        "poses", "power", "mount", "nodes", "conductors",
    ),
    "tcs-env/1": (
        "schema", "name", "description", "frame", "attitude", "poses", "placement", "mount",
        "finishes", "nodes", "conductors", "sky", "reference_loads",
    ),
    "tcs-study/1": (
        "schema", "description", "orbit", "solar_constant_w_per_m2", "mission_window",
        "flux_sets", "space_temp_k", "guideline_c", "schedules",
    ),
    "tcs-cases/1": ("schema", "name", "description", "cases"),
    "tcs-config-geometry/1": (
        "schema", "description", "rays_per_surface", "ray_seed", "visibility_directions",
        "visibility_points_per_surface", "chunk_rays",
    ),
    "tcs-config-loads/1": ("schema", "description", "flux_steps_per_orbit"),
    "tcs-config-steady/1": (
        "schema", "description", "residual_tol_w", "max_step_k", "max_iterations",
    ),
    "tcs-config-integrator/1": (
        "schema", "description", "residual_tol_w", "step_tol_k", "max_step_k",
        "max_iterations_per_step", "max_split_depth", "bdf2_max_step_ratio",
    ),
    "tcs-config-orbit/1": ("schema", "description", "dt_s", "tol_k", "max_orbits"),
    "tcs-config-transient/1": (
        "schema", "description", "dt_s", "settle_tol_k", "settle_confirm_orbits",
        "default_max_orbits",
    ),
    "tcs-config-checks/1": (
        "schema", "description", "max_back_hit", "geometry_check_tol", "energy_imbalance_max",
        "mean_vs_steady_warn_k", "bound_tol_k",
    ),
}  # fmt: skip

HEAD: tuple[str, ...] = (
    "id", "node", "to", "what", "label", "title", "color", "kind", "set", "shape", "group",
    "a", "b", "environment", "pose", "attitude", "orientation", "mode", "on_mode", "off_mode",
    "beta_search_deg", "beta_deg", "flux", "schedule", "duty", "life", "like", "start", "end",
    "uniform_c", "state_file", "default_c", "end_of", "duration_h", "duration_orbits",
    "until_settled", "reference", "max_orbits", "history", "heatflow", "x", "z", "view_xy",
    "heat_capacity_j_per_k", "temp_c", "high", "low", "origin_m", "rotate", "corner_m",
    "edge_u_m", "edge_v_m", "center_m", "normal", "toward", "axis", "pivot_m", "angle_deg",
    "moves", "x_m", "y_m", "z_m", "radius_m", "az_deg", "el_deg", "half_angle_deg", "side",
    "masked_by", "finish", "footprint", "material", "mass_kg", "size_m", "section_m",
    "length_m", "g_w_per_k", "count", "g_on_w_per_k", "g_off_w_per_k", "on_above_c",
    "off_below_c", "sense", "q_max_w", "starts_on", "w", "power_w", "cp_j_per_kg_k",
    "k_w_per_m_k", "rho_kg_per_m3", "absorptance", "bol", "eol", "emittance", "min_temp_c",
    "solar_w_per_m2", "albedo", "olr_w_per_m2", "altitude_m", "albedo_sza_correction", "min",
    "max", "cold_survival_c", "cold_operating_c", "hot_operating_c", "hot_survival_c",
    "max_rate_c_per_min", "rays_per_surface", "ray_seed", "max_back_hit",
    "visibility_directions", "visibility_points_per_surface", "flux_steps_per_orbit",
    "switch",
)  # fmt: skip
TAIL: tuple[str, ...] = ("tag", "src", "note", "mass", "limits", "surfaces", "parts")
EXPANDED: frozenset[str] = frozenset({"mass", "surfaces", "parts"})
_HEAD_RANK = {key: i for i, key in enumerate(HEAD)}
_TAIL_RANK = {key: i for i, key in enumerate(TAIL)}


def _ordered(obj: dict[str, Json]) -> list[str]:
    """Keys of a nested object in canonical order.

    Inputs: obj (dict[str, Json]). Outputs: list[str]: HEAD keys, unknown keys in
    written order, TAIL keys.
    """
    head = sorted((k for k in obj if k in _HEAD_RANK), key=lambda k: _HEAD_RANK[k])
    middle = [k for k in obj if k not in _HEAD_RANK and k not in _TAIL_RANK]
    tail = sorted((k for k in obj if k in _TAIL_RANK), key=lambda k: _TAIL_RANK[k])
    return head + middle + tail


def _scalar(value: Json) -> str:
    """Text of a scalar. Inputs: value (Json). Outputs: str.

    Notes: raises ValueError for a non-finite float (not valid JSON).
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{value!r} is not a JSON number")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    raise ValueError(f"not a JSON scalar: {value!r}")


def inline(value: Json) -> str:
    """One-line canonical text of any JSON value.

    Inputs: value (Json). Outputs: str with ``", "`` and ``": "`` separators.
    """
    if isinstance(value, dict):
        pairs = (f"{_scalar(k)}: {inline(value[k])}" for k in _ordered(value))
        return "{" + ", ".join(pairs) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(inline(item) for item in value) + "]"
    return _scalar(value)


def _is_expanded(key: str, value: Json) -> bool:
    """True for a non-empty mass/surfaces/parts list of objects. Outputs: bool."""
    return (
        key in EXPANDED
        and isinstance(value, list)
        and len(value) > 0
        and all(isinstance(item, dict) for item in value)
    )


def _record(obj: Json, indent: int) -> list[str]:
    """Lines of one record.

    Inputs: obj (Json): the record; indent (int): column of its opening brace.
    Outputs: list[str]: one line, or several when it holds an expanded list.
    """
    pad = " " * indent
    if not isinstance(obj, dict):
        return [pad + inline(obj)]
    keys = _ordered(obj)
    expanded = [k for k in keys if _is_expanded(k, obj[k])]
    if not expanded:
        return [pad + inline(obj)]
    first = keys.index(expanded[0])
    lines = [pad + "{" + ", ".join(f"{_scalar(k)}: {inline(obj[k])}" for k in keys[:first])]
    inner = " " * (indent + 1)
    for key in keys[first:]:
        if not lines[-1].endswith("{"):
            lines[-1] += ","
        value = obj[key]
        if key in expanded and isinstance(value, list):
            lines.append(f"{inner}{_scalar(key)}: [")
            for i, item in enumerate(value):
                sub = _record(item, indent + 3)
                if i < len(value) - 1:
                    sub[-1] += ","
                lines.extend(sub)
            lines.append(inner + "]")
        else:
            lines.append(f"{inner}{_scalar(key)}: {inline(value)}")
    lines[-1] += "}"
    return lines


def _container_lines(key: str, value: Json) -> list[str] | None:
    """Lines of a top-level record container, or None if the value stays on one line.

    Inputs: key (str); value (Json). Outputs: list[str] | None.
    """
    head = f"  {_scalar(key)}: "
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        lines = [head + "["]
        for i, item in enumerate(value):
            sub = _record(item, 4)
            if i < len(value) - 1:
                sub[-1] += ","
            lines.extend(sub)
        return lines + ["  ]"]
    if isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values()):
        lines = [head + "{"]
        names = list(value)
        for i, name in enumerate(names):
            sub = _record(value[name], 4)
            sub[0] = f"    {_scalar(name)}: {sub[0].lstrip()}"
            if i < len(names) - 1:
                sub[-1] += ","
            lines.extend(sub)
        return lines + ["  }"]
    return None


def format_json(value: Json) -> str:
    """Canonical text of a parsed file.

    Inputs: value (Json): the parsed file (an object).
    Outputs: str: the canonical text with a trailing newline.
    Notes: raises ValueError when the value is not an object.
    """
    if not isinstance(value, dict):
        raise ValueError("the file must hold one JSON object { ... }")
    schema = value.get("schema")
    order = TOP_ORDER.get(schema, ()) if isinstance(schema, str) else ()
    keys = [k for k in order if k in value] + [k for k in value if k not in order]
    lines = ["{"]
    for i, key in enumerate(keys):
        block = _container_lines(key, value[key])
        if block is None:
            block = [f"  {_scalar(key)}: {inline(value[key])}"]
        if i < len(keys) - 1:
            block[-1] += ","
        lines.extend(block)
    lines.append("}")
    return "\n".join(lines) + "\n"


def format_text(text: str) -> str:
    """Canonical text of a file's text.

    Inputs: text (str). Outputs: str.
    Notes: raises ValueError if the text is not JSON or writes a key twice in one object
    (``fmt`` would silently drop one of the values).
    """
    value, error = parse_json(text)
    if error is not None:
        raise ValueError(f"not valid JSON: {error}")
    _refuse_duplicates(value)
    return format_json(value)


def _refuse_duplicates(value: Json) -> None:
    """Raise ValueError if any object of ``value`` wrote a key twice. Outputs: None."""
    if isinstance(value, dict):
        if isinstance(value, JsonObject) and value.duplicates:
            raise ValueError(f"key '{value.duplicates[0]}' is written twice in one object")
        for item in value.values():
            _refuse_duplicates(item)
    elif isinstance(value, list):
        for item in value:
            _refuse_duplicates(item)


def is_canonical(text: str) -> bool:
    """True if the text is already in canonical layout.

    Inputs: text (str). Outputs: bool; False if the text cannot be formatted.
    Notes: ``\\r\\n`` line ends are read as ``\\n`` (a Windows checkout is canonical).
    """
    normalized = text.replace("\r\n", "\n")
    try:
        return format_text(normalized) == normalized
    except ValueError:
        return False


def format_file(path: Path, check: bool) -> bool:
    """Rewrite one file in canonical layout, or only report.

    Inputs: path (Path); check (bool): True only reports.
    Outputs: bool: True if the file was already canonical.
    Notes: raises ValueError (from ``format_text``) for a file that is not valid JSON;
    writes UTF-8 with ``\\n`` line ends.
    """
    text = path.read_text(encoding="utf-8")
    canonical = format_text(text.replace("\r\n", "\n"))
    already = canonical == text.replace("\r\n", "\n")
    if not check and canonical != text:
        path.write_text(canonical, encoding="utf-8", newline="\n")
    return already
