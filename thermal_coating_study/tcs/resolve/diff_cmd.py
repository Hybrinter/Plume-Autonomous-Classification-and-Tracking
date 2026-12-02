"""The ``diff`` command (spec 5.6): what changed between two graphs, in up to three
comparisons.

``diff GRAPH_A GRAPH_B [CASES] [--config-dir DIR] [--workers N] [--no-cache] [--study FILE]
[--out DIR]``:

1. Records of the two graph files (``diff_records``).
2. Their resolved graphs, per (environment, pose) that ``check`` traces for the side
   (``runs/<name>/<environment>/resolved/<pose>.json``; ``diff_resolved``).
3. Only with ``CASES``: the results, ``summary.csv`` of ``runs/<a>/<cases>/`` and
   ``runs/<b>/<cases>/`` (``diff_summary``).

The report goes to the terminal and to ``runs/<b>/diff_against_<a>.md`` (``<a>``, ``<b>``:
the graph ``name``, else the file stem).

Non-obvious behaviour:
    - Pairs a side needs (``expected_pairs``), as ``check`` chooses them: without
      ``CASES``, per file of ``environments/`` the poses it declares (``poses``), else every
      pose of the graph; with ``CASES``, the (environment, pose) pairs the cases use (with
      ``like`` applied) that the graph has. They are read from the files as written, so
      a side can be judged without loading it.
    - Missing or stale resolved graphs. A side is stale when a pair it needs has no
      resolved graph, or when a resolved graph of such a pair names another SHA-256 of
      the graph file or of its environment file than the files have now. The command
      then runs ``check`` for that graph with the options of ``diff`` (``--config-dir``,
      ``--workers``, ``--no-cache``, ``--study``, ``--out``, and ``CASES`` as
      ``--cases``), through ``check_cmd.cmd_check``, so its summary lines are printed and
      its files are written into ``runs/<name>/``; result folders of earlier runs stay
      untouched. If ``check`` stops before the trace (an ERROR of a static rule), the
      resolved comparison is skipped and the report says why; if it wrote the resolved
      graphs but found an ERROR in a traced rule, they are compared and the report says
      that ``check`` found an ERROR (``_usable``). ``diff_report`` without a
      ``CheckRunner`` (tests) skips a stale side instead and names the cause.
    - Only the pairs a side needs are compared; other resolved files in the run folder
      (of an earlier check with other cases) are not read.
    - Results. ``diff`` does not run cases. When ``summary.csv`` is missing on a side the
      report names the folder and says that ``run`` must be called for it. A run whose
      ``run.json`` names another graph SHA-256 (``graph.sha256``) than the file has now is
      reported as made from an earlier version of the file. The case-file name is the
      ``name`` inside the file (equal to its stem).
    - Exit code 0 when the report was written (differences do not change it), 1 when a
      graph file or the case file cannot be read.
    - The report has no time stamp and no absolute path (file names and hashes only).

Classes: GraphSide, CheckRunner, CliCheck, Usable. Functions: read_side, expected_pairs,
diff_report, report_path, cmd_diff.

Satisfies: spec 5.6 (``diff``), 6 (run folder layout).
"""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..check_cmd import cmd_check
from ..inputs.case_schema import CaseFile, resolve_cases
from ..inputs.load import load_cases
from ..inputs.load_json import Json, parse_json
from ..report.tables import read_summary, summary_path
from ..types import Severity
from .diff import Section, as_list, as_obj, as_str, render_report, tolerance_lines
from .diff_records import compare_records
from .diff_resolved import TOLERANCES, compare_resolved, numerics_note
from .diff_summary import SUMMARY_FLOOR_K, compare_summaries

TOOL_ROOT: Path = Path(__file__).resolve().parents[2]

type Pairs = dict[tuple[str, str], None]


@dataclass(slots=True, frozen=True)
class GraphSide:
    """One graph of the comparison.

    Inputs: path (Path): the graph file; name (str): graph ``name`` (else the file stem);
        sha256 (str): of the file; data (Json): the parsed file.
    """

    path: Path
    name: str
    sha256: str
    data: Json


@runtime_checkable
class CheckRunner(Protocol):
    """Runs ``check`` for a graph whose resolved graphs are missing or stale."""

    def check(self, graph_path: Path) -> int:
        """Run ``check``. Inputs: graph_path (Path). Outputs: int, its exit code."""
        ...


@dataclass(slots=True, frozen=True)
class CliCheck:
    """``CheckRunner`` that calls ``check_cmd.cmd_check`` with the options of ``diff``.

    Inputs: cases (str | None): the case file, given as ``--cases``; config_dir
        (str | None): None for the default folder; workers (int | None): None for the
        default; no_cache (bool); study (str | None); out (str | None).
    """

    cases: str | None
    config_dir: str | None
    workers: int | None
    no_cache: bool
    study: str | None
    out: str | None

    def check(self, graph_path: Path) -> int:
        """Run ``check`` on one graph. Inputs: graph_path (Path). Outputs: int, exit code."""
        ns = argparse.Namespace(
            graph=str(graph_path), cases=self.cases, env=None, config_dir=self.config_dir,
            workers=self.workers, no_cache=self.no_cache, study=self.study, out=self.out,
        )  # fmt: skip
        return cmd_check(ns)


def _sha256(path: Path) -> str:
    """SHA-256 of a file with ``\\r\\n`` read as ``\\n``. Outputs: str."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_side(path: Path) -> GraphSide:
    """Read one graph file.

    Inputs: path (Path). Outputs: GraphSide.
    Notes: raises ValueError (naming the file) when it cannot be read or parsed.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read '{path}' ({exc}); give an existing graph file.") from exc
    data, error = parse_json(text)
    if error is not None:
        raise ValueError(f"'{path}' is not valid JSON ({error}); fix it or run 'check'.")
    name = as_str(as_obj(data).get("name")) or path.stem
    return GraphSide(path, name, _sha256(path), data)


def _read_json(path: Path) -> Json:
    """Parse a JSON file; None when it cannot be read. Outputs: Json."""
    try:
        return parse_json(path.read_text(encoding="utf-8"))[0]
    except OSError:
        return None


def _graph_poses(side: GraphSide) -> list[str]:
    """Pose ids of a graph file in file order. Outputs: list[str]."""
    return list(as_obj(as_obj(side.data).get("poses")))


def expected_pairs(side: GraphSide, env_dir: Path, cases: CaseFile | None) -> Pairs:
    """The (environment, pose) pairs ``check`` traces for a side (module docstring).

    Inputs: side (GraphSide); env_dir (Path): ``environments/``; cases (CaseFile | None):
        the case file, None without ``CASES``.
    Outputs: Pairs: an ordered set (dict with None values) of (environment, pose).
    Notes: without cases, a ``poses`` entry that is not a list of strings counts as left
        out (every graph pose); an unreadable environment file likewise.
    """
    poses = _graph_poses(side)
    out: Pairs = {}
    if cases is not None:
        for case in resolve_cases(cases):
            if case.environment is not None and case.pose is not None and case.pose in poses:
                out[(case.environment, case.pose)] = None
        return out
    for env_file in sorted(env_dir.glob("*.json")):
        declared = as_list(as_obj(_read_json(env_file)).get("poses"))
        names = [p for p in (as_str(v) for v in declared) if p is not None]
        for pose in names if declared and len(names) == len(declared) else poses:
            out[(env_file.stem, pose)] = None
    return out


def _resolved_file(run_dir: Path, pair: tuple[str, str]) -> Path:
    """``<run_dir>/<environment>/resolved/<pose>.json``. Outputs: Path."""
    return run_dir / pair[0] / "resolved" / f"{pair[1]}.json"


def _stale_reason(side: GraphSide, run_dir: Path, env_dir: Path, pairs: Pairs) -> str | None:
    """Why the resolved graphs of a side cannot be used, or None.

    Inputs: side; run_dir (``runs/<name>``); env_dir (``environments/``); pairs (Pairs):
        the pairs the side needs. Outputs: str | None.
    """
    files = {p: _resolved_file(run_dir, p) for p in pairs}
    if files and not any(f.is_file() for f in files.values()):
        return f"runs/{side.name} has no resolved graphs"
    for (env, pose), path in files.items():
        if not path.is_file():
            return f"runs/{side.name} has no resolved graph for {env} / {pose}"
    for (env, pose), path in files.items():
        data = as_obj(_read_json(path))
        if as_str(as_obj(data.get("graph")).get("sha256")) != side.sha256:
            return f"{env}/resolved/{pose}.json was made from another version of {side.path.name}"
        env_file = env_dir / f"{env}.json"
        env_sha = as_str(as_obj(data.get("environment")).get("sha256"))
        if env_file.is_file() and env_sha != _sha256(env_file):
            return f"{env}/resolved/{pose}.json was made from another version of {env_file.name}"
    return None


@dataclass(slots=True, frozen=True)
class Usable:
    """State of the resolved graphs of one side.

    Inputs: reason (str | None): why they are not compared, None when they are; note
        (str | None): a line for the report (``check`` was run and found an ERROR).
    """

    reason: str | None
    note: str | None


def _usable(
    side: GraphSide, run_dir: Path, env_dir: Path, pairs: Pairs, runner: CheckRunner | None
) -> Usable:
    """Make the resolved graphs of a side current, running ``check`` when needed.

    Inputs: side; run_dir; env_dir; pairs (Pairs): the pairs the side needs; runner
        (CheckRunner | None). Outputs: Usable.
    Notes: ``check`` writes the resolved graphs also when a traced rule (G5 to G8, E3)
        gives an ERROR; they are then compared and the note says so. An ERROR of a static
        rule stops ``check`` before the trace, and the side is skipped.
    """
    reason = _stale_reason(side, run_dir, env_dir, pairs)
    if reason is None:
        return Usable(None, None)
    if runner is None:
        return Usable(f"{reason}; run 'check {side.path.name}' first", None)
    print(f"diff: {reason}; running check {side.path.name}")
    code = runner.check(side.path)
    after = _stale_reason(side, run_dir, env_dir, pairs)
    error = f"'check {side.path.name}' found an ERROR (see runs/{side.name}/validation.md)"
    if after is not None:
        return Usable(f"{after}, and {error}" if code != 0 else after, None)
    return Usable(
        None, f"{error}; its resolved graphs were written and are compared." if code else None
    )


def _resolved_sections(
    a: GraphSide,
    b: GraphSide,
    out_root: Path,
    env_dir: Path,
    cases: CaseFile | None,
    runner: CheckRunner | None,
) -> list[Section]:
    """Section "Resolved graphs" and one section per (environment, pose) of both sides.

    Inputs: a, b (GraphSide); out_root (``runs/``); env_dir; cases (CaseFile | None);
        runner (CheckRunner | None). Outputs: list[Section].
    """
    notes = tolerance_lines(TOLERANCES)
    pairs_a, pairs_b = expected_pairs(a, env_dir, cases), expected_pairs(b, env_dir, cases)
    states = [
        _usable(a, out_root / a.name, env_dir, pairs_a, runner),
        _usable(b, out_root / b.name, env_dir, pairs_b, runner),
    ]
    extra = [u.note for u in states if u.note]
    reasons = [u.reason for u in states if u.reason]
    if reasons:
        skipped = ["Skipped: " + "; ".join(reasons) + "."]
        return [Section("Resolved graphs", tuple(skipped + extra + notes), ())]
    both = [k for k in pairs_a if k in pairs_b]
    only = [f"{e} / {p} only in a" for e, p in pairs_a if (e, p) not in pairs_b]
    only += [f"{e} / {p} only in b" for e, p in pairs_b if (e, p) not in pairs_a]
    compared = ", ".join(f"{e} / {p}" for e, p in both) or "none"
    head = [f"Compared (environment / pose): {compared}."]
    head += [f"Not compared: {', '.join(only)}."] if only else []
    out = [Section("Resolved graphs", tuple(head + extra + notes), ())]
    for key in both:
        res_a = _read_json(_resolved_file(out_root / a.name, key))
        res_b = _read_json(_resolved_file(out_root / b.name, key))
        note = numerics_note(res_a, res_b)
        title = f"Resolved graph {key[0]} / {key[1]}"
        out.append(Section(title, (note,) if note else (), compare_resolved(res_a, res_b)))
    return out


def _run_info(run_dir: Path, side: GraphSide, cases_name: str) -> str:
    """Description of a run folder from its ``run.json``.

    Inputs: run_dir (Path); side (GraphSide); cases_name (str). Outputs: str.
    Notes: reads ``graph.sha256`` as ``run`` writes it; a missing ``run.json`` or key
    gives no version remark.
    """
    data = as_obj(_read_json(run_dir / "run.json"))
    text = f"runs/{side.name}/{cases_name}"
    sha = as_str(as_obj(data.get("graph")).get("sha256"))
    if sha is not None and sha != side.sha256:
        text += f", made from an earlier version of {side.path.name}"
    return text


def _summary_section(a: GraphSide, b: GraphSide, out_root: Path, cases: CaseFile) -> Section:
    """Section "Results": the summaries of both runs of the case file (module docstring).

    Inputs: a, b (GraphSide); out_root (Path): ``runs/``; cases (CaseFile).
    Outputs: Section.
    """
    title = "Results"
    dir_a, dir_b = out_root / a.name / cases.name, out_root / b.name / cases.name
    missing = [
        f"runs/{s.name}/{cases.name}/summary.csv is missing; call "
        f"'run {s.path.name} {cases.source.name}' for it."
        for s, d in ((a, dir_a), (b, dir_b))
        if not summary_path(d).is_file()
    ]
    if missing:
        return Section(title, ("Not compared.", *missing), ())
    notes = (
        f"a: {_run_info(dir_a, a, cases.name)}.",
        f"b: {_run_info(dir_b, b, cases.name)}.",
        "Rows are matched by (environment, case, flux set, node); a group is "
        "`environment / case / flux set`, an item is a node.",
        f"Rule: a temperature or margin is reported when it moved by {SUMMARY_FLOOR_K} K "
        "or more; values in deg C (temperatures) and K (margins, differences). "
        "settle_orbit and settle_time_h are reported whenever they differ.",
    )
    groups = compare_summaries(read_summary(summary_path(dir_a)), read_summary(summary_path(dir_b)))
    return Section(title, notes, groups)


def diff_report(
    a: GraphSide,
    b: GraphSide,
    out_root: Path,
    env_dir: Path,
    cases: CaseFile | None,
    runner: CheckRunner | None,
) -> str:
    """The whole report as Markdown.

    Inputs: a, b (GraphSide): parent and child graph; out_root (Path): ``runs/``; env_dir
        (Path): ``environments/``; cases (CaseFile | None): the case file, None without
        ``CASES`` (then there is no results section); runner (CheckRunner | None):
        refreshes missing or stale resolved graphs, None to skip them instead.
    Outputs: str.
    """
    header = [
        f"a: `{a.path.name}` (graph `{a.name}`, sha256 `{a.sha256}`)",
        f"b: `{b.path.name}` (graph `{b.name}`, sha256 `{b.sha256}`)",
        "Values are written `a -> b`; differences are b - a.",
    ]
    if cases is not None:
        header.append(f"Cases: `{cases.source.name}` (`{cases.name}`)")
    rec_note = "Values as written in the files; the unit is in the key."
    sections = [Section("Records", (rec_note,), compare_records(a.data, b.data))]
    sections += _resolved_sections(a, b, out_root, env_dir, cases, runner)
    if cases is not None:
        sections.append(_summary_section(a, b, out_root, cases))
    return render_report(f"diff {a.name} -> {b.name}", header, sections)


def report_path(out_root: Path, a: GraphSide, b: GraphSide) -> Path:
    """``runs/<b>/diff_against_<a>.md``. Inputs: out_root; a; b. Outputs: Path."""
    return out_root / b.name / f"diff_against_{a.name}.md"


def _load_case_file(path: Path) -> CaseFile:
    """Load the case file of ``CASES``.

    Inputs: path (Path). Outputs: CaseFile.
    Notes: raises ValueError with the first ERROR finding when it does not load.
    """
    loaded = load_cases(path)
    if loaded.value is not None:
        return loaded.value
    errors = [f for f in loaded.findings if f.severity is Severity.ERROR]
    cause = f"{errors[0].obj}: {errors[0].message}" if errors else "it did not load"
    raise ValueError(f"cannot load the case file '{path}' ({cause}); run 'check' on it.")


def cmd_diff(args: argparse.Namespace) -> int:
    """The ``diff`` command.

    Inputs: args (argparse.Namespace): ``graph_a``, ``graph_b``, ``cases`` (None when
        absent), ``config_dir`` (None for the default folder), ``workers``, ``no_cache``,
        ``study``, ``out``. Outputs: int, exit code.
    Notes: ``config_dir``, ``workers``, ``no_cache``, ``study``, ``out`` and ``cases`` go
        to ``check`` when a side is stale.
    """
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    try:
        a, b = read_side(Path(args.graph_a)), read_side(Path(args.graph_b))
        cases = _load_case_file(Path(args.cases)) if args.cases else None
    except ValueError as exc:
        print(f"diff: {exc}")
        return 1
    runner = CliCheck(
        args.cases, args.config_dir, args.workers, bool(args.no_cache), args.study, args.out
    )
    text = diff_report(a, b, out_root, TOOL_ROOT / "environments", cases, runner)
    path = report_path(out_root, a, b)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"wrote {path}")
    return 0
