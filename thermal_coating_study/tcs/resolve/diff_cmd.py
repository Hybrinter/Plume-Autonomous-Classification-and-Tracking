"""The ``diff`` command (spec 5.13): what changed between two graphs, in three comparisons.

1. Records of the two graph files (``diff_records``).
2. Their resolved graphs, per environment and pose present in both run folders
   (``runs/<name>/<environment>/resolved/<pose>.json``; ``diff_resolved``).
3. If both graphs have a run with ``summary.csv``: the summaries (``diff_summary``).

The report goes to the terminal and to ``runs/<b>/diff_against_<a>.md`` (``<a>``, ``<b>``:
the graph ``name``, else the file stem).

Non-obvious behaviour:
    - Missing or stale resolved graphs. A side is stale when it has no resolved graph for
      an environment file of ``environments/``, or when a resolved graph names another
      SHA-256 of the graph file or of its environment file than the files have now. The
      command then runs ``check`` for that graph (the ``check`` command itself, so its
      summary lines are printed and its files are written into ``runs/<name>/``; tables
      of an earlier run stay untouched). If ``check`` stops before the trace (an ERROR of
      a static rule), the resolved comparison is skipped and the report says why; if it
      wrote the resolved graphs but found an ERROR in a traced rule, they are compared and
      the report says that ``check`` found an ERROR (``_usable``). ``diff_report`` without
      a ``CheckRunner`` (tests) skips a stale side instead and names the cause.
    - Summaries. The run variant is chosen so that both sides match: the full run
      (``runs/<name>/``), else the steady run (``__steady``), else the quick run
      (``__quick``), the first that has ``summary.csv`` on both sides. The report names
      the folders and the ``quick`` value of each ``run.json``; when the two differ it
      says so in a separate line. A run whose ``run.json`` names another graph SHA-256
      (``graph.sha256``, as ``run`` writes it) than the file has now is reported as
      made from an earlier version of the file.
    - Exit code 0 when the report was written (differences do not change it), 1 when a
      graph file cannot be read.
    - The report has no time stamp and no absolute path (file names and hashes only).

Classes: Side, CheckRunner, CliCheck, Usable. Functions: read_side, diff_report, cmd_diff.

Satisfies: spec 5.12, 5.13 (``diff``), 5.16 step 5; notes R16, R17.
"""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..inputs.load_json import Json, parse_json
from ..report.tables import read_summary, summary_path
from .diff import Section, as_obj, as_str, render_report, tolerance_lines
from .diff_records import compare_records
from .diff_resolved import TOLERANCES, compare_resolved, numerics_note
from .diff_summary import SUMMARY_FLOOR_K, compare_summaries

TOOL_ROOT: Path = Path(__file__).resolve().parents[2]
_VARIANTS: tuple[str, ...] = ("", "__steady", "__quick")


@dataclass(slots=True, frozen=True)
class Side:
    """One graph of the comparison.

    Inputs: path (Path): the graph file; name (str): graph ``name`` (else the file stem);
        sha256 (str): of the file (R16); data (Json): the parsed file.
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
    """``CheckRunner`` that calls the ``check`` command with the options of ``diff``.

    Inputs: study (str | None); out (str | None); no_cache (bool).
    Notes: ``tcs.check_cmd`` is imported when used (it imports much of the tool).
    """

    study: str | None
    out: str | None
    no_cache: bool

    def check(self, graph_path: Path) -> int:
        """Run ``check`` on every environment. Inputs: graph_path. Outputs: int."""
        from ..check_cmd import cmd_check

        ns = argparse.Namespace(
            graph=str(graph_path), env=None, study=self.study, out=self.out,
            workers=1, no_cache=self.no_cache,
        )  # fmt: skip
        return cmd_check(ns)


def _sha256(path: Path) -> str:
    """SHA-256 of a file with ``\\r\\n`` read as ``\\n`` (R16). Outputs: str."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_side(path: Path) -> Side:
    """Read one graph file.

    Inputs: path (Path). Outputs: Side.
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
    return Side(path, name, _sha256(path), data)


def _read_json(path: Path) -> Json:
    """Parse a JSON file; None when it cannot be read. Outputs: Json."""
    try:
        return parse_json(path.read_text(encoding="utf-8"))[0]
    except OSError:
        return None


def _resolved_files(run_dir: Path) -> dict[tuple[str, str], Path]:
    """Resolved graphs of a run folder by (environment, pose), sorted. Outputs: dict."""
    found = sorted(run_dir.glob("*/resolved/*.json"))
    return {(p.parent.parent.name, p.stem): p for p in found}


def _stale_reason(side: Side, run_dir: Path, env_dir: Path) -> str | None:
    """Why the resolved graphs of a side cannot be used, or None.

    Inputs: side; run_dir (``runs/<name>``); env_dir (``environments/``).
    Outputs: str | None.
    """
    files = _resolved_files(run_dir)
    if not files:
        return f"runs/{side.name} has no resolved graphs"
    envs = {env for env, _ in files}
    for env_file in sorted(env_dir.glob("*.json")):
        if env_file.stem not in envs:
            return f"runs/{side.name} has no resolved graph for environment {env_file.stem}"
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


def _usable(side: Side, run_dir: Path, env_dir: Path, runner: CheckRunner | None) -> Usable:
    """Make the resolved graphs of a side current, running ``check`` when needed.

    Inputs: side; run_dir; env_dir; runner (CheckRunner | None). Outputs: Usable.
    Notes: ``check`` writes the resolved graphs also when a traced rule (G5 to G8, E3)
        gives an ERROR; they are then compared and the note says so. An ERROR of a static
        rule stops ``check`` before the trace, and the side is skipped.
    """
    reason = _stale_reason(side, run_dir, env_dir)
    if reason is None:
        return Usable(None, None)
    if runner is None:
        return Usable(f"{reason}; run 'check {side.path.name}' first", None)
    print(f"diff: {reason}; running check {side.path.name}")
    code = runner.check(side.path)
    after = _stale_reason(side, run_dir, env_dir)
    error = f"'check {side.path.name}' found an ERROR (see runs/{side.name}/validation.md)"
    if after is not None:
        return Usable(f"{after}, and {error}" if code != 0 else after, None)
    return Usable(
        None, f"{error}; its resolved graphs were written and are compared." if code else None
    )


def _resolved_sections(
    a: Side, b: Side, out_root: Path, env_dir: Path, runner: CheckRunner | None
) -> list[Section]:
    """Section "Resolved graphs" and one section per environment and pose in both runs.

    Inputs: a, b (Side); out_root (``runs/``); env_dir; runner. Outputs: list[Section].
    """
    notes = tolerance_lines(TOLERANCES)
    states = [_usable(s, out_root / s.name, env_dir, runner) for s in (a, b)]
    extra = [u.note for u in states if u.note]
    reasons = [u.reason for u in states if u.reason]
    if reasons:
        skipped = ["Skipped: " + "; ".join(reasons) + "."]
        return [Section("Resolved graphs", tuple(skipped + extra + notes), ())]
    files_a, files_b = _resolved_files(out_root / a.name), _resolved_files(out_root / b.name)
    both = [k for k in files_a if k in files_b]
    only = [f"{e} / {p} only in a" for e, p in files_a if (e, p) not in files_b]
    only += [f"{e} / {p} only in b" for e, p in files_b if (e, p) not in files_a]
    compared = ", ".join(f"{e} / {p}" for e, p in both) or "none"
    head = [f"Compared (environment / pose): {compared}."]
    head += [f"Not compared: {', '.join(only)}."] if only else []
    out = [Section("Resolved graphs", tuple(head + extra + notes), ())]
    for key in both:
        res_a, res_b = _read_json(files_a[key]), _read_json(files_b[key])
        note = numerics_note(res_a, res_b)
        title = f"Resolved graph {key[0]} / {key[1]}"
        out.append(Section(title, (note,) if note else (), compare_resolved(res_a, res_b)))
    return out


def _run_info(run_dir: Path, side: Side) -> str:
    """Description of a run folder from its ``run.json``.

    Inputs: run_dir (Path); side (Side). Outputs: str.
    Notes: reads ``quick`` (bool) and ``graph.sha256`` as ``run`` writes them; a missing
    ``run.json`` or key reads as "quick: no" and no version remark.
    """
    data = as_obj(_read_json(run_dir / "run.json"))
    quick = data.get("quick")
    text = f"runs/{run_dir.name} (quick: {'yes' if quick is True else 'no'})"
    sha = as_str(as_obj(data.get("graph")).get("sha256"))
    if sha is not None and sha != side.sha256:
        text += f", made from an earlier version of {side.path.name}"
    return text


def _summary_section(a: Side, b: Side, out_root: Path) -> Section:
    """Section "Summaries" (module docstring). Outputs: Section."""
    title = "Summaries"
    for suffix in _VARIANTS:
        dir_a, dir_b = out_root / f"{a.name}{suffix}", out_root / f"{b.name}{suffix}"
        if not (summary_path(dir_a).is_file() and summary_path(dir_b).is_file()):
            continue
        quick_a = as_obj(_read_json(dir_a / "run.json")).get("quick") is True
        quick_b = as_obj(_read_json(dir_b / "run.json")).get("quick") is True
        notes = [f"a: {_run_info(dir_a, a)}.", f"b: {_run_info(dir_b, b)}."]
        if quick_a != quick_b:
            notes.append(
                "One run is a quick run and the other is not: the differences include the "
                "effect of the quick settings (fewer rays, fewer grid points)."
            )
        notes.append(
            f"Rule: a temperature or margin is reported when it moved by {SUMMARY_FLOOR_K} K "
            "or more; values in deg C (temperatures) and K (margins, differences)."
        )
        groups = compare_summaries(
            read_summary(summary_path(dir_a)), read_summary(summary_path(dir_b))
        )
        return Section(title, tuple(notes), groups)
    have_a = [
        f"runs/{a.name}{s}" for s in _VARIANTS if summary_path(out_root / f"{a.name}{s}").is_file()
    ]
    have_b = [
        f"runs/{b.name}{s}" for s in _VARIANTS if summary_path(out_root / f"{b.name}{s}").is_file()
    ]
    text = (
        "Skipped: no run variant (full, __steady, __quick) has summary.csv on both sides "
        f"(a: {', '.join(have_a) or 'none'}; b: {', '.join(have_b) or 'none'})."
    )
    return Section(title, (text,), ())


def diff_report(a: Side, b: Side, out_root: Path, env_dir: Path, runner: CheckRunner | None) -> str:
    """The whole report as Markdown.

    Inputs: a, b (Side): parent and child graph; out_root (Path): ``runs/``; env_dir
        (Path): ``environments/``; runner (CheckRunner | None): refreshes missing or stale
        resolved graphs, None to skip them instead. Outputs: str.
    """
    header = [
        f"a: `{a.path.name}` (graph `{a.name}`, sha256 `{a.sha256}`)",
        f"b: `{b.path.name}` (graph `{b.name}`, sha256 `{b.sha256}`)",
        "Values are written `a -> b`; differences are b - a.",
    ]
    rec_note = "Values as written in the files; the unit is in the key (spec 5.2)."
    sections = [Section("Records", (rec_note,), compare_records(a.data, b.data))]
    sections += _resolved_sections(a, b, out_root, env_dir, runner)
    sections.append(_summary_section(a, b, out_root))
    return render_report(f"diff {a.name} -> {b.name}", header, sections)


def report_path(out_root: Path, a: Side, b: Side) -> Path:
    """``runs/<b>/diff_against_<a>.md``. Inputs: out_root; a; b. Outputs: Path."""
    return out_root / b.name / f"diff_against_{a.name}.md"


def cmd_diff(args: argparse.Namespace) -> int:
    """The ``diff`` command.

    Inputs: args (argparse.Namespace): ``graph_a``, ``graph_b``, ``study``, ``out``,
        ``no_cache`` (``workers`` is accepted and not used). Outputs: int, exit code.
    """
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    try:
        a, b = read_side(Path(args.graph_a)), read_side(Path(args.graph_b))
    except ValueError as exc:
        print(f"diff: {exc}")
        return 1
    runner = CliCheck(args.study, args.out, bool(args.no_cache))
    text = diff_report(a, b, out_root, TOOL_ROOT / "environments", runner)
    path = report_path(out_root, a, b)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"wrote {path}")
    return 0
