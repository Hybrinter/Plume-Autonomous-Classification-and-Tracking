"""Command line of the thermal tool: ``check``, ``run``, ``plot``, ``heatflow``, ``diff``,
``fmt`` (spec 5.13). A thin dispatcher:

    - ``check``: ``check_cmd.cmd_check`` (the check steps ``check_inputs``,
      ``check_geometry`` and ``write_check_report`` live there too; ``run`` and
      ``heatflow`` reuse them);
    - ``run``: ``cases.run_cmd.cmd_run``;
    - ``plot RUN_DIR [--all-nodes]``: ``report.plot.draw_run`` (here);
    - ``heatflow``: ``cases.heatflow_cmd.cmd_heatflow`` (one point, one page, one flow
      table, one state file; ``--coating`` may be left out for every coating);
    - ``diff``: ``resolve.diff_cmd.cmd_diff`` (report ``runs/<b>/diff_against_<a>.md``);
    - ``fmt FILE... [--check]``: canonical layout (here); ``--check`` only reports and
      gives exit code 1 if a file is not canonical.

Non-obvious behaviour:
    - ``run``, ``heatflow`` and ``diff`` are imported when used: they import
      ``check_cmd`` (``diff`` inside a function), and the lazy import keeps ``check`` and
      ``fmt`` fast to start.
    - The names of ``check_cmd`` that older callers took from here (``TOOL_ROOT``,
      ``file_sha256``, ``env_paths``, ``write_text``, ``cmd_check``, ...) are re-exported.

Functions: build_parser, cmd_plot, cmd_fmt, main.

Satisfies: spec 5.13 (every command and its options).
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from .check_cmd import (
    CHECK_TOL,
    TOOL_ROOT,
    CheckRun,
    CheckState,
    InputsHook,
    check_geometry,
    check_inputs,
    cmd_check,
    env_paths,
    file_sha256,
    write_check_report,
    write_text,
    write_view_html,
)
from .inputs.fmt import format_file
from .report.plot import draw_run

__all__ = [
    "CHECK_TOL",
    "TOOL_ROOT",
    "CheckRun",
    "CheckState",
    "InputsHook",
    "build_parser",
    "check_geometry",
    "check_inputs",
    "cmd_check",
    "cmd_fmt",
    "cmd_plot",
    "env_paths",
    "file_sha256",
    "main",
    "write_check_report",
    "write_text",
    "write_view_html",
]


def _common(parser: argparse.ArgumentParser) -> None:
    """Options shared by the solving commands. Inputs: parser. Outputs: None."""
    parser.add_argument("--study", help="study file (default: study.json of the tool folder)")
    parser.add_argument("--out", help="output folder (default: runs/ of the tool folder)")
    parser.add_argument("--workers", type=int, help="worker processes (default: the CPUs)")
    parser.add_argument("--no-cache", action="store_true", help="do not use the geometry cache")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with every command. Outputs: argparse.ArgumentParser."""
    parser = argparse.ArgumentParser(prog="thermal.py", description="Thermal tool (spec 5.13).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="load, validate, trace (cached) and resolve")
    p.add_argument("graph")
    p.add_argument("--env", help="environments, comma separated (default: all)")
    _common(p)
    p = sub.add_parser("run", help="check, then solve the cases and write the run folder")
    p.add_argument("graph")
    p.add_argument("--env")
    p.add_argument("--life", help="bol, eol or both (default)")
    p.add_argument("--only", help="cases, comma separated")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--steady", action="store_true")
    _common(p)
    p = sub.add_parser("plot", help="redraw the charts of a run from its tables")
    p.add_argument("run_dir")
    p.add_argument("--all-nodes", action="store_true")
    p = sub.add_parser("heatflow", help="solve one point and write its heat-flow map")
    p.add_argument("graph")
    p.add_argument("--env", required=True, help="one environment")
    p.add_argument("--life", required=True, help="bol or eol")
    p.add_argument("--case", required=True, help="a steady_sweep or cyclic_sweep case")
    p.add_argument("--beta", type=float, required=True, help="beta angle, deg")
    p.add_argument("--coating", help="one coating (default: every coating of the study)")
    p.add_argument("--duty", type=float, help="duty 0..1 (needed when the case sweeps duty)")
    p.add_argument("--attitude", type=int, help="orientation 0..23 (free environments)")
    _common(p)
    p = sub.add_parser("diff", help="what changed between two graphs")
    p.add_argument("graph_a")
    p.add_argument("graph_b")
    _common(p)
    p = sub.add_parser("fmt", help="rewrite files in canonical layout")
    p.add_argument("files", nargs="+")
    p.add_argument("--check", action="store_true", help="only report")
    return parser


def cmd_plot(args: argparse.Namespace) -> int:
    """The ``plot`` command: redraw the charts of a run folder from its tables.

    Inputs: args (parsed). Outputs: int, exit code (1 when the folder cannot be read).
    """
    start = time.perf_counter()
    run_dir = Path(args.run_dir)
    try:
        written = draw_run(run_dir, args.all_nodes)
    except (OSError, ValueError) as exc:
        print(f"plot {run_dir}: {exc}")
        return 1
    print(f"plot {run_dir}: {len(written)} charts, {time.perf_counter() - start:.1f} s")
    return 0


def cmd_fmt(args: argparse.Namespace) -> int:
    """The ``fmt`` command. Inputs: args (parsed). Outputs: int, exit code."""
    code = 0
    for name in args.files:
        path = Path(name)
        try:
            canonical = format_file(path, args.check)
        except (OSError, ValueError) as exc:
            print(f"{name}: cannot format ({exc})")
            code = 1
            continue
        if canonical:
            print(f"{name}: canonical")
        elif args.check:
            print(f"{name}: not canonical; run 'fmt' on it")
            code = 1
        else:
            print(f"{name}: rewritten")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Inputs: argv (Sequence[str] | None): arguments without the program
    name; None reads ``sys.argv``. Outputs: int, exit code.
    Notes: ``run``, ``heatflow`` and ``diff`` are imported when used (module notes).
    """
    args = build_parser().parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    elif args.command == "fmt":
        return cmd_fmt(args)
    elif args.command == "run":
        from .cases.run_cmd import cmd_run

        return cmd_run(args)
    elif args.command == "plot":
        return cmd_plot(args)
    elif args.command == "heatflow":
        from .cases.heatflow_cmd import cmd_heatflow

        return cmd_heatflow(args)
    elif args.command == "diff":
        from .resolve.diff_cmd import cmd_diff

        return cmd_diff(args)
    print(f"unknown command {args.command}")
    return 2
