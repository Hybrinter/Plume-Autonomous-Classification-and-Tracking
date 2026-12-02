"""Command line of the thermal tool: ``check``, ``run``, ``plot``, ``heatflow``, ``diff``,
``fmt``. A thin dispatcher:

    - ``check GRAPH [--cases FILE] [--env a,b] [--config-dir DIR] [--study FILE]
      [--out DIR] [--workers N] [--no-cache]``: ``check_cmd.cmd_check``;
    - ``run GRAPH CASES [--config-dir DIR] [--workers N] [--no-cache] [--study FILE]
      [--out DIR] [--no-charts]``: ``cases.run_cmd.cmd_run``; ``--no-charts`` is an
      option of ``run`` only (``plot`` draws the charts later);
    - ``plot RUN_DIR [--all-nodes]``: ``report.plot.draw_run``;
    - ``heatflow GRAPH CASES --case ID [--flux SET] [--config-dir DIR] [--workers N]
      [--no-cache] [--study FILE] [--out DIR]``: ``cases.heatflow_cmd.cmd_heatflow``;
    - ``diff GRAPH_A GRAPH_B [CASES] [--config-dir DIR] [--workers N] [--no-cache]
      [--study FILE] [--out DIR]``: ``resolve.diff_cmd.cmd_diff``;
    - ``fmt FILE... [--check]``: canonical layout (``inputs.fmt``); ``--check`` only
      reports and gives exit code 1 if a file is not canonical.

Non-obvious behaviour:
    - Every command handler is imported inside the branch that runs it. A command whose
      modules fail to import does not stop the parser or the other commands.
    - ``--workers`` has one meaning in ``check``, ``run``, ``heatflow`` and ``diff``: the
      number of trace threads (``run`` and ``heatflow`` also take it as the size of the
      solve pool). Its default is ``default_workers``: the environment variable
      ``TCS_WORKERS`` when it holds an integer of at least 1 (any other value is
      ignored), else half the logical processors, at least 1. ``workers_of`` applies the
      default and clamps a given value to at least 1.

Functions: default_workers, workers_of, build_parser, cmd_plot, cmd_fmt, main.

Satisfies: spec 5.2 (``check``), 5.3 (``run``), 5.4 (``heatflow``), 5.5 (``plot``), 5.6
(``diff``), 5.7 (``fmt``).
"""

import argparse
import os
import time
from collections.abc import Sequence
from pathlib import Path

WORKERS_VARIABLE: str = "TCS_WORKERS"
"""Environment variable with the default number of workers (a positive integer)."""

_TRACE_WORKERS = "trace threads (default: TCS_WORKERS, else half the logical processors)"
_RUN_WORKERS = (
    "trace threads and solve processes (default: TCS_WORKERS, else half the logical processors)"
)


def default_workers() -> int:
    """Default of ``--workers`` (module notes).

    Inputs: none (reads ``TCS_WORKERS`` and ``os.cpu_count()``).
    Outputs: int, at least 1.
    Notes: a ``TCS_WORKERS`` that is not an integer, or is below 1, is ignored; an
    unknown processor count counts as 1.
    """
    text = os.environ.get(WORKERS_VARIABLE)
    if text is not None:
        try:
            value = int(text.strip())
        except ValueError:
            value = 0
        if value >= 1:
            return value
    return max(1, (os.cpu_count() or 1) // 2)


def workers_of(value: int | None) -> int:
    """The number of workers of a command from its ``--workers`` value.

    Inputs: value (int | None): ``--workers``; None for the default.
    Outputs: int, ``default_workers()`` for None, else ``max(1, value)``.
    """
    return default_workers() if value is None else max(1, value)


def _common(parser: argparse.ArgumentParser, workers_help: str) -> None:
    """Options shared by the solving commands.

    Inputs: parser (argparse.ArgumentParser); workers_help (str): the help text of
    ``--workers`` for this command. Outputs: None.
    Notes: ``--workers`` is the number of trace threads in every command (module notes).
    """
    parser.add_argument("--study", help="study file (default: study.json of the tool folder)")
    parser.add_argument("--out", help="output folder (default: runs/ of the tool folder)")
    parser.add_argument("--workers", type=int, help=workers_help)
    parser.add_argument("--no-cache", action="store_true", help="do not use the geometry cache")


def _config_dir(parser: argparse.ArgumentParser) -> None:
    """The ``--config-dir`` option. Inputs: parser. Outputs: None."""
    parser.add_argument(
        "--config-dir", help="configs folder (default: configs/ of the tool folder)"
    )


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with every command. Outputs: argparse.ArgumentParser."""
    parser = argparse.ArgumentParser(prog="thermal.py", description="Thermal tool.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="load, validate, trace (cached) and resolve")
    p.add_argument("graph")
    p.add_argument("--cases", help="case file: trace only the environments and poses it uses")
    p.add_argument("--env", help="environments, comma separated (default: all)")
    _config_dir(p)
    _common(p, _TRACE_WORKERS)
    p = sub.add_parser("run", help="check, trace, solve the cases and write the run folder")
    p.add_argument("graph")
    p.add_argument("cases", help="case file")
    _config_dir(p)
    _common(p, _RUN_WORKERS)
    p.add_argument(
        "--no-charts", action="store_true", help="write no chart ('plot' draws them later)"
    )
    p = sub.add_parser("plot", help="redraw the charts of a run from its tables")
    p.add_argument("run_dir", help="runs/<graph>/<cases>")
    p.add_argument("--all-nodes", action="store_true", help="a panel for every node")
    p = sub.add_parser("heatflow", help="solve one case and write its heat-flow page")
    p.add_argument("graph")
    p.add_argument("cases", help="case file")
    p.add_argument("--case", required=True, help="a case id of the case file")
    p.add_argument("--flux", help="one flux set of a bound case (default: every one)")
    _config_dir(p)
    _common(p, _RUN_WORKERS)
    p = sub.add_parser("diff", help="what changed between two graphs")
    p.add_argument("graph_a")
    p.add_argument("graph_b")
    p.add_argument("cases", nargs="?", help="case file: also compare the two summaries")
    _config_dir(p)
    _common(p, _TRACE_WORKERS)
    p = sub.add_parser("fmt", help="rewrite files in canonical layout")
    p.add_argument("files", nargs="+")
    p.add_argument("--check", action="store_true", help="only report")
    return parser


def cmd_plot(args: argparse.Namespace) -> int:
    """The ``plot`` command: redraw the charts of a run folder from its tables.

    Inputs: args (parsed). Outputs: int, exit code (1 when the folder cannot be read).
    Notes: imports the chart modules only when called.
    """
    from .report.plot import draw_run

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
    from .inputs.fmt import format_file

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
    Notes: each handler is imported in its branch (module notes).
    """
    args = build_parser().parse_args(argv)
    if args.command == "check":
        from .check_cmd import cmd_check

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
