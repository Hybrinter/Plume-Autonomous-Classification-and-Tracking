"""Pieces of ``run.json`` (spec 5.12; notes R16, R17): the source hash of the tool, the
time stamp, the per-case entries and the merge of a partial run into an existing file.
The layout of the whole file is in ``run_cmd``.

Non-obvious behaviour:
    - ``tool_sha256`` hashes every ``tcs/**/*.py`` in sorted order with its relative path,
      ``\\r\\n`` read as ``\\n`` (R16), so a Windows checkout gives the same value.
    - A ``cases`` entry lists ``failed`` (no solution) and ``not_converged`` (an orbit
      that did not converge or a steady state without a self-consistent branch) as
      ``point/coating``, and the worst E1 imbalance of the case.
    - ``merge_run_json`` keeps the ``environments`` and ``cases`` entries of the
      environments and lives that a ``--env`` / ``--life`` run did not solve.

Functions: tool_sha256, stamp, case_entries, merge_run_json.

Satisfies: spec 5.12 ``run.json``, notes R16, R17.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from ..check_cmd import TOOL_ROOT
from ..report.tables import case_kind_word
from ..resolve.exchange import Life
from .runner import EnvRun, life_word

RUN_SCHEMA = "tcs-run/1"


def tool_sha256() -> str:
    """SHA-256 over the ``tcs`` sources (sorted paths, ``\\r\\n`` read as ``\\n``)."""
    digest = hashlib.sha256()
    tcs = TOOL_ROOT / "tcs"
    for path in sorted(tcs.rglob("*.py")):
        digest.update(path.relative_to(tcs).as_posix().encode("ascii"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def stamp() -> str:
    """Current UTC time, ISO 8601 to the second. Outputs: str."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def case_entries(er: EnvRun, lives: Sequence[Life]) -> list[dict[str, object]]:
    """``cases`` entries of ``run.json`` for one environment.

    Inputs: er (solved EnvRun); lives. Outputs: list[dict].
    """
    out: list[dict[str, object]] = []
    for life in lives:
        word = life_word(life)
        for case in er.setup.env.cases:
            state = er.cases.get((word, case.id))
            if state is None:
                continue
            failed, not_conv, worst = [], [], 0.0
            for (point, coating), sol in state.sols.items():
                if sol.error is not None or not sol.branches:
                    failed.append(f"{point}/{coating}")
                    continue
                series = sol.series
                if any(not b.converged for b in sol.branches) or (
                    series is not None and series.cycle_error_k is not None and not series.converged
                ):
                    not_conv.append(f"{point}/{coating}")
                values = [b.imbalance for b in sol.branches]
                if series is not None:
                    values.append(series.imbalance)
                worst = max(worst, *values)
            out.append({
                "environment": er.setup.env.name, "life": word, "case": case.id,
                "kind": case_kind_word(case.kind), "points": len(state.points),
                "solved": len(state.sols) - len(failed), "failed": failed,
                "not_converged": not_conv, "worst_energy_imbalance": worst,
            })  # fmt: skip
    return out


def merge_run_json(path: Path, data: dict[str, object], partial: bool) -> dict[str, object]:
    """``run.json`` of a partial run: keep the other environments' entries.

    Inputs: path (Path): the existing ``run.json``; data (new content); partial (bool).
    Outputs: dict: ``data`` unchanged for a full run or when no file can be read.
    """
    if not partial or not path.is_file():
        return data
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return data
    if not isinstance(old, dict):
        return data
    envs = dict(old.get("environments", {}))
    envs.update(data["environments"])  # type: ignore[call-overload]
    new_cases = data["cases"]
    assert isinstance(new_cases, list)
    done = {(c["environment"], c["life"]) for c in new_cases}
    kept = [c for c in old.get("cases", []) if (c.get("environment"), c.get("life")) not in done]
    return {**data, "environments": envs, "cases": kept + new_cases}
