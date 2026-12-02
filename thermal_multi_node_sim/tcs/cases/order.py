"""Order in which the cases of a case file are solved (spec 3.3, "Order and failures").

Non-obvious behaviour:
    - Level 0 holds every bound and every ``orbit`` case. Each later level holds the
      transients whose references (``references``: ``end_of`` and
      ``until_settled.reference``) are all in earlier levels. A transient without
      references is in level 1. Inside a level the cases keep their file order, so the
      cases of one level can be solved in parallel.
    - A missing reference, a repeated id or a cycle raises ValueError. Validation reports
      them first (rule S4); this is a guard.
    - ``like`` is not a reference: it is applied when the file is read.

Functions: solve_levels, dependents.

Satisfies: spec 3.3 (order of cases).
"""

from collections.abc import Sequence

from ..inputs.case_schema import CaseDef, CaseKind, references


def _check_ids(cases: Sequence[CaseDef]) -> set[str]:
    """Ids of the cases; every id once and every reference known.

    Inputs: cases (Sequence[CaseDef]). Outputs: set[str].
    Notes: raises ValueError for a repeated id or a reference to no case.
    """
    ids: set[str] = set()
    for case in cases:
        if case.id in ids:
            raise ValueError(f"case id '{case.id}' is used twice")
        ids.add(case.id)
    for case in cases:
        for ref in references(case):
            if ref not in ids:
                raise ValueError(f"case '{case.id}' refers to '{ref}', which is no case")
    return ids


def solve_levels(cases: Sequence[CaseDef]) -> tuple[tuple[str, ...], ...]:
    """Levels of case ids (see module notes).

    Inputs: cases (Sequence[CaseDef]): resolved cases in file order.
    Outputs: tuple[tuple[str, ...], ...]: level 0 first; an empty file gives ().
    Notes: raises ValueError for a missing reference, a repeated id or a cycle.
    """
    _check_ids(cases)
    first = tuple(c.id for c in cases if c.kind is not CaseKind.TRANSIENT)
    levels: list[tuple[str, ...]] = [first] if first else []
    done = set(first)
    left = [c for c in cases if c.kind is CaseKind.TRANSIENT]
    while left:
        ready = tuple(c.id for c in left if all(r in done for r in references(c)))
        if not ready:
            names = ", ".join(f"'{c.id}'" for c in left)
            raise ValueError(f"the references of cases {names} form a cycle")
        levels.append(ready)
        done.update(ready)
        left = [c for c in left if c.id not in done]
    return tuple(levels)


def dependents(cases: Sequence[CaseDef], case_id: str) -> tuple[str, ...]:
    """Every case that depends on one case, directly or through other cases.

    Inputs: cases (Sequence[CaseDef]): resolved cases; case_id (str).
    Outputs: tuple[str, ...] in file order; the case itself is not included.
    """
    found: set[str] = set()
    grew = True
    while grew:
        grew = False
        for case in cases:
            if case.id in found or case.id == case_id:
                continue
            if any(ref == case_id or ref in found for ref in references(case)):
                found.add(case.id)
                grew = True
    return tuple(c.id for c in cases if c.id in found)
