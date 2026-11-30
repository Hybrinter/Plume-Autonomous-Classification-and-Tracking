"""Surface finish property bands (solar absorptance and infrared emittance).

Values come from INPUTS.md section 8A.1 and ``research/reviews/
coatings_and_passive_options_review.md`` (the review supersedes the first-pass notes).

Non-obvious points:
- Where the source gives only a range, ``nom`` is the arithmetic midpoint of the range and
  the docstring of ``_build_finishes`` says so per finish. Where the review carries its
  own nominal (clear anodize 0.40 / 0.84), that value is used instead of the midpoint.
- All emittances in the sources are normal or of unstated type. For the white and silver
  finishes the ``lo`` emittance is the review's hemispherical low case (AZ-93 0.87, silver
  Teflon 10 mil 0.80, 5 mil 0.74). For metals the hemispherical value is higher than the
  normal one, so the metal ``hi`` emittance carries that effect instead.
- Aged absorptance is the value after 6 months on the ISS exterior. Where no aging data is
  given the aged band equals the new band.
- ``specular`` and ``min_service_temp_k`` are constraint flags only; they do not enter the
  thermal balance.
- ``fixed_finish_name(a, e)`` gives a key ``"fixed:<a>:<e>"`` that ``get_finish`` resolves
  to a finish with that one value at every level and state; the study layer uses it for
  continuous absorptance-emittance maps.
"""

from collections.abc import Mapping
from types import MappingProxyType

from .types import Band, Corner, Finish, FinishState, Optical, c_to_k

TAPE_ADHESIVE_MIN_C: float = -40.0
FIXED_PREFIX: str = "fixed:"  # key prefix of a study-defined fixed absorptance / emittance


def _finish(
    name: str,
    a_new: tuple[float, float, float],
    a_aged: tuple[float, float, float],
    eps: tuple[float, float, float],
    specular: bool,
    min_service_temp_k: float | None,
    source: str,
) -> Finish:
    """Build one Finish from (lo, nom, hi) tuples.

    Inputs:
        name (str): finish key.
        a_new, a_aged, eps (tuple[float, float, float]): (lo, nom, hi) of new absorptance,
            aged absorptance and emittance, dimensionless.
        specular (bool): largely specular flag.
        min_service_temp_k (float | None): lowest rated temperature in K, or None.
        source (str): reference for the numbers.
    Outputs: Finish.
    """
    return Finish(
        name=name,
        absorptance_new=Band(*a_new),
        absorptance_aged=Band(*a_aged),
        emittance=Band(*eps),
        specular=specular,
        min_service_temp_k=min_service_temp_k,
        source=source,
    )


def _build_finishes() -> Mapping[str, Finish]:
    """Build the read-only table of every finish.

    Outputs: Mapping[str, Finish], keyed by the finish name.
    Notes (per finish; a = solar absorptance, e = infrared emittance):
        az93: a new 0.15 +/- 0.02 (vendor); aged 0.14 / 0.16 / 0.18 (review EOL for 6 months
            on ISS; the 0.23 Mir contamination value is a stress case, not carried); e 0.91,
            hi 0.93 (vendor tolerance), lo 0.87 (hemispherical low case).
        silver_teflon_10mil: a new 0.07 / 0.09 / 0.10; aged 0.08 / 0.10 / 0.11 (INPUTS "up
            to 0.11", nom midpoint of 0.09 and 0.11); e 0.85, hi 0.88, lo 0.80. Specular;
            adhesive rated to -40 C.
        silver_teflon_5mil: a new 0.07 / 0.08 / 0.09; aged 0.07 / 0.09 / 0.10 (INPUTS "up to
            0.10", nom midpoint of 0.08 and 0.10); e 0.78, hi 0.81, lo 0.74. Specular;
            adhesive rated to -40 C.
        clear_anodize: a new 0.27 / 0.40 / 0.70 (review nominal; review-corrected high);
            aged adds the early darkening +0.01 / +0.035 / +0.06, giving 0.28 / 0.435 /
            0.76; e 0.67 / 0.84 / 0.88 (review nominal). Not midpoints: the range ends
            come from single table samples, while flight hardware is 0.43 to 0.49 and
            0.83 to 0.87. The hot corner (0.76 / 0.67) pairs extremes of different
            samples and is conservative. Must be specified in procurement.
        black_anodize: a 0.70 nominal (6061 flight value), range 0.70 to 0.90; no aging
            seen on 6061 (MISSE-7B 0.71 -> 0.70), aged = new; e 0.82 to 0.89, nom midpoint
            0.855.
        polished_al: a 0.14 (buffed 0.16 as hi); e 0.03, hi 0.04 (hemispherical exceeds
            normal for metals). Specular. No aging data, aged = new.
        chromate: a 0.24 to 0.50, nom midpoint 0.37; aged adds +0.01 / +0.04 / +0.07
            (MISSE-3 on 2219); e 0.04 to 0.14, nom midpoint 0.09.
        vda_tape: a 0.08 to 0.20, nom midpoint 0.14; e 0.02 to 0.04, nom 0.03. Specular. No
            aging data, aged = new. No adhesive rating in the inputs.
        electroless_nickel: a 0.39 to 0.42, nom midpoint 0.405; e 0.07 to 0.09, nom 0.08;
            flight data show no change, aged = new.
        bare_copper: a new 0.30 to 0.32, nom 0.31; aged lo 0.30, hi 0.55 (tarnished), nom
            midpoint 0.43 of 0.31 and 0.55; e 0.02 to 0.04, nom 0.03.
        black_paint: Aeroglaze Z306, a 0.95 (vendor), hi 0.96 (Kauder); e 0.90, hi 0.91
            (Kauder). No aging data, aged = new.
    """
    tape_min_k = c_to_k(TAPE_ADHESIVE_MIN_C)
    src_8a1 = "INPUTS.md 8A.1"
    src_rev = "INPUTS.md 8A.1; coatings_and_passive_options_review.md"
    items = (
        _finish(
            "az93",
            (0.13, 0.15, 0.17),
            (0.14, 0.16, 0.18),
            (0.87, 0.91, 0.93),
            False,
            None,
            src_rev + " 1.2, 1.4, 2",
        ),
        _finish(
            "silver_teflon_10mil",
            (0.07, 0.09, 0.10),
            (0.08, 0.10, 0.11),
            (0.80, 0.85, 0.88),
            True,
            tape_min_k,
            src_rev + " 1.2, 1.4, 5",
        ),
        _finish(
            "silver_teflon_5mil",
            (0.07, 0.08, 0.09),
            (0.07, 0.09, 0.10),
            (0.74, 0.78, 0.81),
            True,
            tape_min_k,
            src_rev + " 1.2, 1.4, 5",
        ),
        _finish(
            "clear_anodize",
            (0.27, 0.40, 0.70),
            (0.28, 0.435, 0.76),
            (0.67, 0.84, 0.88),
            False,
            None,
            src_rev + " 1.2, 1.3 item 1, 2 (nominal 0.40 / 0.84)",
        ),
        _finish(
            "black_anodize",
            (0.70, 0.70, 0.90),
            (0.70, 0.70, 0.90),
            (0.82, 0.855, 0.89),
            False,
            None,
            src_rev + " 1.3 item 2",
        ),
        _finish(
            "polished_al",
            (0.14, 0.14, 0.16),
            (0.14, 0.14, 0.16),
            (0.03, 0.03, 0.04),
            True,
            None,
            src_rev + " 1.2, 1.4",
        ),
        _finish(
            "chromate",
            (0.24, 0.37, 0.50),
            (0.25, 0.41, 0.57),
            (0.04, 0.09, 0.14),
            False,
            None,
            src_rev + " 1.2",
        ),
        _finish(
            "vda_tape",
            (0.08, 0.14, 0.20),
            (0.08, 0.14, 0.20),
            (0.02, 0.03, 0.04),
            True,
            None,
            src_8a1,
        ),
        _finish(
            "electroless_nickel",
            (0.39, 0.405, 0.42),
            (0.39, 0.405, 0.42),
            (0.07, 0.08, 0.09),
            False,
            None,
            src_rev + " 1.2",
        ),
        _finish(
            "bare_copper",
            (0.30, 0.31, 0.32),
            (0.30, 0.43, 0.55),
            (0.02, 0.03, 0.04),
            False,
            None,
            src_8a1,
        ),
        _finish(
            "black_paint",
            (0.95, 0.95, 0.96),
            (0.95, 0.95, 0.96),
            (0.90, 0.90, 0.91),
            False,
            None,
            "INPUTS.md 8.3 (Aeroglaze Z306); coatings_and_passive_options_review.md 1.2",
        ),
    )
    return MappingProxyType({f.name: f for f in items})


FINISHES: Mapping[str, Finish] = _build_finishes()


def fixed_finish_name(absorptance: float, emittance: float) -> str:
    """Return the finish key of a surface with one fixed absorptance and emittance.

    Inputs: absorptance (float), solar, 0 to 1; emittance (float), infrared, 0 to 1.
    Outputs: str, ``"fixed:<a>:<e>"``, accepted by ``get_finish`` like a table key.
    Notes: used by the study layer for continuous absorptance-emittance maps. The finish
    has the same value at every corner level and finish state. Raises ValueError for a
    value outside [0, 1].
    """
    for value in (absorptance, emittance):
        if not 0.0 <= value <= 1.0:
            raise ValueError("fixed absorptance and emittance must be between 0 and 1")
    return f"{FIXED_PREFIX}{absorptance:.6g}:{emittance:.6g}"


def _fixed_finish(name: str) -> Finish:
    """Build the Finish of a ``fixed:<a>:<e>`` key.

    Inputs: name (str), a key made by ``fixed_finish_name``.
    Outputs: Finish with zero-width bands, not specular, no service-temperature rating.
    Notes: raises KeyError for a malformed key or a value outside [0, 1].
    """
    parts = name[len(FIXED_PREFIX) :].split(":")
    try:
        a, e = (float(p) for p in parts)
    except ValueError:
        raise KeyError(f"malformed fixed finish key {name!r}") from None
    if not (0.0 <= a <= 1.0 and 0.0 <= e <= 1.0):
        raise KeyError(f"fixed finish values out of range in {name!r}")
    return Finish(
        name=name,
        absorptance_new=Band(a, a, a),
        absorptance_aged=Band(a, a, a),
        emittance=Band(e, e, e),
        specular=False,
        min_service_temp_k=None,
        source="study override (fixed absorptance and emittance)",
    )


def get_finish(name: str) -> Finish:
    """Return a finish by key.

    Inputs: name (str), a key of FINISHES (for example "az93") or a fixed key from
        ``fixed_finish_name``.
    Outputs: Finish. Raises KeyError naming the valid keys if the name is unknown.
    """
    if name.startswith(FIXED_PREFIX):
        return _fixed_finish(name)
    try:
        return FINISHES[name]
    except KeyError:
        valid = ", ".join(sorted(FINISHES))
        raise KeyError(f"unknown finish {name!r}; valid: {valid}") from None


def optical(finish: Finish, state: FinishState, corner: Corner) -> Optical:
    """Resolve one absorptance / emittance pair for a finish.

    Inputs: finish (Finish); state (FinishState), NEW or AGED; corner (Corner).
    Outputs: Optical with the absorptance from the new or aged band at
        ``corner.absorptance`` and the emittance at ``corner.emittance``.
    Notes: the predefined COLD corner gives low absorptance and high emittance; HOT the
    reverse.
    """
    band = finish.absorptance_new if state is FinishState.NEW else finish.absorptance_aged
    return Optical(
        absorptance=band.pick(corner.absorptance),
        emittance=finish.emittance.pick(corner.emittance),
    )
