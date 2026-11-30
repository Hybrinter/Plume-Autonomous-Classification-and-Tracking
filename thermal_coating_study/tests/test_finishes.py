"""Tests for tcs.finishes: band ordering, flags and corner resolution."""

import pytest
from tcs.finishes import FINISHES, get_finish, optical
from tcs.types import CORNER_COLD, CORNER_HOT, CORNER_NOMINAL, Band, FinishState, Optical

EXPECTED_KEYS = {
    "az93",
    "silver_teflon_10mil",
    "silver_teflon_5mil",
    "clear_anodize",
    "black_anodize",
    "polished_al",
    "chromate",
    "vda_tape",
    "electroless_nickel",
    "bare_copper",
    "black_paint",
}


def test_finish_keys() -> None:
    """All required finishes are present under their keys."""
    assert set(FINISHES) == EXPECTED_KEYS
    for key, finish in FINISHES.items():
        assert finish.name == key
        assert finish.source


def test_bands_ordered_and_bounded() -> None:
    """Every band is ordered lo <= nom <= hi and lies in [0, 1]."""
    for finish in FINISHES.values():
        bands: tuple[Band, ...] = (
            finish.absorptance_new,
            finish.absorptance_aged,
            finish.emittance,
        )
        for band in bands:
            assert 0.0 <= band.lo <= band.nom <= band.hi <= 1.0, finish.name


def test_flags() -> None:
    """Specular and adhesive-temperature flags are set where required."""
    specular = {k for k, f in FINISHES.items() if f.specular}
    assert specular == {"silver_teflon_10mil", "silver_teflon_5mil", "polished_al", "vda_tape"}
    for key in ("silver_teflon_10mil", "silver_teflon_5mil"):
        temp = FINISHES[key].min_service_temp_k
        assert temp is not None
        assert temp == pytest.approx(233.15)


def test_black_paint_values() -> None:
    """Black paint nominal is Aeroglaze Z306 0.95 / 0.90."""
    paint = get_finish("black_paint")
    assert optical(paint, FinishState.NEW, CORNER_NOMINAL) == Optical(0.95, 0.90)


def test_clear_anodize_reviewed_nominal() -> None:
    """Clear anodize nominal is the reviewed 0.40 / 0.84; band ends are unchanged."""
    ca = get_finish("clear_anodize")
    assert optical(ca, FinishState.NEW, CORNER_NOMINAL) == Optical(0.40, 0.84)
    assert optical(ca, FinishState.AGED, CORNER_NOMINAL) == Optical(0.435, 0.84)
    assert optical(ca, FinishState.NEW, CORNER_COLD) == Optical(0.27, 0.88)
    assert optical(ca, FinishState.AGED, CORNER_HOT) == Optical(0.76, 0.67)


def test_get_finish_unknown() -> None:
    """An unknown name raises KeyError."""
    with pytest.raises(KeyError):
        get_finish("unobtainium")


def test_optical_az93_corners() -> None:
    """AZ-93 resolves to the expected values at each corner and state."""
    az93 = get_finish("az93")
    expected = {
        (FinishState.NEW, CORNER_COLD.name): (0.13, 0.93),
        (FinishState.NEW, CORNER_NOMINAL.name): (0.15, 0.91),
        (FinishState.NEW, CORNER_HOT.name): (0.17, 0.87),
        (FinishState.AGED, CORNER_COLD.name): (0.14, 0.93),
        (FinishState.AGED, CORNER_NOMINAL.name): (0.16, 0.91),
        (FinishState.AGED, CORNER_HOT.name): (0.18, 0.87),
    }
    for state in FinishState:
        for corner in (CORNER_COLD, CORNER_NOMINAL, CORNER_HOT):
            a, e = expected[(state, corner.name)]
            assert optical(az93, state, corner) == Optical(a, e)
