"""Space-rated thermal control coating optical properties.

Each coating carries a beginning-of-life (BOL) and an end-of-life (EOL)
solar absorptance. The hot case uses EOL absorptance (UV darkening and
contamination raise it); the cold case uses BOL absorptance. Infrared
emittance is held constant over life; MISSE measured no meaningful
emittance change for the silicate whites.

Values tagged ``MISSE`` come from NASA/MSFC MISSE flight data on ISS
(Finckenor and Pippin). Values tagged ``handbook`` are typical published
values not checked against a primary test report in this study. Replace a
handbook value with a vendor certificate of conformance when one exists.

Contains:
  - Coating: one surface finish (alpha BOL/EOL, epsilon, provenance).
  - Named coating constants and ALL_COATINGS.
  - coating_by_key: look up a coating by its key.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Coating:
    """One thermal control surface finish.

    Attributes:
        key: Short identifier used on the command line and in reports.
        name: Human-readable name.
        alpha_bol: Solar absorptance at beginning of life, dimensionless.
        alpha_eol: Solar absorptance at end of life, dimensionless.
        epsilon: Hemispherical infrared emittance, dimensionless.
        source: ``MISSE`` (ISS flight data) or ``handbook`` (typical value).

    Notes:
        alpha_eol includes a contamination allowance; it is not a pure
        material-aging number.
    """

    key: str
    name: str
    alpha_bol: float
    alpha_eol: float
    epsilon: float
    source: str

    def alpha(self, end_of_life: bool) -> float:
        """Return the solar absorptance for the requested life point.

        Args:
            end_of_life: True for EOL (hot case), False for BOL (cold case).

        Returns:
            Solar absorptance, dimensionless.
        """
        return self.alpha_eol if end_of_life else self.alpha_bol


AZ93 = Coating("az93", "AZ-93 white (ZnO / K-silicate)", 0.15, 0.20, 0.91, "MISSE")
Z93P = Coating("z93p", "Z-93P white (ZnO / K-silicate)", 0.14, 0.19, 0.92, "MISSE")
AZWLA2 = Coating("azwla2", "AZW/LA-II white", 0.10, 0.15, 0.91, "handbook")
S13GP = Coating("s13gp", "S13GP/LO-1 silicone white", 0.20, 0.30, 0.89, "handbook")
DEFT_WHITE = Coating("deft", "Deft 03-W-127A white polyurethane", 0.25, 0.30, 0.90, "MISSE")
A276 = Coating("a276", "A-276 white polyurethane", 0.23, 0.45, 0.88, "MISSE")
OSR_AG_FEP = Coating("osr", "Silver Teflon OSR, 5 mil", 0.08, 0.15, 0.78, "handbook")
Z306 = Coating("z306", "Aeroglaze Z306 black", 0.95, 0.95, 0.90, "handbook")
BLACK_ANODIZE = Coating("blk_anod", "Black anodize", 0.88, 0.88, 0.85, "handbook")
CLEAR_ANODIZE = Coating("clr_anod", "Clear sulfuric anodize", 0.40, 0.45, 0.75, "handbook")
ALODINE = Coating("alodine", "Alodine 1200 on aluminum", 0.30, 0.35, 0.10, "handbook")
VDA = Coating("vda", "Vapor-deposited aluminum", 0.12, 0.14, 0.04, "handbook")
GOLD = Coating("gold", "Gold, vapor-deposited", 0.25, 0.27, 0.03, "handbook")
BETA_CLOTH = Coating("beta", "Beta cloth (MLI outer layer)", 0.32, 0.45, 0.86, "handbook")

ALL_COATINGS: tuple[Coating, ...] = (
    AZ93,
    Z93P,
    AZWLA2,
    S13GP,
    DEFT_WHITE,
    A276,
    OSR_AG_FEP,
    Z306,
    BLACK_ANODIZE,
    CLEAR_ANODIZE,
    ALODINE,
    VDA,
    GOLD,
    BETA_CLOTH,
)


def coating_by_key(key: str) -> Coating:
    """Return the library coating with the given key.

    Args:
        key: Coating key, for example ``az93``.

    Returns:
        The matching Coating.

    Raises:
        KeyError: If no coating has that key.
    """
    for coating in ALL_COATINGS:
        if coating.key == key:
            return coating
    raise KeyError(key)
