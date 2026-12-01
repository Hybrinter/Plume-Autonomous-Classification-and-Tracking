"""Shared fixtures of the resolve tests: an edited copy of the example graph for ``diff``."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "graphs" / "baseline.json"

EDITS: tuple[tuple[str, str], ...] = (
    ('"name": "baseline",', '"name": "edited",'),
    (
        '{"what": "camera", "material": "electronics", "mass_kg": 0.065,',
        '{"what": "camera", "material": "electronics", "mass_kg": 0.08,',
    ),
    (
        '{"what": "4 x M3", "g_w_per_k": 1.0, "tag": "ASSUMED"}',
        '{"what": "4 x M3", "g_w_per_k": 1.5, "tag": "ASSUMED"}',
    ),
    (
        '"id": "vis_cam_xp", "normal": "+x", "x_m": 0.04125, "y_m": [-0.05, 0.0], '
        '"z_m": [0.057, 0.087]',
        '"id": "vis_cam_xp", "normal": "+x", "x_m": 0.04125, "y_m": [-0.05, 0.0], '
        '"z_m": [0.06, 0.087]',
    ),
)


@pytest.fixture
def edited_graph(tmp_path: Path) -> Path:
    """The example graph copied as ``edited.json`` with a mass, a conductor part and a
    surface size changed."""
    text = BASELINE.read_text(encoding="utf-8")
    for old, new in EDITS:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path = tmp_path / "edited.json"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
