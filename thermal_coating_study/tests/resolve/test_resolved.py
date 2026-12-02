"""Tests of tcs.resolve.resolved: rounding helpers, deterministic JSON layout, CSV."""

import json

import numpy as np
from tcs.resolve.exchange import build_exchange
from tcs.resolve.resolved import (
    Bands,
    Checks,
    FileRef,
    RadEntry,
    ReferenceLoad,
    Resolved,
    ResolvedConductor,
    ResolvedNode,
    ResolvedSurface,
    SkyShare,
    is_finite_tree,
    json_text,
    resolved_dict,
    resolved_json,
    share,
    sig,
    view_factors_csv,
)


def _resolved() -> Resolved:
    """A small resolved graph."""
    node = ResolvedNode(
        "a", "diffusion", "payload", "A", "g", 1.0, 896.0, 0.02, {"on": 5.0},
        {"hot_operating_c": 45.0}, {},
    )  # fmt: skip
    env_node = ResolvedNode(
        "f",
        "boundary",
        "environment",
        None,
        None,
        None,
        None,
        0.0,
        {},
        {},
        {"high": 45.0, "low": -35.0},
    )
    surf = ResolvedSurface(
        id="s", node="a", origin="payload", shape="rect", normal=(0.0, -1.0, 0.0), axis=None,
        center_m=(0.0, -0.075, 0.075), area_m2=0.021, holes_m2=0.009, finish="grey",
        back_hit=0.0, sees=(("space", 0.7469123), ("p", 0.2395)), space_fraction=0.7469123,
        sky=(("r", 0.0),), earth_view=0.2938605, earth_view_clear=0.2938605,
        geometry={"shape": "rect", "holes": []},
    )  # fmt: skip
    load = ReferenceLoad(
        "hot", "XVV_POS", None, 75.0, "s", Bands(1.0, 0.5, 0.25), Bands(1.0, 0.5, 0.25),
        {"bol": 0.4, "eol": 0.41},
    )  # fmt: skip
    return Resolved(
        graph=FileRef("g", "0" * 64),
        environment=FileRef("e", "1" * 64),
        pose="operating",
        frame={"attitude": "XVV_POS"},
        numerics={"rays_per_surface": 10},
        totals={"mass_kg": 6.1},
        nodes=(node, env_node),
        conductors=(
            ResolvedConductor("k", "a", "f", 0.739483123, (1.2, 5.01), None),
            ResolvedConductor("w", "a", "f", None, (), {"g_on_w_per_k": 0.37}),
        ),
        surfaces=(surf,),
        sky=(SkyShare("r", "f", 0.2222222),),
        radiation=(RadEntry("rad:a:space", "a", "space", 0.0125, 0.0765123456),),
        reference_loads=(load,),
        checks=Checks(1.1e-16, 6.0e-11, 0.0015, 0.0045, 0.0, 2e-16),
    )


def test_rounding_helpers() -> None:
    """share rounds to 1e-6, sig to 6 significant digits, no negative zero."""
    assert share(0.12345678) == 0.123457
    assert sig(4856.3412) == 4856.34 and sig(0.000123456789) == 0.000123457
    assert str(share(-1e-9)) == "0.0"


def test_json_is_deterministic_and_parses() -> None:
    """Same record, same text; the text parses and keeps the key order."""
    a, b = resolved_json(_resolved()), resolved_json(_resolved())
    assert a == b and a.endswith("}\n") and a.isascii()
    data = json.loads(a)
    assert list(data)[:4] == ["schema", "graph", "environment", "pose"]
    assert data["schema"] == "tcs-resolved/2"
    assert list(data["surfaces"][0]["sees"]) == ["space", "p"]
    assert data["surfaces"][0]["sees"]["space"] == 0.746912
    assert data["conductors"][0]["g_w_per_k"] == 0.739483
    assert "g_w_per_k" not in data["conductors"][1]
    assert data["reference_loads_w"][0]["absorbed"] == {"bol": 0.4, "eol": 0.41}
    assert data["radiation"][0]["ea_m2"] == 0.0125
    assert data["radiation"][0]["g300_w_per_k"] == 0.0765123
    assert data["nodes"][1]["temp_c"] == {"high": 45.0, "low": -35.0}
    assert data["surfaces"][0]["finish"] == "grey"


def test_one_record_per_line() -> None:
    """Each list record is on one line of its own."""
    lines = resolved_json(_resolved()).splitlines()
    assert lines[0] == "{" and lines[-1] == "}"
    start = lines.index('  "nodes": [')
    assert lines[start + 1].startswith('    {"id": "a"') and lines[start + 1].endswith(",")
    assert lines[start + 2].startswith('    {"id": "f"') and lines[start + 3] == "  ],"


def test_finite_tree_and_nan_refused() -> None:
    """A NaN is detected and cannot be written."""
    assert is_finite_tree(resolved_dict(_resolved()))
    assert not is_finite_tree({"a": [1.0, float("nan")]})
    try:
        json_text({"a": float("nan")})
    except ValueError:
        return
    raise AssertionError("NaN was written")


def test_view_factor_csv() -> None:
    """Header names surfaces then sinks; rows hold 6 decimals."""
    f = np.array([[0.0, 0.25, 0.75], [0.125, 0.0, 0.875]])
    ex = build_exchange(
        ["s1", "s2"],
        ["a", "b"],
        np.array([1.0, 2.0]),
        f,
        np.array([[0.5, 0.5], [1.0, 0.0]]),
        ["st"],
    )
    text = view_factors_csv(ex)
    lines = text.splitlines()
    assert lines[0] == "surface,node,s1,s2,space,st"
    assert lines[1] == "s1,a,0.000000,0.250000,0.375000,0.375000"
    assert text.endswith("\n") and "\r" not in text
