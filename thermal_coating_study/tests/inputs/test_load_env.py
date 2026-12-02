"""Environment reader: nodes, sides, poses, regions, reference loads and removed keys."""

from typing import Any

from tcs.inputs.env_schema import AttitudeKind, EnvNodeKind, SkyCap, SkyPatch
from tcs.inputs.load_env import read_environment
from tcs.inputs.load_reader import Sink
from tcs.types import Attitude, Side, c_to_k


def test_on_facility(example: dict[str, Any]) -> None:
    """Boundary temperatures by side, regions and reference loads are read as written."""
    sink = Sink("on_facility.json")
    env = read_environment(sink, example["envs"]["on_facility"])
    assert sink.findings == []
    assert env.attitude.kind is AttitudeKind.STATION
    assert env.poses is None
    facility = [n for n in env.nodes if n.id == "facility"][0]
    assert facility.temp is not None and facility.temp.other_keys == ()
    assert facility.temp.temps_k == {Side.HIGH: c_to_k(45.0), Side.LOW: c_to_k(-35.0)}
    assert isinstance(env.sky[0].region, SkyPatch) and isinstance(env.sky[1].region, SkyCap)
    assert env.reference_loads is not None and env.reference_loads.attitude is Attitude.XVV_POS
    assert env.reference_loads.flux == "high_combined"


def test_transfer(example: dict[str, Any]) -> None:
    """A free environment, a diffusion node and the declared poses."""
    sink = Sink("transfer.json")
    env = read_environment(sink, example["envs"]["transfer"])
    assert sink.findings == []
    assert env.attitude.kind is AttitudeKind.FREE and env.attitude.set == "axis_aligned_24"
    assert env.poses == ("stowed",)
    assert env.nodes[0].kind is EnvNodeKind.DIFFUSION
    assert env.nodes[0].heat_capacity_j_per_k == 18000.0
    assert env.reference_loads is not None and env.reference_loads.orientation == 0
    assert env.reference_loads.flux == "low_combined"


def test_other_temp_key_is_kept_for_s4(example: dict[str, Any]) -> None:
    """A temp_c key that is not a side does not stop the load; it is kept by name."""
    facility = example["envs"]["on_facility"]["nodes"][0]
    facility["temp_c"]["hot"] = 45.0
    sink = Sink("on_facility.json")
    env = read_environment(sink, example["envs"]["on_facility"])
    assert sink.findings == []
    assert env.nodes[0].temp is not None and env.nodes[0].temp.other_keys == ("hot",)


def test_poses_must_be_strings(example: dict[str, Any]) -> None:
    """A poses value that is not a list of strings is S2."""
    example["envs"]["transfer"]["poses"] = "stowed"
    sink = Sink("transfer.json")
    read_environment(sink, example["envs"]["transfer"])
    assert [(f.rule, f.obj) for f in sink.findings] == [("S2", "transfer.json:poses")]


def test_old_cases_key_is_unknown(example: dict[str, Any]) -> None:
    """An environment that still holds cases, bars or heatflow gets the unknown-key S2."""
    for key in ("cases", "bars", "heatflow"):
        example["envs"]["worksite"][key] = []
    sink = Sink("worksite.json")
    read_environment(sink, example["envs"]["worksite"])
    assert [(f.rule, f.obj) for f in sink.findings] == [
        ("S2", "worksite.json:cases"),
        ("S2", "worksite.json:bars"),
        ("S2", "worksite.json:heatflow"),
    ]
