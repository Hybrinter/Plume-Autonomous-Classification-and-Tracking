"""Environment reader: cases, points, starts, regions and reference loads."""

from typing import Any

from tcs.inputs.env_schema import (
    AttitudeKind,
    CaseKind,
    EnvNodeKind,
    Pick,
    SkyCap,
    SkyPatch,
    StartKind,
)
from tcs.inputs.load_env import read_environment
from tcs.inputs.load_reader import Sink
from tcs.types import Attitude


def test_on_facility(example: dict[str, Any]) -> None:
    """Case kinds, at-points, starts and regions are read as written."""
    sink = Sink("on_facility.json")
    env = read_environment(sink, example["envs"]["on_facility"])
    assert sink.findings == []
    assert env.attitude.kind is AttitudeKind.STATION
    cases = {c.id: c for c in env.cases}
    assert cases["hot"].kind is CaseKind.CYCLIC_SWEEP and cases["hot"].attitude is Attitude.XVV_POS
    assert cases["hot"].time_charts[1].pick is Pick.MIN_HOT_MARGIN
    assert cases["hot"].time_charts[0].where is not None
    startup = cases["startup"]
    assert startup.kind is CaseKind.TRANSIENT and startup.duration_orbits == 12
    where = startup.at[0].sel.where
    assert where is not None and where.duty == 0.0 and where.beta_deg == 75.0
    assert startup.start.kind is StartKind.END_OF_AT
    assert isinstance(env.sky[0].region, SkyPatch) and isinstance(env.sky[1].region, SkyCap)
    assert env.reference_loads is not None and env.reference_loads.attitude is Attitude.XVV_POS


def test_transfer(example: dict[str, Any]) -> None:
    """A free environment, a diffusion node and a uniform start."""
    sink = Sink("transfer.json")
    env = read_environment(sink, example["envs"]["transfer"])
    assert sink.findings == []
    assert env.attitude.kind is AttitudeKind.FREE and env.attitude.set == "axis_aligned_24"
    assert env.nodes[0].kind is EnvNodeKind.DIFFUSION
    assert env.nodes[0].heat_capacity_j_per_k == 18000.0
    cooldown = [c for c in env.cases if c.id == "cooldown"][0]
    assert cooldown.start.kind is StartKind.UNIFORM and cooldown.start.uniform_k == 293.15
    assert env.reference_loads is not None and env.reference_loads.orientation == 0


def test_transient_takes_one_point(example: dict[str, Any]) -> None:
    """A transient with a beta list is S2."""
    cases = example["envs"]["transfer"]["cases"]
    cases[-1]["beta_deg"] = [0, 75]
    sink = Sink("transfer.json")
    read_environment(sink, example["envs"]["transfer"])
    assert [f.obj for f in sink.findings] == ["transfer.json:cases[cooldown].beta_deg"]


def test_steady_sweep_has_no_start(example: dict[str, Any]) -> None:
    """Only a transient takes 'start'."""
    example["envs"]["transfer"]["cases"][0]["start"] = "end_of_at"
    sink = Sink("transfer.json")
    read_environment(sink, example["envs"]["transfer"])
    assert [f.obj for f in sink.findings] == ["transfer.json:cases[steady_cold].start"]
