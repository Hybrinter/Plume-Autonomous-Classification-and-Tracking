"""Tests of tcs.cases.work: tasks serially and in a spawn pool."""

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.work import Executor, SolveKind, SolveTask, run_task
from tcs.resolve.exchange import Life


def _tasks(setup: EnvSetup) -> list[list[SolveTask]]:
    """One steady and one orbit task per coating of the chain."""
    asm = Assembler(setup)
    point = grid_points(setup.env, setup.study, setup.env.cases[1])[0]
    out: list[list[SolveTask]] = []
    for i, coating in enumerate(setup.study.coatings[:2]):
        prob = asm.problem(point.cond, coating, Life.BOL, True)
        out.append([SolveTask(2 * i, SolveKind.STEADY, prob, setup.study.numerics, None, 0.0)])
        out.append([SolveTask(2 * i + 1, SolveKind.CYCLIC, prob, setup.study.numerics, None, 0.0)])
    return out


def test_pool_equals_serial(chain_setup: EnvSetup) -> None:
    """Two spawn workers give the same outcomes as the main process."""
    batches = _tasks(chain_setup)
    with Executor(1) as serial:
        a = serial.run(batches)
    with Executor(2) as pool:
        b = pool.run(batches)
    assert sorted(a) == sorted(b) == [0, 1, 2, 3]
    for tag in a:
        assert a[tag].error is None
        assert (a[tag].branches[0].temps_k == b[tag].branches[0].temps_k).all()
    assert a[1].series is not None and a[0].series is None


def test_solver_failure_is_an_outcome(chain_setup: EnvSetup) -> None:
    """A transient of zero length fails and returns the message."""
    task = _tasks(chain_setup)[1][0]
    bad = SolveTask(9, SolveKind.TRANSIENT, task.problem, task.numerics, None, 0.0)
    out = run_task(bad)
    assert out.error is not None and out.series is None
