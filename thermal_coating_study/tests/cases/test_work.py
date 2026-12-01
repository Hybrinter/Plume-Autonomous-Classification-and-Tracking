"""Tests of tcs.cases.work: tasks serially and in a spawn pool."""

from tcs.cases.assemble import EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.work import Executor, SolveKind, SolveTask, init_worker, run_task
from tcs.resolve.exchange import Life


def _tasks(setup: EnvSetup) -> list[list[SolveTask]]:
    """One steady and one orbit task per coating of the chain."""
    point = grid_points(setup.env, setup.study, setup.env.cases[1])[0]
    num = setup.study.numerics
    out: list[list[SolveTask]] = []
    for i, coating in enumerate(setup.study.coatings[:2]):
        for j, kind in enumerate((SolveKind.STEADY, SolveKind.CYCLIC)):
            out.append(
                [SolveTask(2 * i + j, kind, 0, point.cond, coating, Life.BOL, num, None, 0.0)]
            )
    return out


def test_pool_equals_serial(chain_setup: EnvSetup) -> None:
    """Two spawn workers give the same outcomes as the main process."""
    batches = _tasks(chain_setup)
    with Executor(1, (chain_setup,)) as serial:
        a = serial.run(batches)
    with Executor(2, (chain_setup,)) as pool:
        b = pool.run(batches)
    assert sorted(a) == sorted(b) == [0, 1, 2, 3]
    for tag in a:
        assert a[tag].error is None and a[tag].plan is not None
        assert (a[tag].branches[0].temps_k == b[tag].branches[0].temps_k).all()
    assert a[1].series is not None and a[0].series is None


def test_solver_failure_is_an_outcome(chain_setup: EnvSetup) -> None:
    """A transient of zero length fails and returns the message."""
    init_worker((chain_setup,))
    task = _tasks(chain_setup)[1][0]
    bad = SolveTask(9, SolveKind.TRANSIENT, 0, task.cond, task.coating, Life.BOL,
                    task.numerics, None, 0.0)  # fmt: skip
    out = run_task(bad)
    assert out.error is not None and out.series is None
