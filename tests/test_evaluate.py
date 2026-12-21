"""Build step 11: the shared evaluation code behind the experiment scripts."""
import numpy as np
import pandas as pd
import pytest

from djssp.evaluate import (DYNAMIC_METHODS, PROPOSED, STATIC_METHODS, count_events, dynamic_cases,
                            pool_scores, recovery_times, run_method, static_cases, total_tardiness,
                            utilization, valid)
from djssp.instances import EventTrace, Instance
from djssp.sim import Simulator


def test_test_sets_are_fixed_and_apart_from_validation():
    a, b = static_cases(6, 3), static_cases(6, 3)
    assert all(np.array_equal(x.instance.machines, y.instance.machines) for x, y in zip(a, b))
    from djssp.instances import make_dataset

    val = make_dataset(9001, 6, 6, 3)
    assert not any(np.array_equal(x.instance.durations, v.instance.durations) for x in a for v in val)
    d = dynamic_cases(6, 2)[0]
    assert d.trace.arrivals.max() > 0


@pytest.mark.parametrize("dynamic", [False, True])
def test_every_method_gives_a_valid_schedule(dynamic):
    case = (dynamic_cases(6, 1) if dynamic else static_cases(4, 1))[0]
    n = 6 if dynamic else 4
    trace = case.trace if dynamic else None
    for m in (DYNAMIC_METHODS if dynamic else STATIC_METHODS):
        r = run_method(m, case, n=n, dynamic=dynamic, budget=0.01, horizon=200, seed=0)
        assert valid(case.instance, trace, r), m
        assert r.makespan == int(r.end.max())


def test_model_is_deterministic():
    case = static_cases(6, 1)[0]
    r1 = run_method(PROPOSED, case, n=6, dynamic=False)
    r2 = run_method(PROPOSED, case, n=6, dynamic=False)
    assert np.array_equal(r1.start, r2.start)


def test_breakdown_free_rerun_keeps_arrivals():
    case = dynamic_cases(6, 1)[0]
    r = run_method("MPTR", case, n=6, dynamic=True, no_breakdowns=True)
    assert valid(case.instance, case.trace.without_breakdowns(), r)
    assert np.all(r.start[:, 0] >= case.trace.arrivals)


def test_pool_scores():
    P = pd.DataFrame({"A": [10, 8], "B": [12, 9], "C": [10, 7]})
    s = pool_scores(P, ["A", "B", "C"])
    assert s["A"] == (0.5, 0.0)            # ties the best on instance 0, loses on 1
    assert s["B"] == (0.0, 0.0)
    assert s["C"][0] == 1.0 and s["C"][1] == pytest.approx(1 / 7)


def test_count_events():
    assert count_events(None, 100) == 1
    tr = EventTrace(np.array([0, 0, 5, 9]), [np.array([3, 50]), np.array([5])], [np.array([2, 2]), np.array([1])])
    # arrivals 5 and 9; breakdown starts 3 and 5 (50 is past the horizon); 5 counts once
    assert count_events(tr, 40) == 1 + 3


def test_recovery_time_and_simple_metrics():
    # two one-operation jobs on machine 0 (machine 1 unused), machine 0 down on [0, 3)
    inst = Instance(np.array([[0, 1], [0, 1]]), np.array([[4, 1], [2, 1]]))
    tr = EventTrace(np.array([0, 0]), [np.array([0]), np.zeros(0, dtype=np.int64)],
                    [np.array([3]), np.zeros(0, dtype=np.int64)])
    sim = Simulator(inst, tr)
    while not sim.done:
        sim.step(int(sim.legal_actions()[0]))
    first = sim.end[sim.start[:, 0].argmin(), 0]
    # at the repair end (t = 3) one job starts and the other waits until the first ends
    assert recovery_times(inst, tr, sim.start, sim.end) == [float(first - 3)]
    assert utilization(inst, 10) == pytest.approx(8 / 20)
    end = np.array([[0, 20], [0, 5]])
    assert total_tardiness(inst, None, end) == pytest.approx(max(0, 20 - 7.5) + max(0, 5 - 4.5))


@pytest.mark.parametrize("method", ["GA", "TS"])
def test_total_budget_mode(method):
    case = dynamic_cases(6, 1)[0]
    runs = [run_method(method, case, n=6, dynamic=True, budget=0.0, horizon=200, seed=3, budget_mode="total")
            for _ in range(2)]
    assert valid(case.instance, case.trace, runs[0])
    assert np.array_equal(runs[0].start, runs[1].start)      # no search: only the starting point
    r = run_method(method, case, n=6, dynamic=True, budget=0.05, horizon=200, seed=3, budget_mode="total")
    assert r.info["plan_time"] < 0.05 + 0.05                  # the cap plus M3 start-up costs
