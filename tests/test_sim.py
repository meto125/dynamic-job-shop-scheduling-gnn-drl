"""Build step 2: simulator and validator."""
import numpy as np
import pytest

from djssp.instances import EventTrace, Instance, make_case, make_rng
from djssp.sim import COMPLETED, IN_PROGRESS, UNSCHEDULED, Simulator, run_policy
from djssp.validate import validate


def toy_instance() -> Instance:
    # J1: O11 (M1, 3) -> O12 (M2, 2);  J2: O21 (M2, 4) -> O22 (M1, 1)   (machines 0-based here)
    return Instance(machines=[[0, 1], [1, 0]], durations=[[3, 2], [4, 1]], name="toy", high=10)


def op(i, j, O=2):
    return i * O + j


def test_toy_static_sequence():
    inst = toy_instance()
    sim = Simulator(inst)
    assert sim.now == 0
    assert sorted(sim.legal_actions().tolist()) == [op(0, 0), op(1, 0)]
    sim.step(op(0, 0))
    assert sim.now == 0 and sim.legal_actions().tolist() == [op(1, 0)]
    sim.step(op(1, 0))
    # O11 ends at 3 but O12's machine is busy until 4, and O22 waits for O21: next decision at 4
    assert sim.now == 4
    assert sorted(sim.legal_actions().tolist()) == [op(0, 1), op(1, 1)]
    sim.step(op(0, 1))
    assert sim.now == 4
    sim.step(op(1, 1))
    assert sim.done and sim.makespan == 6
    start, end = sim.schedule()
    assert start.tolist() == [[0, 4], [0, 4]]
    assert end.tolist() == [[3, 6], [4, 5]]
    assert validate(inst, None, start, end, 6).ok


def test_toy_dynamic_breakdown_and_late_arrival():
    inst = toy_instance()
    # J2 arrives at 2; machine 0 breaks at t=1 for 2 steps (down on [1, 3))
    trace = EventTrace(arrivals=[0, 2], bd_start=[[1], []], bd_dur=[[2], []])
    sim = Simulator(inst, trace)
    assert sim.now == 0 and sim.legal_actions().tolist() == [op(0, 0)]
    assert not sim.arrived[1]
    sim.step(op(0, 0))
    # the breakdown at t=1 creates no decision; the arrival at t=2 does
    assert sim.now == 2 and sim.legal_actions().tolist() == [op(1, 0)]
    assert sim.m_down[0] and sim.status[0, 0] == IN_PROGRESS
    assert sim.downtime_so_far(0, 0) == 1
    assert sim.end[0, 0] == -1  # realized end is private while running
    sim.step(op(1, 0))
    # O11 resumes at 3 and ends at 5; O21 ends at 6; then both successors start at 6
    assert sim.now == 6
    assert sim.status[0, 0] == COMPLETED and sim.end[0, 0] == 5 and sim.dt_done[0, 0] == 2
    sim.step(op(0, 1))
    sim.step(op(1, 1))
    assert sim.done and sim.makespan == 8
    start, end = sim.schedule()
    assert start.tolist() == [[0, 6], [2, 6]]
    assert end.tolist() == [[5, 8], [6, 7]]
    assert validate(inst, trace, start, end, 8).ok
    assert sim.repair_ends == [(3, 0)]


def test_idle_breakdown_blocks_start_and_same_time_order():
    inst = toy_instance()
    # machine 1 is down on [0, 3): O21 cannot start before 3.
    # machine 0 breaks at 3, exactly when O11 would finish: the completion comes first (E1).
    trace = EventTrace(arrivals=[0, 0], bd_start=[[3], [0]], bd_dur=[[1], [3]])
    sim = Simulator(inst, trace)
    assert sim.legal_actions().tolist() == [op(0, 0)]
    sim.step(op(0, 0))
    assert sim.now == 3
    assert sim.status[0, 0] == COMPLETED and sim.end[0, 0] == 3
    # at t=3 machine 1 is up again: O21 and O12 both need it
    assert sorted(sim.legal_actions().tolist()) == [op(0, 1), op(1, 0)]
    while not sim.done:
        sim.step(int(sim.legal_actions()[0]))
    s, e = sim.schedule()
    assert validate(inst, trace, s, e).ok


def test_illegal_actions_rejected():
    sim = Simulator(toy_instance())
    with pytest.raises(ValueError):
        sim.step(op(0, 1))  # predecessor not done
    sim.step(op(0, 0))
    with pytest.raises(ValueError):
        sim.step(op(0, 0))


def test_validator_detects_violations():
    inst = toy_instance()
    start = np.array([[0, 4], [0, 4]])
    end = np.array([[3, 6], [4, 5]])
    assert validate(inst, None, start, end).ok
    bad = start.copy(); bad_end = end.copy()
    bad[1, 1] = 2; bad_end[1, 1] = 3          # O22 before O21 ends, and overlaps O11 on machine 0
    res = validate(inst, None, bad, bad_end)
    assert not res.ok and any("precedence" in e for e in res.errors)
    assert any("overlaps" in e for e in res.errors)
    trace = EventTrace(arrivals=[0, 1], bd_start=[[], []], bd_dur=[[], []])
    assert not validate(inst, trace, start, end).ok  # J2 starts before it arrives
    trace2 = EventTrace(arrivals=[0, 0], bd_start=[[1], []], bd_dur=[[2], []])
    assert not validate(inst, trace2, start, end).ok  # O11 ignores the breakdown


def test_wait_leaves_machines_idle():
    inst = toy_instance()
    sim = Simulator(inst)
    sim.step(op(0, 0))           # O11 on machine 0
    assert sim.legal_actions().tolist() == [op(1, 0)]
    sim.wait()                   # do not start O21 at 0
    assert sim.now == 3
    while not sim.done:
        sim.step(int(sim.legal_actions()[0]))
    s, e = sim.schedule()
    assert validate(inst, None, s, e).ok
    assert s[1, 0] >= 3


def test_random_policy_1000_instances_valid():
    rng = make_rng(2024)
    n_dynamic = 0
    for k in range(1000):
        J = int(rng.integers(2, 9))
        M = int(rng.integers(2, 7))
        dynamic = k % 2 == 1
        dyn = dict(breakdown_prob=0.05) if dynamic else None
        case = make_case((77, J, M, k), J, M, dynamic=dynamic, dyn_kwargs=dyn)
        n_dynamic += case.trace.has_breakdowns

        def choose(sim, legal):
            return legal[rng.integers(len(legal))]

        sim = run_policy(case.instance, case.trace, choose)
        start, end = sim.schedule()
        res = validate(case.instance, case.trace, start, end, sim.makespan)
        assert res.ok, (case.keys, res.errors)
        assert (sim.status == COMPLETED).all() and UNSCHEDULED not in sim.status
    assert n_dynamic > 400
