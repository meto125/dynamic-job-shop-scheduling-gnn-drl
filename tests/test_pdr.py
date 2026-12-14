"""Build step 3: dispatching rules against hand-computed schedules."""
import numpy as np
import pytest

from djssp.baselines.pdr import ALL_RULES, PAPER_PDRS, run_rule
from djssp.baselines.random import run_random
from djssp.instances import EventTrace, Instance, make_dataset, make_rng
from djssp.validate import validate


def toy_b() -> Instance:
    # J0: (M0,2)->(M1,5)   J1: (M0,4)->(M1,1)   J2: (M0,3)->(M1,3)
    return Instance(machines=[[0, 1], [0, 1], [0, 1]], durations=[[2, 5], [4, 1], [3, 3]], high=10)


# hand-computed in the build log (non-delay, decisions at the same time asked again)
EXPECTED_TOY_B = {
    "FIFO": 12, "LIFO": 12, "SPT": 11, "LPT": 15, "STPT": 15, "LTPT": 11,
    "LPTR": 15, "MPTR": 11, "LPSR": 12, "MPSR": 12, "CR": 12,
}


@pytest.mark.parametrize("rule", ALL_RULES)
def test_rules_on_toy_b(rule):
    inst = toy_b()
    sim = run_rule(inst, None, rule)
    s, e = sim.schedule()
    assert validate(inst, None, s, e).ok
    assert sim.makespan == EXPECTED_TOY_B[rule]


def test_spt_toy_b_schedule():
    sim = run_rule(toy_b(), None, "SPT")
    s, e = sim.schedule()
    assert s.tolist() == [[0, 2], [5, 10], [2, 7]]
    assert e.tolist() == [[2, 7], [9, 11], [5, 10]]


def test_toy_a_all_rules_make_6():
    inst = Instance(machines=[[0, 1], [1, 0]], durations=[[3, 2], [4, 1]], high=10)
    for rule in ALL_RULES:
        assert run_rule(inst, None, rule).makespan == 6


def test_fifo_uses_ready_time_in_dynamic_setting():
    inst = toy_b()
    # J2 arrives first (t=0), then J0 at 1, J1 at 1: FIFO must start J2 first
    trace = EventTrace(arrivals=[1, 1, 0], bd_start=[[], []], bd_dur=[[], []])
    sim = run_rule(inst, trace, "FIFO")
    s, _ = sim.schedule()
    assert s[2, 0] == 0
    assert s[0, 0] < s[1, 0]  # tie at ready time 1 broken by job index


def test_rules_on_100_static_6x6(capsys):
    cases = make_dataset(31, 6, 6, 100)
    means = {}
    for rule in PAPER_PDRS + ["Random"]:
        ms = []
        rng = make_rng(5)
        for c in cases:
            sim = run_random(c.instance, c.trace, rng) if rule == "Random" else run_rule(c.instance, c.trace, rule)
            s, e = sim.schedule()
            assert validate(c.instance, c.trace, s, e, sim.makespan).ok
            ms.append(sim.makespan)
        means[rule] = float(np.mean(ms))
    with capsys.disabled():
        print("\nmean makespan on 100 static 6x6:",
              ", ".join(f"{k} {v:.1f}" for k, v in sorted(means.items(), key=lambda kv: kv[1])))
    # the paper's strong group (MPTR, MPSR, FIFO, SPT) should beat its weak group on average
    strong = np.mean([means[r] for r in ("MPTR", "MPSR")])
    weak = np.mean([means[r] for r in ("LPT", "LPTR", "LPSR")])
    assert strong < weak
