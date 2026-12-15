"""Build step 10: the fast decoders, tabu search, GA and dynamic re-planning."""
import numpy as np
import pytest

from djssp.baselines.ga import genetic_algorithm, solve_ga
from djssp.baselines.pdr import PAPER_PDRS, run_rule
from djssp.baselines.replan import run_replanning
from djssp.baselines.schedule import (SubProblem, best_pdr, critical_blocks, decode_nondelay,
                                      decode_orders, decode_sequence, n5_moves, pdr_schedule, to_arrays)
from djssp.baselines.ts import solve_ts, tabu_search
from djssp.instances import EventTrace, Instance, load_benchmark, make_case, make_rng
from djssp.sim import Simulator, run_policy
from djssp.validate import validate

from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "instances"
SIZES = [(6, 6), (10, 10), (8, 5), (3, 7)]


def test_nondelay_decoder_matches_simulator():
    for k in range(60):
        J, M = SIZES[k % 4]
        inst = make_case((71, k), J, M).instance
        prio = make_rng(72, k).random(J * M).tolist()
        S = decode_nondelay(SubProblem.from_instance(inst), prio)
        sim = run_policy(inst, None, lambda s, legal: int(legal[np.argmin([prio[o] for o in legal])]))
        start, end = to_arrays(S, J, M)
        assert np.array_equal(start, sim.start) and np.array_equal(end, sim.end)


def test_pdr_schedules_match_the_pdr_module():
    for k in range(30):
        J, M = SIZES[k % 4]
        inst = make_case((73, k), J, M).instance
        P = SubProblem.from_instance(inst)
        for rule in PAPER_PDRS:
            assert pdr_schedule(P, rule).cmax == run_rule(inst, None, rule).makespan, (rule, k)


def test_decoders_give_valid_schedules():
    for k in range(30):
        J, M = SIZES[k % 4]
        inst = make_case((74, k), J, M).instance
        P = SubProblem.from_instance(inst)
        seq = [j for j in range(J) for _ in range(M)]
        make_rng(75, k).shuffle(seq)
        for mode in ("nondelay", "semiactive"):
            S = decode_sequence(P, seq, mode)
            start, end = to_arrays(S, J, M)
            validate(inst, None, start, end, int(S.cmax)).raise_if_invalid()
            semi = decode_orders(P, S.orders)          # its own machine orders, left-shifted
            assert semi is not None and semi.cmax <= S.cmax


def test_decode_orders_rejects_cycles():
    # job 0: M0 -> M1 (ops 0, 1); job 1: M1 -> M0 (ops 2, 3)
    inst = Instance(np.array([[0, 1], [1, 0]]), np.array([[3, 2], [4, 1]]))
    P = SubProblem.from_instance(inst)
    assert decode_orders(P, [[0, 3], [2, 1]]) is not None
    # M0 runs job 1's last op first, M1 runs job 0's last op first: each waits for the other
    assert decode_orders(P, [[3, 0], [1, 2]]) is None


def test_n5_moves():
    assert n5_moves([[1, 2, 3], [4], [5, 6], [7, 8, 9]]) == [(2, 3), (5, 6), (7, 8)]
    assert n5_moves([[1, 2]]) == [(1, 2)]
    assert n5_moves([[1, 2, 3]]) == [(1, 2), (2, 3)]
    assert n5_moves([[1], [2]]) == []


def test_critical_path_is_tight_and_ends_at_the_makespan():
    for k in range(20):
        J, M = SIZES[k % 4]
        P = SubProblem.from_instance(make_case((77, k), J, M).instance)
        _, S = best_pdr(P)
        path = [op for b in critical_blocks(P, S) for op in b]
        assert S.end[path[-1]] == S.cmax and S.start[path[0]] == 0
        for a, b in zip(path, path[1:]):
            assert S.end[a] == S.start[b]


def test_tabu_search_on_ft06_and_never_worse_than_its_start():
    inst = load_benchmark(BENCH / "ft06")
    res, start, end = solve_ts(inst, max_evals=30000, decoder="semiactive")
    validate(inst, None, start, end, int(res.makespan)).raise_if_invalid()
    assert res.makespan == 55
    for k in range(10):
        inst = make_case((78, k), 6, 6).instance
        P = SubProblem.from_instance(inst)
        _, start_sched = best_pdr(P)
        for dec in ("nondelay", "semiactive"):
            res = tabu_search(P, max_evals=300, decoder=dec)
            assert res.makespan <= start_sched.cmax


def test_ga_is_valid_and_seeded():
    inst = make_case((79, 0), 6, 6).instance
    r1, s1, e1 = solve_ga(inst, max_evals=500, seed=3)
    r2, _, _ = solve_ga(inst, max_evals=500, seed=3)
    validate(inst, None, s1, e1, int(r1.makespan)).raise_if_invalid()
    assert r1.makespan == r2.makespan and r1.evals == r2.evals
    P = SubProblem.from_instance(inst)
    assert genetic_algorithm(P, max_evals=1).evals == 50          # initial population always evaluated


def test_from_sim_at_time_zero_matches_the_static_problem():
    inst = make_case((80, 0), 6, 6).instance
    a = SubProblem.from_sim(Simulator(inst), expected_repair=5.5)
    b = SubProblem.from_instance(inst)
    assert (a.first, a.jr, a.mr, a.base) == (b.first, b.jr, b.mr, b.base)


@pytest.mark.parametrize("method", ["ts", "ga"])
def test_dynamic_replanning_is_valid_and_deterministic(method):
    for k in range(12):
        J, M = SIZES[k % 3]
        case = make_case((81, k), J, M, dynamic=True, dyn_kwargs=dict(breakdown_prob=0.05))
        r = run_replanning(case.instance, case.trace, method, event_budget=None, max_evals=200, seed=k)
        start, end = r.sim.schedule()
        validate(case.instance, case.trace, start, end, r.makespan).raise_if_invalid()
        assert r.n_replans >= 1
        r2 = run_replanning(case.instance, case.trace, method, event_budget=None, max_evals=200, seed=k)
        assert np.array_equal(r2.sim.start, start)


def _change_repair(trace: EventTrace, m: int, k: int, new_dur: int) -> EventTrace:
    durs = [d.copy() for d in trace.bd_dur]
    durs[m][k] = new_dur
    return EventTrace(trace.arrivals.copy(), [s.copy() for s in trace.bd_start], durs)


@pytest.mark.parametrize("method", ["ts", "ga"])
def test_true_repair_durations_do_not_leak_into_plans(method):
    found = 0
    for k in range(100):
        case = make_case((82, k), 6, 6, dynamic=True, dyn_kwargs=dict(breakdown_prob=0.05))
        tr = case.trace
        cands = [(int(tr.bd_start[m][0]), m) for m in range(6) if len(tr.bd_start[m])]
        if not cands:
            continue
        t_bd, m = min(cands)
        old = int(tr.bd_dur[m][0])
        new = 1 if old > 5 else 10
        if old == new or t_bd > 60:
            continue
        other = _change_repair(tr, m, 0, new)
        horizon = t_bd + min(old, new)                 # both runs see the same world until here
        a = run_replanning(case.instance, tr, method, event_budget=None, max_evals=150, seed=1).sim
        b = run_replanning(case.instance, other, method, event_budget=None, max_evals=150, seed=1).sim
        before = a.start < horizon
        assert np.array_equal(a.start[before], b.start[before]), k
        assert np.array_equal(b.start < horizon, before), k
        found += 1
        if found >= 8:
            break
    assert found >= 8
