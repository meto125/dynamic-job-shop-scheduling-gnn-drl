"""Decision P1: the model as a schedule generator (best of K sampled schedules)."""
import numpy as np
import pytest

from djssp.baselines.replan import run_replanning
from djssp.evaluate import PROPOSED, SAMPLED, init_worker, load_model, run_method, static_cases, valid
from djssp.instances import EventTrace, make_case
from djssp.sampling import model_planner, sanitized_copy
from djssp.sim import Simulator

init_worker()


def _planner(samples, seed=0):
    model, cfg = load_model("6x6")
    return model_planner(model, samples=samples, seed=seed,
                         builder_kw=dict(high=None, ect_from_now=cfg.env.ect_from_now,
                                         expected_repair=cfg.env.expected_repair))


def _run(inst, trace, samples=3, seed=0):
    return run_replanning(inst, trace, "model", planner=_planner(samples, seed)).sim


def test_no_samples_reproduces_the_greedy_model():
    for c in static_cases(6, 4):
        g = run_method(PROPOSED, c, n=6, dynamic=False)
        r = run_method(SAMPLED + " (0)", c, n=6, dynamic=False)
        assert np.array_equal(g.start, r.start)


def test_sampling_is_never_worse_on_static_and_is_seeded():
    for c in static_cases(6, 4):
        g = run_method(PROPOSED, c, n=6, dynamic=False)
        r1 = run_method(SAMPLED + " (8)", c, n=6, dynamic=False, seed=5)
        r2 = run_method(SAMPLED + " (8)", c, n=6, dynamic=False, seed=5)
        assert valid(c.instance, None, r1)
        assert r1.makespan <= g.makespan          # the greedy roll-out is one of the candidates
        assert np.array_equal(r1.start, r2.start)


def test_sanitized_copy_hides_the_future():
    case = make_case((83, 1), 6, 6, dynamic=True, dyn_kwargs=dict(breakdown_prob=0.05))
    sim = Simulator(case.instance, case.trace)
    while not sim.done and not (sim.m_down.any() and (~sim.arrived).any()):
        sim.step(int(sim.legal_actions()[0]))
    assert sim.m_down.any() and (~sim.arrived).any()
    c = sanitized_copy(sim, expected_repair=5.5)
    assert np.all(c.arrivals[~sim.arrived] >= 10**9)
    assert all(len(s) == int(k) for s, k in zip(c._bd_start, c._m_bd_ptr))   # no future breakdowns
    for m in np.flatnonzero(sim.m_down):
        elapsed = sim.now - sim.m_down_start[m]
        assert c._m_down_until[m] == sim.now + int(np.ceil(max(5.5 - elapsed, 1.0)))
    assert np.array_equal(sim.start, c.start) and sim.now == c.now


def _change_repair(trace, m, k, new_dur):
    durs = [d.copy() for d in trace.bd_dur]
    durs[m][k] = new_dur
    return EventTrace(trace.arrivals.copy(), [s.copy() for s in trace.bd_start], durs)


def test_true_repair_durations_do_not_leak():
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
        if t_bd > 60:
            continue
        horizon = t_bd + min(old, new)              # both runs see the same world until here
        a = _run(case.instance, tr)
        b = _run(case.instance, _change_repair(tr, m, 0, new))
        assert valid(case.instance, tr, type("R", (), dict(start=a.start, end=a.end, makespan=a.makespan)))
        before = a.start < horizon
        assert np.array_equal(a.start[before], b.start[before]), k
        assert np.array_equal(b.start < horizon, before), k
        found += 1
        if found >= 5:
            break
    assert found >= 5


def test_future_arrival_times_do_not_leak():
    found = 0
    for k in range(50):
        case = make_case((84, k), 6, 6, dynamic=True)
        tr = case.trace
        late = int(np.argmax(tr.arrivals))
        t_arr = int(tr.arrivals[late])
        if t_arr < 10:
            continue
        arr = tr.arrivals.copy()
        arr[late] = t_arr + 15
        other = EventTrace(arr, [s.copy() for s in tr.bd_start], [d.copy() for d in tr.bd_dur])
        a, b = _run(case.instance, tr), _run(case.instance, other)
        before = a.start < t_arr
        assert np.array_equal(a.start[before], b.start[before]), k
        assert np.array_equal(b.start < t_arr, before), k
        found += 1
        if found >= 5:
            break
    assert found >= 5
