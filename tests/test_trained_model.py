"""Checks on the trained models themselves (the other test files check the code piece by piece).

    python -m pytest tests/test_trained_model.py -v

Each test answers one question someone may ask about the results: are the schedules feasible,
would the validator even notice a bad one, does the model give the same answer twice, do the
saved results come from these models, can it beat the optimum (it must not), does it beat the
rules, does it run on a size it never saw, and does it peek at the future in the dynamic shop.
Uses the committed models in models/ (best.pt), so no training is needed. Takes about a minute.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from djssp.evaluate import (PROPOSED, dynamic_cases, run_method, run_model, static_cases)
from djssp.instances import EventTrace, generate_instance, make_rng
from djssp.validate import validate

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "6x6" / "best.pt").exists(),
                                reason="trained models not present")


def _saved(kind: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results" / kind / "runs.csv")
    return d[d.method == PROPOSED].set_index(["size", "idx"]).makespan


def test_every_schedule_is_feasible():
    """The independent validator accepts the model's schedules, static and dynamic: every
    operation once, job order kept, one operation per machine at a time, nothing before its
    job arrives, nothing on a broken machine."""
    for case in static_cases(6, 10):
        r = run_method(PROPOSED, case, n=6, dynamic=False)
        validate(case.instance, None, r.start, r.end, r.makespan).raise_if_invalid()
    for case in dynamic_cases(6, 10):
        r = run_method(PROPOSED, case, n=6, dynamic=True)
        validate(case.instance, case.trace, r.start, r.end, r.makespan).raise_if_invalid()


def test_validator_catches_broken_schedules():
    """The feasibility check means something: a schedule broken on purpose is rejected."""
    case = static_cases(6, 1)[0]
    inst = case.instance
    r = run_method(PROPOSED, case, n=6, dynamic=False)
    assert validate(inst, None, r.start, r.end, r.makespan).ok

    # 1) start a job's second operation before its first one ends
    s, e = r.start.copy(), r.end.copy()
    s[0, 1] = s[0, 0]
    e[0, 1] = s[0, 1] + inst.durations[0, 1]
    assert not validate(inst, None, s, e).ok

    # 2) put two operations on the same machine at the same time
    s, e = r.start.copy(), r.end.copy()
    m = inst.machines[0, 0]
    i, j = next((i, j) for i in range(1, inst.n_jobs) for j in range(inst.n_ops) if inst.machines[i, j] == m)
    shift = s[i, j] - s[0, 0]
    s[i, j:] -= shift
    e[i, j:] -= shift
    assert not validate(inst, None, s, e).ok

    # 3) report a makespan that is too short
    assert not validate(inst, None, r.start, r.end, r.makespan - 1).ok


def test_same_answer_every_time():
    """Greedy decoding is deterministic: the same instance gives the same schedule."""
    case = dynamic_cases(10, 1)[0]
    a = run_method(PROPOSED, case, n=10, dynamic=True)
    b = run_method(PROPOSED, case, n=10, dynamic=True)
    assert a.makespan == b.makespan
    assert np.array_equal(a.start, b.start)


@pytest.mark.parametrize("kind", ["static", "dynamic"])
def test_saved_results_come_from_these_models(kind):
    """Rerunning the committed models reproduces the makespans in results/*/runs.csv exactly."""
    saved = _saved(kind)
    sizes = (4, 6, 8, 10, 12) if kind == "static" else (6, 8, 10)
    for n in sizes:
        cases = static_cases(n, 3) if kind == "static" else dynamic_cases(n, 3)
        for idx, case in enumerate(cases):
            r = run_method(PROPOSED, case, n=n, dynamic=kind == "dynamic")
            assert r.makespan == saved[(n, idx)], f"{kind} {n}x{n} #{idx}"


def test_never_better_than_the_optimum():
    """No schedule can beat the proven optimum; if the model did, the simulator or the scoring
    would be wrong. It reaches the optimum on some small instances."""
    opt = pd.read_csv(ROOT / "results" / "static" / "opt.csv").set_index(["size", "idx"]).opt
    hits = 0
    for idx, case in enumerate(static_cases(4, 30)):
        r = run_method(PROPOSED, case, n=4, dynamic=False)
        assert r.makespan >= opt[(4, idx)]
        hits += r.makespan == opt[(4, idx)]
    assert hits > 0


def test_beats_the_rules_on_average():
    """On 50 static 6x6 test instances the model's mean makespan is below the best rules' (MPTR,
    MPSR) and below random dispatching: the claim the paper's static results rest on."""
    ms = {m: [] for m in (PROPOSED, "MPTR", "MPSR", "Random")}
    for case in static_cases(6, 50):
        for m in ms:
            ms[m].append(run_method(m, case, n=6, dynamic=False).makespan)
    mean = {m: np.mean(v) for m, v in ms.items()}
    assert mean[PROPOSED] < min(mean["MPTR"], mean["MPSR"], mean["Random"]), mean


def test_runs_on_a_size_it_never_saw():
    """The 10x10 model schedules a 20x15 instance (it has no fixed input size), and the result is
    feasible and no shorter than the simple lower bound (the busiest machine's total work)."""
    inst = generate_instance(20, 15, make_rng(31337), 1, 10, name="20x15-unseen")
    r = run_model("10x10", inst, None)
    validate(inst, None, r.start, r.end, r.makespan).raise_if_invalid()
    load = max(inst.durations[inst.machines == m].sum() for m in range(inst.n_machines))
    assert r.makespan >= max(load, inst.durations.sum(axis=1).max())


def test_does_not_peek_at_the_future():
    """In the dynamic shop the model may only use what has happened so far. Change everything
    after time T (later arrivals pushed back, later breakdowns removed, the repair times of
    breakdowns still running at T changed) and every decision taken before T stays the same."""
    T = 40
    changed_later = 0
    for case in dynamic_cases(8, 5):
        tr = case.trace
        a = run_model("6x6", case.instance, tr)
        arrivals = np.where(tr.arrivals >= T, tr.arrivals + 25, tr.arrivals)
        starts, durs = [], []
        for s, d in zip(tr.bd_start, tr.bd_dur):
            keep = s < T
            d2 = d[keep].copy()
            running = s[keep] + d2 > T          # still under repair at T: the end is not known yet
            d2[running] += 7
            starts.append(s[keep].copy())
            durs.append(d2)
        b = run_model("6x6", case.instance, EventTrace(arrivals, starts, durs))
        before = a.start < T
        assert np.array_equal(a.start[before], b.start[before]), case.instance.name
        changed_later += not np.array_equal(a.start, b.start)
    assert changed_later > 0   # the changes did reach the schedules: the test is not vacuous
