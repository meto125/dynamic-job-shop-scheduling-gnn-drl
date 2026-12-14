"""Build step 4: CP-SAT optimum."""
from pathlib import Path

import pytest

from djssp.baselines import cpsat
from djssp.baselines.pdr import PAPER_PDRS, run_rule
from djssp.instances import load_benchmark, make_dataset
from djssp.validate import validate

BENCH = Path(__file__).resolve().parents[1] / "data" / "benchmarks" / "instances"


@pytest.mark.parametrize("name,opt", [("ft06", 55), ("la01", 666), ("ft10", 930)])
def test_known_optima(name, opt):
    inst = load_benchmark(BENCH / name)
    res = cpsat.solve(inst)
    assert res.optimal and res.makespan == opt
    assert validate(inst, None, res.start, res.end, res.makespan).ok


def test_opt_not_worse_than_best_pdr():
    for case in make_dataset(41, 6, 6, 30):
        res = cpsat.solve(case.instance)
        assert res.optimal
        best = min(run_rule(case.instance, None, r).makespan for r in PAPER_PDRS)
        assert res.makespan <= best


def test_release_dates_respected():
    case = make_dataset(42, 4, 4, 1)[0]
    rel = [0, 5, 9, 20]
    res = cpsat.solve(case.instance, release=rel)
    assert all(res.start[i, 0] >= rel[i] for i in range(4))
