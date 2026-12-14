"""Build step 1: instances and event traces."""
import numpy as np

from djssp.instances import (
    EventTrace, arrival_mean_gap, generate_instance, make_case, make_dataset, make_rng,
    parse_standard, parse_taillard, sample_arrivals, sample_breakdowns,
)


def test_instance_shape_and_ranges():
    inst = generate_instance(6, 6, make_rng(1), low=1, high=10)
    assert inst.machines.shape == (6, 6) and inst.durations.shape == (6, 6)
    assert inst.durations.min() >= 1 and inst.durations.max() <= 10
    for row in inst.machines:  # each job visits every machine exactly once
        assert sorted(row.tolist()) == list(range(6))
    assert inst.high == 10


def test_same_seed_same_instance_and_trace():
    a = make_case((7, 10, 10, 3), 10, 10, dynamic=True)
    b = make_case((7, 10, 10, 3), 10, 10, dynamic=True)
    assert np.array_equal(a.instance.machines, b.instance.machines)
    assert np.array_equal(a.instance.durations, b.instance.durations)
    assert np.array_equal(a.trace.arrivals, b.trace.arrivals)
    for m in range(10):
        assert np.array_equal(a.trace.bd_start[m], b.trace.bd_start[m])
        assert np.array_equal(a.trace.bd_dur[m], b.trace.bd_dur[m])
    c = make_case((7, 10, 10, 4), 10, 10, dynamic=True)
    assert not np.array_equal(a.instance.durations, c.instance.durations)


def test_static_and_dynamic_share_the_instance():
    s = make_case((5, 6, 6, 0), 6, 6, dynamic=False)
    d = make_case((5, 6, 6, 0), 6, 6, dynamic=True)
    assert np.array_equal(s.instance.durations, d.instance.durations)
    assert not s.trace.has_breakdowns and (s.trace.arrivals == 0).all()


def test_arrival_gap_mean():
    beta = arrival_mean_gap(10, 10, 10)
    assert beta == 5.0
    rng = make_rng(11)
    gaps = []
    for _ in range(1000):
        arr = np.sort(sample_arrivals(11, beta, rng))
        assert arr[0] == 0
        gaps.extend(np.diff(arr).tolist())
    gaps = np.asarray(gaps)
    assert len(gaps) == 10_000
    # rounding an exponential with mean 5 keeps the mean within ~0.1
    assert abs(gaps.mean() - beta) < 0.25


def test_breakdown_frequency_and_repair_range():
    rng = make_rng(12)
    up_steps = 0
    failures = 0
    horizon = 200_000
    starts, durs = sample_breakdowns(horizon, 0.01, 1, 10, rng)
    failures = len(starts)
    up_steps = horizon - int(np.minimum(starts + durs, horizon).sum() - starts.sum())
    rate = failures / up_steps
    assert abs(rate - 0.01) < 0.001
    assert durs.min() >= 1 and durs.max() <= 10
    assert set(np.unique(durs).tolist()) == set(range(1, 11))
    # breakdowns never overlap and the machine cannot fail while under repair
    assert (starts[1:] >= starts[:-1] + durs[:-1]).all()


def test_trace_is_long_enough():
    case = make_case((3, 10, 10, 0), 10, 10, dynamic=True)
    horizon = 20 * case.instance.durations.sum()
    last = max(s[-1] for s in case.trace.bd_start if len(s))
    assert last < horizon and last > horizon * 0.8


def test_dataset_keys_distinct():
    ds = make_dataset(1, 4, 4, 5)
    assert len({c.keys for c in ds}) == 5


def test_parsers():
    std = """# comment
    2 2
    0 3 1 2
    1 4 0 1
    """
    inst = parse_standard(std, "toy")
    assert inst.machines.tolist() == [[0, 1], [1, 0]]
    assert inst.durations.tolist() == [[3, 2], [4, 1]]
    tai = """2 2
    3 2
    4 1
    1 2
    2 1
    """
    inst2 = parse_taillard(tai, "toy")
    assert inst2.machines.tolist() == inst.machines.tolist()
    assert inst2.durations.tolist() == inst.durations.tolist()


def test_without_breakdowns_keeps_arrivals():
    case = make_case((9, 6, 6, 1), 6, 6, dynamic=True)
    nb = case.trace.without_breakdowns()
    assert np.array_equal(nb.arrivals, case.trace.arrivals)
    assert not nb.has_breakdowns
    assert isinstance(EventTrace.static(3, 3), EventTrace)
