"""Problem instances, seeding, dynamic event traces and benchmark parsers.

Seeding: every instance is identified by a tuple of integer keys (for example
``(base_seed, n_jobs, n_machines, index)``). The instance is drawn from the stream
``keys + (0,)`` and its event trace (arrivals and breakdowns) from ``keys + (1,)``,
so every method sees the same events for the same instance (SPEC §2.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

STREAM_INSTANCE = 0
STREAM_TRACE = 1


def make_rng(*keys: int) -> np.random.Generator:
    """A generator seeded from a tuple of non-negative integers."""
    return np.random.default_rng(np.random.SeedSequence([int(k) for k in keys]))


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------


@dataclass
class Instance:
    """A classical job shop: job i visits machines[i, j] for durations[i, j] time units."""

    machines: np.ndarray
    durations: np.ndarray
    name: str = ""
    high: int | None = None  # scale used by the features (F5/F6); default: max duration

    def __post_init__(self) -> None:
        self.machines = np.ascontiguousarray(self.machines, dtype=np.int64)
        self.durations = np.ascontiguousarray(self.durations, dtype=np.int64)
        if self.machines.shape != self.durations.shape or self.machines.ndim != 2:
            raise ValueError("machines and durations must be equal-shape 2-D arrays")
        if self.high is None:
            self.high = int(self.durations.max())

    @property
    def n_jobs(self) -> int:
        return self.machines.shape[0]

    @property
    def n_ops(self) -> int:
        """Operations per job."""
        return self.machines.shape[1]

    @property
    def n_machines(self) -> int:
        return int(self.machines.max()) + 1

    @property
    def size(self) -> str:
        return f"{self.n_jobs}x{self.n_machines}"


def generate_instance(n_jobs: int, n_machines: int, rng: np.random.Generator,
                      low: int = 1, high: int = 10, name: str = "") -> Instance:
    """|M| operations per job, one per machine in a random order; p ~ U{low..high}."""
    machines = np.stack([rng.permutation(n_machines) for _ in range(n_jobs)])
    durations = rng.integers(low, high + 1, size=(n_jobs, n_machines))
    return Instance(machines, durations, name=name, high=high)


# ---------------------------------------------------------------------------
# Event traces (dynamic setting)
# ---------------------------------------------------------------------------


@dataclass
class EventTrace:
    """Job arrival times and, per machine, pre-sampled breakdowns (start, duration).

    Breakdowns on one machine are sorted and never overlap: machine m is down on
    [bd_start[m][k], bd_start[m][k] + bd_dur[m][k]).
    """

    arrivals: np.ndarray
    bd_start: list[np.ndarray] = field(default_factory=list)
    bd_dur: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.arrivals = np.asarray(self.arrivals, dtype=np.int64)
        self.bd_start = [np.asarray(a, dtype=np.int64) for a in self.bd_start]
        self.bd_dur = [np.asarray(a, dtype=np.int64) for a in self.bd_dur]

    @staticmethod
    def static(n_jobs: int, n_machines: int) -> "EventTrace":
        empty = [np.zeros(0, dtype=np.int64) for _ in range(n_machines)]
        return EventTrace(np.zeros(n_jobs, dtype=np.int64), empty, [e.copy() for e in empty])

    @property
    def has_breakdowns(self) -> bool:
        return any(len(s) for s in self.bd_start)

    def without_breakdowns(self) -> "EventTrace":
        """Same arrivals, no breakdowns (for the breakdown-cost metric, R1)."""
        m = len(self.bd_start)
        empty = [np.zeros(0, dtype=np.int64) for _ in range(m)]
        return EventTrace(self.arrivals.copy(), empty, [e.copy() for e in empty])


def arrival_mean_gap(n_jobs: int, n_machines: int, high: int) -> float:
    """Decision A1: mean inter-arrival time beta = (|M| * high) / (|J| * 2)."""
    return (n_machines * high) / (n_jobs * 2)


def sample_arrivals(n_jobs: int, mean_gap: float, rng: np.random.Generator) -> np.ndarray:
    """First arrival at 0, then rounded exponential gaps; slots go to jobs in random order (A2)."""
    gaps = np.rint(rng.exponential(mean_gap, size=n_jobs - 1)).astype(np.int64)
    slots = np.concatenate([[0], np.cumsum(gaps)]).astype(np.int64)
    order = rng.permutation(n_jobs)
    arrivals = np.empty(n_jobs, dtype=np.int64)
    arrivals[order] = slots
    return arrivals


def sample_breakdowns(horizon: int, prob: float, repair_low: int, repair_high: int,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One machine's breakdowns on [0, horizon) (decisions B1, B4).

    At every integer step where the machine is up it fails with probability
    ``prob``; the repair takes U{repair_low..repair_high} steps; it cannot fail
    while under repair. The number of up steps before a failure is
    Geometric(prob) - 1, which is the same process as a Bernoulli draw per step.
    """
    starts: list[int] = []
    durs: list[int] = []
    if prob > 0:
        t = 0
        while True:
            t += int(rng.geometric(prob)) - 1
            if t >= horizon:
                break
            d = int(rng.integers(repair_low, repair_high + 1))
            starts.append(t)
            durs.append(d)
            t += d
    return np.asarray(starts, dtype=np.int64), np.asarray(durs, dtype=np.int64)


def generate_trace(inst: Instance, rng: np.random.Generator, *, arrivals: bool = True,
                   breakdowns: bool = True, breakdown_prob: float = 0.01, high: int | None = None,
                   repair_low: int = 1, repair_high: int | None = None,
                   mean_gap: float | None = None, horizon_factor: float = 20.0) -> EventTrace:
    high = inst.high if high is None else high
    repair_high = high if repair_high is None else repair_high
    J, M = inst.n_jobs, inst.n_machines
    if arrivals and J > 1:
        gap = arrival_mean_gap(J, M, high) if mean_gap is None else mean_gap
        arr = sample_arrivals(J, gap, rng)
    else:
        arr = np.zeros(J, dtype=np.int64)
    starts, durs = [], []
    horizon = int(horizon_factor * int(inst.durations.sum()))
    for _ in range(M):
        if breakdowns:
            s, d = sample_breakdowns(horizon, breakdown_prob, repair_low, repair_high, rng)
        else:
            s, d = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        starts.append(s)
        durs.append(d)
    return EventTrace(arr, starts, durs)


# ---------------------------------------------------------------------------
# Seeded datasets
# ---------------------------------------------------------------------------


@dataclass
class Case:
    """One evaluation case: an instance, its event trace and its seed keys."""

    instance: Instance
    trace: EventTrace
    keys: tuple[int, ...]


def make_case(keys: Sequence[int], n_jobs: int, n_machines: int, *, low: int = 1, high: int = 10,
              dynamic: bool = False, dyn_kwargs: dict | None = None) -> Case:
    keys = tuple(int(k) for k in keys)
    inst = generate_instance(n_jobs, n_machines, make_rng(*keys, STREAM_INSTANCE), low, high,
                             name=f"{n_jobs}x{n_machines}-" + "-".join(map(str, keys)))
    if dynamic:
        trace = generate_trace(inst, make_rng(*keys, STREAM_TRACE), high=high, **(dyn_kwargs or {}))
    else:
        trace = EventTrace.static(n_jobs, n_machines)
    return Case(inst, trace, keys)


def make_dataset(base_seed: int, n_jobs: int, n_machines: int, count: int, *, low: int = 1,
                 high: int = 10, dynamic: bool = False, dyn_kwargs: dict | None = None) -> list[Case]:
    """``count`` cases with keys (base_seed, n_jobs, n_machines, index)."""
    return [make_case((base_seed, n_jobs, n_machines, i), n_jobs, n_machines, low=low, high=high,
                      dynamic=dynamic, dyn_kwargs=dyn_kwargs) for i in range(count)]


# ---------------------------------------------------------------------------
# Benchmark parsers
# ---------------------------------------------------------------------------


def _int_rows(text: str) -> list[list[int]]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rows.append([int(tok) for tok in line.split()])
        except ValueError:
            continue
    return rows


def parse_standard(text: str, name: str = "") -> Instance:
    """OR-Library / JSPLIB "standard" format: "n m", then n lines of m (machine, time) pairs, machines 0-based."""
    rows = _int_rows(text)
    n, m = rows[0][:2]
    machines = np.zeros((n, m), dtype=np.int64)
    durations = np.zeros((n, m), dtype=np.int64)
    flat = [v for row in rows[1:] for v in row]
    if len(flat) < 2 * n * m:
        raise ValueError(f"{name}: expected {2 * n * m} numbers, got {len(flat)}")
    arr = np.asarray(flat[: 2 * n * m], dtype=np.int64).reshape(n, m, 2)
    machines[:] = arr[:, :, 0]
    durations[:] = arr[:, :, 1]
    return Instance(machines, durations, name=name)


def parse_taillard(text: str, name: str = "") -> Instance:
    """Taillard format: "n m", then an n x m matrix of times, then an n x m matrix of 1-based machines."""
    rows = _int_rows(text)
    n, m = rows[0][:2]
    body = [r for r in rows[1:] if len(r) == m]
    if len(body) < 2 * n:
        raise ValueError(f"{name}: expected {2 * n} rows of {m} numbers")
    durations = np.asarray(body[:n], dtype=np.int64)
    machines = np.asarray(body[n:2 * n], dtype=np.int64) - 1
    return Instance(machines, durations, name=name)


def load_benchmark(path: str | Path, fmt: str = "standard") -> Instance:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    parser = parse_standard if fmt == "standard" else parse_taillard
    return parser(text, name=path.stem)
