"""Priority dispatching rules (SPEC §6, §8), run in the same simulator at the same decision points.

Each rule picks one of the legal operations by a primary key. Tie-breaking
(decisions P1, P2): FIFO and LIFO break ties by job arrival time, then job
index; every other rule breaks ties by the lowest job index. Rules see only
nominal processing times, never future breakdowns.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..instances import EventTrace, Instance
from ..sim import Simulator, run_policy

PAPER_PDRS = ["FIFO", "LIFO", "SPT", "LPT", "STPT", "LTPT", "LPTR", "MPTR", "LPSR", "MPSR"]
ALL_RULES = PAPER_PDRS + ["CR"]
DUE_DATE_FACTOR = 1.5  # SPEC §8: d_j = r_j + 1.5 * sum_j p_ij


def due_dates(sim: Simulator, factor: float = DUE_DATE_FACTOR) -> np.ndarray:
    return sim.arrivals + factor * sim.total_p


def _keys(rule: str, sim: Simulator, jobs: np.ndarray, due_factor: float) -> list[np.ndarray]:
    """Lexicographic keys (minimized) for the candidate jobs."""
    ops = sim.next_op[jobs]
    p = sim.durations[jobs, ops]
    arrival = sim.arrivals[jobs]
    if rule in ("FIFO", "LIFO"):
        ready = sim.ready_time[jobs]
        primary = ready if rule == "FIFO" else -ready
        return [primary, arrival, jobs]
    if rule == "SPT":
        return [p, jobs]
    if rule == "LPT":
        return [-p, jobs]
    if rule in ("STPT", "LTPT"):
        tot = sim.total_p[jobs]
        return [tot if rule == "STPT" else -tot, jobs]
    if rule in ("LPTR", "MPTR", "CR"):
        # remaining processing time of the job, including this operation
        csum = np.cumsum(sim.durations[jobs][:, ::-1], axis=1)[:, ::-1]
        rem = csum[np.arange(len(jobs)), ops]
        if rule == "LPTR":
            return [rem, jobs]
        if rule == "MPTR":
            return [-rem, jobs]
        due = sim.arrivals[jobs] + due_factor * sim.total_p[jobs]
        return [(due - sim.now) / rem, jobs]
    if rule in ("LPSR", "MPSR"):
        rem_ops = sim.O - ops
        return [rem_ops if rule == "LPSR" else -rem_ops, jobs]
    raise KeyError(f"unknown rule {rule}")


def make_rule(rule: str, due_factor: float = DUE_DATE_FACTOR) -> Callable[[Simulator, np.ndarray], int]:
    rule = rule.upper()

    def choose(sim: Simulator, legal: np.ndarray) -> int:
        jobs = legal // sim.O
        keys = _keys(rule, sim, jobs, due_factor)
        best = np.lexsort(keys[::-1])[0]
        return int(legal[best])

    choose.__name__ = rule
    return choose


def run_rule(inst: Instance, trace: EventTrace | None, rule: str) -> Simulator:
    return run_policy(inst, trace, make_rule(rule))
