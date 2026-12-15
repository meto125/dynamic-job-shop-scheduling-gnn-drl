"""Tabu search baseline (SPEC §6.2), textbook version: the paper gives no details.

* Start from the best PDR solution on the (sub-)problem.
* Neighbourhood N5: swap the first two or the last two operations of each block of a
  critical path (:func:`~djssp.baselines.schedule.n5_moves`).
* Tabu list: the swapped operation pairs of the last ``tenure`` (10) moves; a tabu move is
  allowed only if it gives a new best makespan (aspiration). If every move is tabu, the best
  one is taken anyway; if no move changes the schedule, a random adjacent swap on a random
  machine perturbs the current solution (decision TS2).
* Solutions are machine orders. ``decoder="semiactive"`` (default, decision M1b) evaluates
  them directly (longest path). ``"nondelay"`` (the SPEC's M1) turns a neighbour's machine
  orders into priorities (its semi-active start times) and decodes the non-delay schedule the
  simulator would build; most N5 swaps then have no effect, and on 100 random 6x6 instances
  TS ends 4.4% above OPT instead of 0.4% (results/step10_search_check.md; paper: 0.64%).
* Stops at ``time_limit`` seconds or after ``max_evals`` schedule evaluations, whichever comes
  first; the starting PDR solution is always computed (decision M3).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..instances import Instance
from .schedule import (EPS, Schedule, SubProblem, best_pdr, critical_blocks, decode_nondelay,
                       decode_orders, n5_moves, to_arrays)


@dataclass
class SearchResult:
    makespan: float
    schedule: Schedule
    evals: int
    iterations: int
    wall_time: float
    start_rule: str = ""


def _evaluate(P: SubProblem, orders: list[list[int]], decoder: str) -> Schedule | None:
    semi = decode_orders(P, orders)
    if semi is None or decoder == "semiactive":
        return semi
    return decode_nondelay(P, semi.start)


def tabu_search(P: SubProblem, *, time_limit: float | None = None, max_evals: int | None = None,
                tenure: int = 10, decoder: str = "semiactive", seed: int = 0,
                initial: Schedule | None = None) -> SearchResult:
    if decoder not in ("nondelay", "semiactive"):
        raise ValueError(f"unknown decoder {decoder}")
    t0 = time.perf_counter()
    deadline = None if time_limit is None else t0 + time_limit
    rng = np.random.default_rng(seed)
    rule = ""
    if initial is None:
        rule, initial = best_pdr(P)
    cur = initial
    best = cur
    tabu: deque[frozenset] = deque(maxlen=tenure)
    evals = iters = 0

    def out_of_budget() -> bool:
        return ((max_evals is not None and evals >= max_evals)
                or (deadline is not None and time.perf_counter() >= deadline))

    while P.n_remaining > 1 and not out_of_budget():
        iters += 1
        cands = []
        cur_key = cur.key()
        for u, v in n5_moves(critical_blocks(P, cur)):
            if out_of_budget():
                break
            m = P.mach[u // P.O][u % P.O]
            orders = [list(o) for o in cur.orders]
            i = orders[m].index(u)
            orders[m][i], orders[m][i + 1] = v, u
            S = _evaluate(P, orders, decoder)
            evals += 1
            if S is None or S.key() == cur_key:
                continue
            cands.append((S.cmax, frozenset((u, v)) in tabu, frozenset((u, v)), S))
        if out_of_budget() and not cands:
            break
        allowed = [c for c in cands if not c[1] or c[0] < best.cmax - EPS]
        pick = min(allowed or cands, key=lambda c: c[0]) if cands else None
        if pick is None:
            # no effective N5 move: perturb with a random adjacent swap (decision TS2)
            ms = [m for m, o in enumerate(cur.orders) if len(o) >= 2]
            if not ms:
                break
            m = int(rng.choice(ms))
            orders = [list(o) for o in cur.orders]
            i = int(rng.integers(len(orders[m]) - 1))
            orders[m][i], orders[m][i + 1] = orders[m][i + 1], orders[m][i]
            S = _evaluate(P, orders, decoder)
            evals += 1
            if S is not None:
                cur = S
            continue
        cur = pick[3]
        tabu.append(pick[2])
        if cur.cmax < best.cmax - EPS:
            best = cur
    return SearchResult(best.cmax, best, evals, iters, time.perf_counter() - t0, rule)


def solve_ts(inst: Instance, **kw) -> tuple[SearchResult, np.ndarray, np.ndarray]:
    """Static TS on a whole instance; returns the result and (start, end) arrays."""
    res = tabu_search(SubProblem.from_instance(inst), **kw)
    start, end = to_arrays(res.schedule, inst.n_jobs, inst.n_ops)
    return res, start, end
