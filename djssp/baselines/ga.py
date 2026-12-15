"""Genetic algorithm baseline (SPEC §6.2), textbook version: the paper gives no details.

* Encoding: operation-based job-repetition sequence (decision M1), decoded by
  :func:`~djssp.baselines.schedule.decode_sequence`: non-delay by default (M1), or semi-active.
  Non-delay is the better choice at short budgets (decision M1b).
* Population 50, random initial sequences (decision GA1), tournament selection of size 3,
  job-order crossover (JOX) on every pair, swap mutation with probability 0.1 per child,
  elitism of 2, generational replacement.
* Stops at ``time_limit`` seconds or after ``max_evals`` evaluations; the initial population
  is always evaluated in full (decision M3).
"""
from __future__ import annotations

import time

import numpy as np

from ..instances import Instance
from .schedule import EPS, SubProblem, decode_sequence, to_arrays
from .ts import SearchResult


def _jox(a: list[int], b: list[int], keep: set[int]) -> list[int]:
    """Job-order crossover: positions of the jobs in ``keep`` come from ``a``; the other
    positions take the remaining jobs in the order they appear in ``b``."""
    fill = iter([j for j in b if j not in keep])
    return [j if j in keep else next(fill) for j in a]


def genetic_algorithm(P: SubProblem, *, time_limit: float | None = None, max_evals: int | None = None,
                      pop_size: int = 50, tournament: int = 3, mutation: float = 0.1, elite: int = 2,
                      decoder: str = "nondelay", seed: int = 0,
                      seeds: list[list[int]] | None = None) -> SearchResult:
    """``seeds``: optional sequences placed in the initial population (unused in the static runs)."""
    t0 = time.perf_counter()
    deadline = None if time_limit is None else t0 + time_limit
    rng = np.random.default_rng(seed)
    base = [j for j in range(P.J) for _ in range(P.O - P.first[j])]
    evals = 0

    def fitness(seq):
        nonlocal evals
        evals += 1
        return decode_sequence(P, seq, decoder)

    pop = [list(s) for s in (seeds or [])][:pop_size]
    while len(pop) < pop_size:
        s = base[:]
        rng.shuffle(s)
        pop.append(s)
    scheds = [fitness(s) for s in pop]
    order = sorted(range(pop_size), key=lambda i: scheds[i].cmax)
    best_seq, best = pop[order[0]], scheds[order[0]]
    gens = 0
    jobs = sorted(set(base))

    def out_of_budget() -> bool:
        return ((max_evals is not None and evals >= max_evals)
                or (deadline is not None and time.perf_counter() >= deadline))

    def select() -> list[int]:
        idx = rng.integers(pop_size, size=tournament)
        return pop[min(idx, key=lambda i: scheds[i].cmax)]

    while len(jobs) > 1 and not out_of_budget():
        gens += 1
        new_pop = [pop[i] for i in order[:elite]]
        new_sched = [scheds[i] for i in order[:elite]]
        while len(new_pop) < pop_size and not out_of_budget():
            a, b = select(), select()
            keep = {j for j in jobs if rng.random() < 0.5}
            for child in (_jox(a, b, keep), _jox(b, a, keep)):
                if len(new_pop) >= pop_size:
                    break
                if rng.random() < mutation:
                    x, y = rng.integers(len(child), size=2)
                    child[x], child[y] = child[y], child[x]
                new_pop.append(child)
                new_sched.append(fitness(child))
        if len(new_pop) < pop_size:   # budget ran out mid-generation: keep the best so far
            for S, s in zip(new_sched, new_pop):
                if S.cmax < best.cmax - EPS:
                    best, best_seq = S, s
            break
        pop, scheds = new_pop, new_sched
        order = sorted(range(pop_size), key=lambda i: scheds[i].cmax)
        if scheds[order[0]].cmax < best.cmax - EPS:
            best, best_seq = scheds[order[0]], pop[order[0]]
    res = SearchResult(best.cmax, best, evals, gens, time.perf_counter() - t0)
    res.sequence = best_seq
    return res


def solve_ga(inst: Instance, **kw) -> tuple[SearchResult, np.ndarray, np.ndarray]:
    res = genetic_algorithm(SubProblem.from_instance(inst), **kw)
    start, end = to_arrays(res.schedule, inst.n_jobs, inst.n_ops)
    return res, start, end
