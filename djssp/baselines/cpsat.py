"""OPT baseline with OR-Tools CP-SAT (SPEC §6.1): the standard interval model of Jm||Cmax.

This is the optimum over all schedules, not only non-delay ones, which matches
the paper's RSE definition. ``release`` adds job release dates (used for the
optional hindsight optimum of dynamic instances).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from ..instances import Instance


@dataclass
class CPSATResult:
    makespan: int
    optimal: bool
    lower_bound: int
    wall_time: float
    start: np.ndarray
    end: np.ndarray


def solve(inst: Instance, *, time_limit: float | None = None, workers: int = 8,
          release: np.ndarray | None = None, hint: np.ndarray | None = None,
          seed: int = 0) -> CPSATResult:
    J, O = inst.n_jobs, inst.n_ops
    p = inst.durations
    rel = np.zeros(J, dtype=np.int64) if release is None else np.asarray(release, dtype=np.int64)
    horizon = int(p.sum() + rel.max())
    model = cp_model.CpModel()
    starts = [[None] * O for _ in range(J)]
    ends = [[None] * O for _ in range(J)]
    per_machine: dict[int, list] = {}
    for i in range(J):
        for j in range(O):
            lo = int(rel[i]) if j == 0 else 0
            s = model.NewIntVar(lo, horizon, f"s{i}_{j}")
            e = model.NewIntVar(0, horizon, f"e{i}_{j}")
            iv = model.NewIntervalVar(s, int(p[i, j]), e, f"o{i}_{j}")
            starts[i][j], ends[i][j] = s, e
            per_machine.setdefault(int(inst.machines[i, j]), []).append(iv)
            if j > 0:
                model.Add(s >= ends[i][j - 1])
    for ivs in per_machine.values():
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "cmax")
    model.AddMaxEquality(cmax, [ends[i][O - 1] for i in range(J)])
    model.Minimize(cmax)
    if hint is not None:
        hs = hint
        for i in range(J):
            for j in range(O):
                model.AddHint(starts[i][j], int(hs[i, j]))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    t0 = time.perf_counter()
    status = solver.Solve(model)
    wall = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT found no solution for {inst.name} (status {solver.StatusName(status)})")
    s_arr = np.array([[solver.Value(starts[i][j]) for j in range(O)] for i in range(J)], dtype=np.int64)
    e_arr = s_arr + p
    return CPSATResult(int(solver.Value(cmax)), status == cp_model.OPTIMAL,
                       int(solver.BestObjectiveBound()), wall, s_arr, e_arr)
