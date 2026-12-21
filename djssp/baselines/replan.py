"""GA and TS in the dynamic setting (SPEC §6.2: "reschedule the problems once the environment changes").

* At the first decision point and whenever a new arrival or breakdown has happened, re-optimize
  the sequence of the unstarted operations of arrived jobs, holding started operations fixed
  (:meth:`SubProblem.from_sim`). A down machine is assumed back at now + the F3 estimate of the
  remaining repair; the true repair duration is never used.
* Execution follows the plan's machine orders: at each decision point, start the next planned
  operation of a free machine if it is ready; otherwise wait for the next event. Machines may
  therefore stay idle, unlike the PDRs and the RL policy.
* Budget per re-optimization: ``event_budget`` seconds (the experiment script splits the RL
  model's time per instance across events with a 50 ms floor, decision M2), or ``max_evals``
  schedule evaluations for deterministic runs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ..instances import EventTrace, Instance
from ..sim import Simulator
from .ga import genetic_algorithm
from .schedule import SubProblem
from .ts import tabu_search


@dataclass
class ReplanResult:
    sim: Simulator
    n_replans: int
    plan_time: float

    @property
    def makespan(self) -> int:
        return self.sim.makespan


class _EventWatch:
    """Detects new arrivals and breakdowns from the public simulator state only."""

    def __init__(self) -> None:
        self.n_arrived = -1
        self.down_seen: set[tuple[int, int]] = set()
        self.n_unseen = 0

    def changed(self, sim: Simulator) -> bool:
        changed = False
        n_arr = int(sim.arrived.sum())
        if n_arr != self.n_arrived:
            self.n_arrived = n_arr
            changed = True
        down = {(int(m), int(sim.m_down_start[m])) for m in range(sim.M) if sim.m_down[m]}
        new = down - self.down_seen
        if new:
            self.down_seen |= new
            changed = True
        # a breakdown that started and ended between two decision points shows only as a repair end
        occurred = len(sim.repair_ends) + len(down)
        known = len(self.down_seen) + self.n_unseen
        if occurred > known:
            self.n_unseen += occurred - known
            changed = True
        return changed


def run_replanning(inst: Instance, trace: EventTrace | None, method: str = "ts", *,
                   event_budget: float | None = 0.05, max_evals: int | None = None,
                   decoder: str | None = None, expected_repair: float | None = None,
                   high: float | None = None, seed: int = 0, total_budget: float | None = None,
                   expected_replans: int = 1, planner=None, **search_kw) -> ReplanResult:
    """``total_budget`` (seconds), if given, replaces ``event_budget``: each re-plan gets the
    search time still left divided by the re-plans still expected (at least one), so the
    searches never use more than ``total_budget`` in all. Once it is spent, a re-plan returns
    its starting point (decision M3). ``method="model"`` takes the plans from
    ``planner(sim, expected_repair, n_replans) -> machine orders`` instead (djssp/sampling.py)."""
    method = method.lower()
    if method not in ("ts", "ga", "model"):
        raise ValueError(f"unknown method {method}")
    if method == "model" and planner is None:
        raise ValueError("method 'model' needs a planner")
    if decoder is None:   # decision M1b: TS semi-active, GA non-delay
        decoder = "semiactive" if method == "ts" else "nondelay"
    high = float(inst.high if high is None else high)
    er = (1.0 + high) / 2.0 if expected_repair is None else float(expected_repair)
    sim = Simulator(inst, trace)
    watch = _EventWatch()
    plan: list[list[int]] = [[] for _ in range(sim.M)]
    ptr = [0] * sim.M
    n_replans = 0
    plan_time = 0.0
    while not sim.done:
        changed = watch.changed(sim)
        if changed and method == "model":
            t0 = time.perf_counter()
            plan = planner(sim, er, n_replans)
            ptr = [0] * sim.M
            n_replans += 1
            plan_time += time.perf_counter() - t0
        elif changed:
            t0 = time.perf_counter()
            P = SubProblem.from_sim(sim, er)
            limit = event_budget
            if total_budget is not None:
                limit = max(0.0, total_budget - plan_time) / max(1, expected_replans - n_replans)
            kw = dict(time_limit=limit, max_evals=max_evals, decoder=decoder,
                      seed=seed + 7919 * n_replans, **search_kw)
            res = tabu_search(P, **kw) if method == "ts" else genetic_algorithm(P, **kw)
            plan = [list(o) for o in res.schedule.orders]
            ptr = [0] * sim.M
            n_replans += 1
            plan_time += time.perf_counter() - t0
        legal = set(int(a) for a in sim.legal_actions())
        moved = False
        for m in range(sim.M):
            if ptr[m] < len(plan[m]) and plan[m][ptr[m]] in legal:
                op = plan[m][ptr[m]]
                ptr[m] += 1
                sim.step(op)
                moved = True
                break
        if not moved:
            sim.wait()
    return ReplanResult(sim, n_replans, plan_time)
