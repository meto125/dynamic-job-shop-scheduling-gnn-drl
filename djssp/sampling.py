"""The trained model as a schedule generator: best of K sampled schedules (decision P1).

Not in the paper. GA and TS win by building whole schedules and keeping the best one; this
gives the model the same look-ahead. At each re-planning point (the first decision, then every
new arrival or breakdown, exactly as for GA/TS, decision R2) the model plays out the rest of the
known work K + 1 times on a *sanitized copy* of the shop: once greedily and K times sampling
from its policy. The copy holds only what the scheduler may know (decision B3/F3):

* jobs that have not arrived are pushed out of reach (they never enter the graph);
* future breakdowns are removed;
* a machine under repair comes back at now + ceil(max(E[R] - elapsed, 1)), E[R] = (1 + high) / 2;
* a running operation ends at start + p + downtime so far (+ the estimated rest of the current
  outage), never at its true end.

The copy with the earliest finish of the known work wins; its machine orders are executed by the
same plan executor as GA/TS (``run_replanning``) until the next event. In a static instance there
is one plan, and the executed schedule equals the winning roll-out exactly.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from .features import GraphBuilder, collate
from .instances import EventTrace
from .sim import UNSCHEDULED, Simulator

FAR = 10**9          # arrival time given to jobs the scheduler has not seen yet


def sanitized_copy(sim: Simulator, expected_repair: float) -> Simulator:
    """A copy of ``sim`` that contains only public information (see the module docstring)."""
    c = copy.deepcopy(sim)
    now = c.now
    ptr = [int(p) for p in c._m_bd_ptr]
    c._bd_start = [s[:k] for s, k in zip(c._bd_start, ptr)]
    c._bd_dur = [d[:k] for d, k in zip(c._bd_dur, ptr)]
    arr = c.arrivals.copy()
    arr[~c.arrived] = FAR
    c.arrivals = arr
    c._arr_order = np.argsort(arr, kind="stable")
    c._arr_ptr = int(c.arrived.sum())
    c.trace = EventTrace(arr, [np.asarray(s, np.int64) for s in c._bd_start],
                         [np.asarray(d, np.int64) for d in c._bd_dur])
    for m in np.flatnonzero(c.m_down):
        elapsed = now - int(c.m_down_start[m])
        c._m_down_until[m] = now + int(math.ceil(max(expected_repair - elapsed, 1.0)))
    for m in np.flatnonzero(c.m_job >= 0):
        i = int(c.m_job[m])
        j = int(c.next_op[i]) - 1
        end = int(c.start[i, j] + c.durations[i, j] + c.dt_done[i, j])
        if c.m_down[m]:
            end += int(c._m_down_until[m] - c.m_down_start[m])
        c._end[i, j] = end
    return c


@torch.no_grad()
def plan_with_model(model, sim: Simulator, expected_repair: float, *, samples: int,
                    rng: np.random.Generator, builder_kw: dict | None = None) -> tuple[list[list[int]], float]:
    """Best of 1 greedy + ``samples`` sampled roll-outs of the known work.

    Returns the winner's machine orders (operations not started in ``sim``) and its finish time
    of the known work."""
    model.eval()
    base = sanitized_copy(sim, expected_repair)
    known = base.arrived.copy()
    O = base.O
    sims = [base] + [copy.deepcopy(base) for _ in range(samples)]
    builders = [GraphBuilder(s, **(builder_kw or {})) for s in sims]

    def finished(s: Simulator) -> bool:
        return s.done or bool(np.all(s.next_op[known] == O))

    active = [k for k in range(len(sims)) if not finished(sims[k])]
    while active:
        obs = [builders[k].build(sims[k])[0] for k in active]
        out = model(collate(obs))
        counts = torch.bincount(out.action_batch, minlength=len(active)).tolist()
        logps = out.log_probs.split(counts)
        still = []
        for n, k in enumerate(active):
            lp = logps[n]
            if k == 0:
                pos = int(torch.argmax(lp))
            else:
                p = lp.double().exp().numpy()
                c = np.cumsum(p)
                pos = min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(p) - 1)
            sims[k].step(int(obs[n].action_op[pos]))
            if not finished(sims[k]):
                still.append(k)
        active = still

    finish = [float(s._end[known, -1].max()) for s in sims]
    best = sims[int(np.argmin(finish))]
    todo = np.flatnonzero((sim.status.ravel() == UNSCHEDULED) & (best.start.ravel() >= 0))
    order = todo[np.argsort(best.start.ravel()[todo], kind="stable")]
    mach = best.machines.ravel()[order]
    orders = [[int(op) for op in order[mach == m]] for m in range(sim.M)]
    return orders, min(finish)


def model_planner(model, *, samples: int, seed: int = 0, builder_kw: dict | None = None):
    """A ``planner(sim, expected_repair, n_replans)`` for ``run_replanning``."""
    def planner(sim: Simulator, expected_repair: float, n_replans: int) -> list[list[int]]:
        rng = np.random.default_rng((seed, n_replans))
        return plan_with_model(model, sim, expected_repair, samples=samples, rng=rng,
                               builder_kw=builder_kw)[0]

    return planner
