"""Event-driven job-shop simulator for the static and dynamic settings (SPEC §2).

The agent (or a dispatching rule) acts only at decision points: times where some
machine is idle and up and some ready operation needs it. An action starts one
such operation now (non-delay). After an action the simulator asks again at the
same time if another decision is possible; otherwise it advances to the next
event (completion, repair end, arrival, breakdown start), processing events at
the same time in the order of decision E1.

The breakdown trace is known to the simulator, so it computes each operation's
realized end when it starts. That end, and the repair end of a down machine, are
private: observations may only use the public state (status, start times, end
times of completed operations, whether a machine is down and for how long so far).
"""
from __future__ import annotations

import numpy as np

from .instances import EventTrace, Instance

UNSCHEDULED, IN_PROGRESS, COMPLETED = -1, 0, 1


class Simulator:
    def __init__(self, inst: Instance, trace: EventTrace | None = None):
        self.inst = inst
        self.J, self.O = inst.n_jobs, inst.n_ops
        self.M = inst.n_machines
        self.trace = trace if trace is not None else EventTrace.static(self.J, self.M)
        if len(self.trace.bd_start) == 0:
            self.trace = EventTrace(self.trace.arrivals,
                                    [np.zeros(0, np.int64)] * self.M, [np.zeros(0, np.int64)] * self.M)
        self.machines = inst.machines
        self.durations = inst.durations
        self.total_p = inst.durations.sum(axis=1)
        self.arrivals = self.trace.arrivals
        self._arr_order = np.argsort(self.arrivals, kind="stable")
        self._bd_start = [list(map(int, s)) for s in self.trace.bd_start]
        self._bd_dur = [list(map(int, d)) for d in self.trace.bd_dur]
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        J, O, M = self.J, self.O, self.M
        self.now = 0
        self.status = np.full((J, O), UNSCHEDULED, dtype=np.int8)
        self.start = np.full((J, O), -1, dtype=np.int64)
        self.end = np.full((J, O), -1, dtype=np.int64)        # public: set on completion
        self._end = np.full((J, O), -1, dtype=np.int64)       # private: realized end once started
        self.dt_done = np.zeros((J, O), dtype=np.int64)       # downtime already repaired during the op
        self.next_op = np.zeros(J, dtype=np.int64)            # first operation not yet started
        self.arrived = np.zeros(J, dtype=bool)
        self.job_ready = np.zeros(J, dtype=bool)              # next_op is ready (arrived, pred done)
        self.ready_time = np.full(J, -1, dtype=np.int64)      # when the job's next op became ready
        self.m_job = np.full(M, -1, dtype=np.int64)           # job running on each machine, -1 idle
        self.m_down = np.zeros(M, dtype=bool)
        self.m_down_start = np.full(M, -1, dtype=np.int64)
        self._m_down_until = np.full(M, -1, dtype=np.int64)   # private: repair end
        self._m_bd_ptr = np.zeros(M, dtype=np.int64)          # next breakdown not yet started
        self.m_last = np.full(M, -1, dtype=np.int64)          # flat id of the last op started
        self.pred_md = np.full(J * O, -1, dtype=np.int64)     # solved disjunctive predecessor
        self.succ_md = np.full(J * O, -1, dtype=np.int64)     # solved disjunctive successor
        self._arr_ptr = 0
        self.n_done = 0
        self.done = False
        self.n_decisions = 0
        self.repair_ends: list[tuple[int, int]] = []          # (time, machine) for recovery metrics
        self._process_events(0)
        self._advance_to_decision()

    @property
    def n_total(self) -> int:
        return self.J * self.O

    @property
    def makespan(self) -> int:
        return int(self.end.max()) if self.done else -1

    # ------------------------------------------------------------- decisions

    def legal_jobs(self) -> np.ndarray:
        """Jobs whose next operation is ready and whose machine is idle and up."""
        jobs = np.flatnonzero(self.job_ready)
        if jobs.size == 0:
            return jobs
        m = self.machines[jobs, self.next_op[jobs]]
        ok = (self.m_job[m] < 0) & ~self.m_down[m]
        return jobs[ok]

    def legal_actions(self) -> np.ndarray:
        """Flat operation ids (job * n_ops + op) that may start now."""
        jobs = self.legal_jobs()
        return jobs * self.O + self.next_op[jobs]

    def decision_possible(self) -> bool:
        return self.legal_jobs().size > 0

    def step(self, op_id: int) -> bool:
        """Start operation ``op_id`` now, then advance to the next decision point. Returns done."""
        if self.done:
            raise RuntimeError("episode is over")
        i, j = divmod(int(op_id), self.O)
        if not self.job_ready[i] or self.next_op[i] != j:
            raise ValueError(f"operation {op_id} is not ready")
        m = int(self.machines[i, j])
        if self.m_job[m] >= 0 or self.m_down[m]:
            raise ValueError(f"machine {m} is not available")
        self._start_op(i, j, m)
        self.n_decisions += 1
        self._advance_to_decision()
        return self.done

    def wait(self) -> bool:
        """Start nothing: advance to the next event time, then on to the next decision point.

        Used by planned-sequence executors (GA/TS in the dynamic setting) that may
        leave a machine idle. Returns done.
        """
        if self.done:
            raise RuntimeError("episode is over")
        t = self._next_event_time()
        if t is None:
            raise RuntimeError("no future event; waiting would deadlock")
        self.now = t
        self._process_events(t)
        self._advance_to_decision()
        return self.done

    # -------------------------------------------------------------- internals

    def _start_op(self, i: int, j: int, m: int) -> None:
        now = self.now
        self.status[i, j] = IN_PROGRESS
        self.start[i, j] = now
        # realized end: every breakdown that starts before the work is finished pauses it
        end = now + int(self.durations[i, j])
        starts, durs = self._bd_start[m], self._bd_dur[m]
        k = int(self._m_bd_ptr[m])
        while k < len(starts) and starts[k] < end:
            end += durs[k]
            k += 1
        self._end[i, j] = end
        self.m_job[m] = i
        self.job_ready[i] = False
        self.next_op[i] = j + 1
        op = i * self.O + j
        last = int(self.m_last[m])
        if last >= 0:
            self.pred_md[op] = last
            self.succ_md[last] = op
        self.m_last[m] = op

    def _next_event_time(self) -> int | None:
        cands = []
        busy = np.flatnonzero(self.m_job >= 0)
        if busy.size:
            jobs = self.m_job[busy]
            cands.append(int(self._end[jobs, self.next_op[jobs] - 1].min()))
        down = np.flatnonzero(self.m_down)
        if down.size:
            cands.append(int(self._m_down_until[down].min()))
        if self._arr_ptr < self.J:
            cands.append(int(self.arrivals[self._arr_order[self._arr_ptr]]))
        for m in range(self.M):
            k = int(self._m_bd_ptr[m])
            if k < len(self._bd_start[m]):
                cands.append(self._bd_start[m][k])
        return min(cands) if cands else None

    def _process_events(self, t: int) -> None:
        O = self.O
        # 1. completions
        for m in np.flatnonzero(self.m_job >= 0):
            i = int(self.m_job[m])
            j = int(self.next_op[i]) - 1
            if self._end[i, j] == t:
                self.status[i, j] = COMPLETED
                self.end[i, j] = t
                self.m_job[m] = -1
                self.n_done += 1
                if j + 1 < O:
                    self.job_ready[i] = True
                    self.ready_time[i] = t
        # 2. repair ends
        for m in np.flatnonzero(self.m_down):
            if self._m_down_until[m] == t:
                elapsed = t - int(self.m_down_start[m])
                if self.m_job[m] >= 0:
                    i = int(self.m_job[m])
                    self.dt_done[i, self.next_op[i] - 1] += elapsed
                self.m_down[m] = False
                self.m_down_start[m] = -1
                self._m_down_until[m] = -1
                self.repair_ends.append((t, int(m)))
        # 3. arrivals
        while self._arr_ptr < self.J and self.arrivals[self._arr_order[self._arr_ptr]] == t:
            i = int(self._arr_order[self._arr_ptr])
            self.arrived[i] = True
            self.job_ready[i] = True
            self.ready_time[i] = t
            self._arr_ptr += 1
        # 4. breakdown starts
        for m in range(self.M):
            k = int(self._m_bd_ptr[m])
            if k < len(self._bd_start[m]) and self._bd_start[m][k] == t:
                self.m_down[m] = True
                self.m_down_start[m] = t
                self._m_down_until[m] = t + self._bd_dur[m][k]
                self._m_bd_ptr[m] = k + 1

    def _advance_to_decision(self) -> None:
        while True:
            if self.n_done == self.n_total:
                self.done = True
                return
            if self.decision_possible():
                return
            t = self._next_event_time()
            if t is None:
                raise RuntimeError("simulation stalled with unfinished operations")
            self.now = t
            self._process_events(t)

    # ---------------------------------------------------------------- queries

    def downtime_so_far(self, i: int, j: int) -> int:
        """Downtime suffered by operation (i, j): repaired downtime plus the current outage if any."""
        dt = int(self.dt_done[i, j])
        if self.status[i, j] == IN_PROGRESS:
            m = int(self.machines[i, j])
            if self.m_down[m]:
                dt += self.now - int(self.m_down_start[m])
        return dt

    def schedule(self) -> tuple[np.ndarray, np.ndarray]:
        """(start, end) arrays of the realized schedule; complete once done."""
        return self.start.copy(), self.end.copy()


def run_policy(inst: Instance, trace: EventTrace | None, choose) -> Simulator:
    """Run ``choose(sim, legal_ops) -> op_id`` at every decision point until the end."""
    sim = Simulator(inst, trace)
    while not sim.done:
        legal = sim.legal_actions()
        sim.step(int(choose(sim, legal)))
    return sim
