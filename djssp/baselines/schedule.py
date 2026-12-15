"""Fast schedule decoding for the search baselines GA and TS (SPEC §6.2).

The simulator is exact but slow for a search loop, so GA and TS evaluate their
candidates with the decoders here, on a :class:`SubProblem`: the operations not
yet started, the time each job's next operation can start (``jr``) and the time
each machine becomes free (``mr``). In the static setting that is the whole
instance from time 0. In the dynamic setting it is built from the public
simulator state (:meth:`SubProblem.from_sim`), with a down machine assumed back
after the F3 estimate of the remaining repair, never the true one.

Decoders:

* :func:`decode_nondelay` builds the non-delay schedule the simulator would
  produce when every decision picks the lowest-priority-key operation among
  those that can start now (decision M1). Tests check that it matches the
  simulator exactly, for random priorities and for every PDR.
* :func:`decode_sequence` reads a job-repetition sequence (the GA encoding):
  the k-th occurrence of job j stands for job j's k-th remaining operation.
* :func:`decode_orders` builds the semi-active schedule of given machine orders
  (longest path), used for TS neighbours.

Operation ids are flat: ``job * n_ops + op``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..instances import Instance
from ..sim import IN_PROGRESS, Simulator

EPS = 1e-9


@dataclass
class SubProblem:
    J: int
    O: int
    M: int
    mach: list[list[int]]        # (J, O) machine of each operation
    p: list[list[float]]         # (J, O) nominal processing times
    first: list[int]             # first operation still to schedule, per job (O = nothing left)
    jr: list[float]              # earliest start of each job's first remaining operation
    mr: list[float]              # time each machine becomes free
    rtime: list[float]           # when each job's next operation became ready (FIFO / LIFO key)
    arrival: list[float]         # job arrival times (FIFO / LIFO tie-break)
    base: float = 0.0            # makespan lower bound from the fixed part (completed / running ops)

    @property
    def n_remaining(self) -> int:
        return sum(self.O - f for f in self.first)

    @staticmethod
    def from_instance(inst: Instance, release: np.ndarray | None = None) -> "SubProblem":
        J, O, M = inst.n_jobs, inst.n_ops, inst.n_machines
        rel = [0.0] * J if release is None else [float(r) for r in release]
        return SubProblem(J, O, M, inst.machines.tolist(), inst.durations.astype(float).tolist(),
                          [0] * J, rel[:], [0.0] * M, rel[:], rel[:], 0.0)

    @staticmethod
    def from_sim(sim: Simulator, expected_repair: float) -> "SubProblem":
        """Operations of arrived jobs not yet started, as seen from the public simulator state.

        Running operations are fixed; their end is estimated as in feature F3: start + p +
        downtime suffered so far, plus max(E[R] - elapsed, 1) while the machine is down.
        A down idle machine is assumed free at now + max(E[R] - elapsed, 1).
        """
        J, O, M = sim.J, sim.O, sim.M
        now = float(sim.now)
        p = sim.durations.astype(float)
        mr = [now] * M
        jr = [now] * J
        base = now
        done = sim.end[sim.end >= 0]
        if done.size:
            base = max(base, float(done.max()))
        for m in range(M):
            down_extra = 0.0
            elapsed = 0.0
            if sim.m_down[m]:
                elapsed = now - float(sim.m_down_start[m])
                down_extra = max(expected_repair - elapsed, 1.0)
            i = int(sim.m_job[m])
            if i >= 0:
                j = int(sim.next_op[i]) - 1
                est = float(sim.start[i, j]) + p[i, j] + float(sim.dt_done[i, j]) + elapsed + down_extra
                est = max(est, now)
                mr[m] = est
                jr[i] = est
                base = max(base, est)
            elif sim.m_down[m]:
                mr[m] = now + down_extra
        first = []
        rtime = []
        for i in range(J):
            k = int(sim.next_op[i])
            if not sim.arrived[i] or k >= O:
                first.append(O)
                rtime.append(now)
                continue
            first.append(k)
            if k > 0 and sim.status[i, k - 1] == IN_PROGRESS:
                rtime.append(jr[i])
            else:
                rtime.append(float(sim.ready_time[i]))
        # arrival times are used only as a tie-break and only for arrived jobs; future ones are hidden
        arrival = [float(sim.arrivals[i]) if sim.arrived[i] else now for i in range(J)]
        return SubProblem(J, O, M, sim.machines.tolist(), p.tolist(), first, jr, mr, rtime, arrival, base)


@dataclass
class Schedule:
    start: list[float]           # per flat op id; -1 for operations outside the sub-problem
    end: list[float]
    orders: list[list[int]]      # per machine, the operations in start order
    cmax: float

    def key(self) -> tuple:
        return tuple(tuple(o) for o in self.orders)


def _empty(P: SubProblem):
    n = P.J * P.O
    return [-1.0] * n, [-1.0] * n, [[] for _ in range(P.M)]


def decode_nondelay(P: SubProblem, prio: list[float] | None = None, fifo: int = 0) -> Schedule:
    """Non-delay schedule: at the earliest time any operation can start, start the one with the
    smallest key among those that can start then; repeat. Key: ``(prio[op], job)``, or for
    ``fifo=+1`` (FIFO) / ``-1`` (LIFO) ``(±ready time, arrival, job)`` as in the PDR module."""
    J, O = P.J, P.O
    mach, p = P.mach, P.p
    nxt = P.first[:]
    jr, mr, rt = P.jr[:], P.mr[:], P.rtime[:]
    arr = P.arrival
    start, end, orders = _empty(P)
    active = [j for j in range(J) if nxt[j] < O]
    cmax = P.base
    while active:
        t = float("inf")
        for j in active:
            e = jr[j]
            r = mr[mach[j][nxt[j]]]
            if r > e:
                e = r
            if e < t:
                t = e
        lim = t + EPS
        best = -1
        bkey = None
        for j in active:
            m = mach[j][nxt[j]]
            if jr[j] <= lim and mr[m] <= lim:
                key = (fifo * rt[j], arr[j], j) if fifo else (prio[j * O + nxt[j]], j)
                if best < 0 or key < bkey:
                    best, bkey = j, key
        j = best
        k = nxt[j]
        m = mach[j][k]
        op = j * O + k
        e = t + p[j][k]
        start[op] = t
        end[op] = e
        orders[m].append(op)
        mr[m] = e
        jr[j] = e
        rt[j] = e
        if e > cmax:
            cmax = e
        nxt[j] = k + 1
        if k + 1 >= O:
            active.remove(j)
    return Schedule(start, end, orders, cmax)


def sequence_priorities(P: SubProblem, seq: list[int]) -> list[float]:
    """Job-repetition sequence -> priority key per operation (its position in the sequence)."""
    prio = [0.0] * (P.J * P.O)
    nxt = P.first[:]
    O = P.O
    for pos, j in enumerate(seq):
        prio[j * O + nxt[j]] = float(pos)
        nxt[j] += 1
    return prio


def decode_sequence(P: SubProblem, seq: list[int], mode: str = "nondelay") -> Schedule:
    """GA decoding of a job-repetition sequence: non-delay (M1) or semi-active (append in order)."""
    if mode == "nondelay":
        return decode_nondelay(P, sequence_priorities(P, seq))
    O, mach, p = P.O, P.mach, P.p
    nxt = P.first[:]
    jr, mr = P.jr[:], P.mr[:]
    start, end, orders = _empty(P)
    cmax = P.base
    for j in seq:
        k = nxt[j]
        m = mach[j][k]
        s = jr[j] if jr[j] > mr[m] else mr[m]
        e = s + p[j][k]
        op = j * O + k
        start[op], end[op] = s, e
        orders[m].append(op)
        jr[j] = mr[m] = e
        nxt[j] = k + 1
        if e > cmax:
            cmax = e
    return Schedule(start, end, orders, cmax)


def decode_orders(P: SubProblem, orders: list[list[int]]) -> Schedule | None:
    """Semi-active schedule of fixed machine orders (longest path); None if the orders are cyclic."""
    O, mach, p = P.O, P.mach, P.p
    nxt = P.first[:]
    jr, mr = P.jr[:], P.mr[:]
    start, end, out = _empty(P)
    pos = [0] * P.M
    left = P.n_remaining
    cmax = P.base
    while left:
        progress = False
        for m, seq in enumerate(orders):
            while pos[m] < len(seq):
                op = seq[pos[m]]
                j, k = divmod(op, O)
                if nxt[j] != k:
                    break
                s = jr[j] if jr[j] > mr[m] else mr[m]
                e = s + p[j][k]
                start[op], end[op] = s, e
                out[m].append(op)
                jr[j] = mr[m] = e
                nxt[j] = k + 1
                pos[m] += 1
                left -= 1
                progress = True
                if e > cmax:
                    cmax = e
        if not progress:
            return None
    return Schedule(start, end, out, cmax)


def critical_blocks(P: SubProblem, S: Schedule) -> list[list[int]]:
    """Blocks of one critical path: maximal runs of consecutive operations on the same machine.

    The path is traced back from an operation that ends at the makespan, preferring the
    machine predecessor when both predecessors are tight. Includes blocks of size 1.
    """
    O = P.O
    ends = S.end
    last = max(range(len(ends)), key=lambda op: ends[op])
    if ends[last] < 0 or ends[last] + EPS < S.cmax:
        return []
    mpred = {}
    for seq in S.orders:
        for a, b in zip(seq, seq[1:]):
            mpred[b] = a
    path = [last]
    cur = last
    while True:
        s = S.start[cur]
        j, k = divmod(cur, O)
        mp = mpred.get(cur)
        if mp is not None and abs(ends[mp] - s) <= EPS:
            cur = mp
        elif k > P.first[j] and abs(ends[cur - 1] - s) <= EPS:
            cur = cur - 1
        else:
            break
        path.append(cur)
    path.reverse()
    blocks = [[path[0]]]
    for a, b in zip(path, path[1:]):
        if mpred.get(b) == a:
            blocks[-1].append(b)
        else:
            blocks.append([b])
    return blocks


def n5_moves(blocks: list[list[int]]) -> list[tuple[int, int]]:
    """N5 neighbourhood (Nowicki & Smutnicki 1996): swap the first two or the last two operations
    of each critical block; not the first pair of the first block nor the last pair of the last
    block, since those swaps cannot shorten the path. With a single block both swaps are allowed
    (decision TS1)."""
    moves = []
    nb = len(blocks)
    for idx, b in enumerate(blocks):
        if len(b) < 2:
            continue
        first_ok = idx > 0 or nb == 1
        last_ok = idx < nb - 1 or nb == 1
        if first_ok:
            moves.append((b[0], b[1]))
        if last_ok and (len(b) > 2 or not first_ok):
            moves.append((b[-2], b[-1]))
    return moves


# --------------------------------------------------------------------- PDRs

PDR_ORDER = ["FIFO", "LIFO", "SPT", "LPT", "STPT", "LTPT", "LPTR", "MPTR", "LPSR", "MPSR"]


def pdr_schedule(P: SubProblem, rule: str) -> Schedule:
    """The non-delay schedule of a paper PDR on the sub-problem (same keys and ties as pdr.py)."""
    rule = rule.upper()
    if rule == "FIFO":
        return decode_nondelay(P, fifo=1)
    if rule == "LIFO":
        return decode_nondelay(P, fifo=-1)
    J, O, p = P.J, P.O, P.p
    prio = [0.0] * (J * O)
    for j in range(J):
        tot = sum(p[j])
        rem = tot
        for k in range(O):
            key = {"SPT": p[j][k], "LPT": -p[j][k], "STPT": tot, "LTPT": -tot, "LPTR": rem, "MPTR": -rem,
                   "LPSR": O - k, "MPSR": -(O - k)}[rule]
            prio[j * O + k] = float(key)
            rem -= p[j][k]
    return decode_nondelay(P, prio)


def best_pdr(P: SubProblem) -> tuple[str, Schedule]:
    best = None
    for rule in PDR_ORDER:
        S = pdr_schedule(P, rule)
        if best is None or S.cmax < best[1].cmax - EPS:
            best = (rule, S)
    return best


def to_arrays(S: Schedule, J: int, O: int) -> tuple[np.ndarray, np.ndarray]:
    start = np.rint(np.asarray(S.start)).astype(np.int64).reshape(J, O)
    end = np.rint(np.asarray(S.end)).astype(np.int64).reshape(J, O)
    return start, end
