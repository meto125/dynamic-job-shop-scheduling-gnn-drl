"""Schedule validator (SPEC §2.5).

Checks a realized schedule against the instance and its event trace:
every operation scheduled once, precedence, machine capacity, no start before
arrival, no start or finish inside downtime, realized duration = p + overlapping
downtime, and the makespan.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .instances import EventTrace, Instance


@dataclass
class ValidationResult:
    ok: bool
    makespan: int
    errors: list[str] = field(default_factory=list)

    def raise_if_invalid(self) -> None:
        if not self.ok:
            raise AssertionError("invalid schedule:\n  " + "\n  ".join(self.errors[:20]))


def _overlap(a0: int, a1: int, starts: np.ndarray, durs: np.ndarray) -> int:
    if starts.size == 0:
        return 0
    lo = np.maximum(starts, a0)
    hi = np.minimum(starts + durs, a1)
    return int(np.clip(hi - lo, 0, None).sum())


def validate(inst: Instance, trace: EventTrace | None, start: np.ndarray, end: np.ndarray,
             makespan: int | None = None, max_errors: int = 50) -> ValidationResult:
    J, O = inst.n_jobs, inst.n_ops
    M = inst.n_machines
    trace = trace if trace is not None else EventTrace.static(J, M)
    bd_s = trace.bd_start if trace.bd_start else [np.zeros(0, np.int64)] * M
    bd_d = trace.bd_dur if trace.bd_dur else [np.zeros(0, np.int64)] * M
    errors: list[str] = []

    def err(msg: str) -> None:
        if len(errors) < max_errors:
            errors.append(msg)

    start = np.asarray(start)
    end = np.asarray(end)
    if start.shape != (J, O) or end.shape != (J, O):
        return ValidationResult(False, -1, ["schedule shape mismatch"])
    if (start < 0).any() or (end < 0).any():
        err(f"{int(((start < 0) | (end < 0)).sum())} operations not scheduled")
        return ValidationResult(False, -1, errors)

    for i in range(J):
        if start[i, 0] < trace.arrivals[i]:
            err(f"job {i} starts at {start[i, 0]} before its arrival {trace.arrivals[i]}")
        for j in range(O):
            if j > 0 and start[i, j] < end[i, j - 1]:
                err(f"precedence: O[{i},{j}] starts {start[i, j]} < end of O[{i},{j - 1}] {end[i, j - 1]}")
            m = int(inst.machines[i, j])
            s, e = int(start[i, j]), int(end[i, j])
            bs, bd = bd_s[m], bd_d[m]
            if bs.size:
                if ((bs <= s) & (s < bs + bd)).any():
                    err(f"O[{i},{j}] starts at {s} while machine {m} is down")
                if ((bs < e) & (e <= bs + bd)).any():
                    err(f"O[{i},{j}] ends at {e} while machine {m} is down")
            down = _overlap(s, e, bs, bd)
            if e - s != int(inst.durations[i, j]) + down:
                err(f"O[{i},{j}] duration {e - s} != p {inst.durations[i, j]} + downtime {down}")

    for m in range(M):
        mask = inst.machines == m
        s = start[mask]
        e = end[mask]
        order = np.argsort(s, kind="stable")
        s, e = s[order], e[order]
        clash = np.flatnonzero(s[1:] < e[:-1])
        for k in clash[:5]:
            err(f"machine {m}: operation starting {s[k + 1]} overlaps one ending {e[k]}")

    ms = int(end.max())
    if makespan is not None and int(makespan) != ms:
        err(f"reported makespan {makespan} != max end {ms}")
    return ValidationResult(not errors, ms, errors)
