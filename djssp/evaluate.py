"""Shared evaluation code for the experiments E2-E7 (SPEC §7, §8).

* Test sets: their own seeds, apart from training (seed 0 streams), validation (9001) and the
  step-10 check (4242).
* Methods: every method runs through :func:`run_method` and returns a :class:`Run` with the
  realized schedule, so every schedule can be validated and scored the same way.
* Timing: the model runs one instance at a time on one CPU thread; its wall time is the
  GA/TS budget (decision M2). Workers are separate processes (``ProcessPoolExecutor``), one
  thread each.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .instances import Case, EventTrace, Instance, make_dataset, make_rng

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

STATIC_TEST_SEED = 1000
DYNAMIC_TEST_SEED = 2000
STATIC_SIZES = (4, 6, 8, 10, 12)
DYNAMIC_SIZES = (6, 8, 10)
RANDOM_SEED = 77
EVENT_FLOOR = 0.05            # M2: minimum GA/TS budget per re-optimization, seconds

PROPOSED = "Proposed"
MODEL_METHODS = {             # method name -> model folder pattern ({tr} = training size)
    PROPOSED: "{tr}",
    "Proposed (Fig. 5 setup)": "{tr}_fig5",
    "No solved disjunctive arcs": "ablations/nosd_{tr}",
    "No MLP_a": "ablations/nomlpa_{tr}",
}
SAMPLED = "Proposed + sampling"   # followed by " (K)": best of 1 greedy + K sampled schedules
PDRS = ["FIFO", "LIFO", "SPT", "LPT", "STPT", "LTPT", "LPTR", "MPTR", "LPSR", "MPSR"]
PAPER_POOL = [PROPOSED, *PDRS, "Random", "GA", "TS"]          # E6b: the paper's 14 methods


def training_size(n: int) -> str:
    """Which trained model a test size uses (paper: 4-8 -> 6x6 model, 10-12 -> 10x10 model)."""
    return "6x6" if n <= 8 else "10x10"


def static_cases(n: int, count: int = 100) -> list[Case]:
    return make_dataset(STATIC_TEST_SEED, n, n, count)


def dynamic_cases(n: int, count: int = 500) -> list[Case]:
    return make_dataset(DYNAMIC_TEST_SEED, n, n, count, dynamic=True)


# ------------------------------------------------------------------ models

_MODELS: dict = {}


def load_model(folder: str | Path, which: str = "best.pt"):
    """(model, cfg) from a models/ folder, cached per process; CPU, eval mode."""
    import torch

    from .config import load_train_config
    from .model import ActorCritic

    folder = Path(folder)
    if not folder.is_absolute():
        folder = MODELS_DIR / folder
    key = (str(folder), which)
    if key not in _MODELS:
        cfg = load_train_config(folder / "config.yaml", [])
        model = ActorCritic(cfg.model)
        model.load_state_dict(torch.load(folder / which, map_location="cpu", weights_only=False)["model"])
        model.eval()
        _MODELS[key] = (model, cfg)
    return _MODELS[key]


def init_worker() -> None:
    """Process-pool initializer: one thread per worker, as in training rollouts."""
    import torch

    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


# ------------------------------------------------------------------ runs

@dataclass
class Run:
    method: str
    makespan: int
    start: np.ndarray
    end: np.ndarray
    wall: float
    info: dict = field(default_factory=dict)


def run_model(folder: str, inst: Instance, trace: EventTrace | None) -> Run:
    from .features import Env
    from .ppo import run_episodes

    model, cfg = load_model(folder)
    env = Env(inst, trace, high=None, ect_from_now=cfg.env.ect_from_now,
              expected_repair=cfg.env.expected_repair)
    t0 = time.perf_counter()
    ep = run_episodes(model, [env], greedy=True)[0]
    wall = time.perf_counter() - t0
    return Run(folder, ep.makespan, ep.start, ep.end, wall)


def count_events(trace: EventTrace | None, horizon: int) -> int:
    """Re-optimizations a GA/TS run is expected to make: the first plan, plus each distinct time
    with a later arrival or a breakdown start before ``horizon`` (the model's makespan). Used
    only to split the time budget (decision M2b); it never reaches the search itself."""
    if trace is None:
        return 1
    times = {int(a) for a in trace.arrivals if a > trace.arrivals.min()}
    for s in trace.bd_start:
        times.update(int(t) for t in s if t < horizon)
    return 1 + len(times)


def run_method(method: str, case: Case, *, n: int, dynamic: bool, budget: float | None = None,
               horizon: int | None = None, seed: int = 0, no_breakdowns: bool = False,
               budget_mode: str = "floor") -> Run:
    """Run one method on one case. GA/TS only: ``budget`` is the Proposed model's wall time on
    this case and ``horizon`` its makespan. ``no_breakdowns`` drops the breakdowns from the trace
    (same arrivals), for the breakdown-cost metric. ``budget_mode`` (dynamic GA/TS): "floor" splits
    the budget across the expected re-plans with a 50 ms floor each (decision M2b); "total" caps the
    total search time at the budget, with no floor (the M2b check)."""
    inst, trace = case.instance, (case.trace if dynamic else None)
    if trace is not None and no_breakdowns:
        trace = trace.without_breakdowns()
    if method in MODEL_METHODS:
        folder = MODEL_METHODS[method].format(tr=training_size(n))
        r = run_model(folder, inst, trace)
        r.method = method
        return r
    t0 = time.perf_counter()
    if method.startswith(SAMPLED):         # "Proposed + sampling (K)" (decision P1)
        from .baselines.replan import run_replanning
        from .sampling import model_planner

        k = int(method[len(SAMPLED):].strip(" ()"))
        model, cfg = load_model(MODEL_METHODS[PROPOSED].format(tr=training_size(n)))
        kw = dict(high=None, ect_from_now=cfg.env.ect_from_now, expected_repair=cfg.env.expected_repair)
        planner = model_planner(model, samples=k, seed=seed, builder_kw=kw)
        rr = run_replanning(inst, trace, "model", planner=planner, expected_repair=cfg.env.expected_repair)
        return Run(method, rr.makespan, rr.sim.start, rr.sim.end, time.perf_counter() - t0,
                   dict(replans=rr.n_replans, plan_time=rr.plan_time))
    if method in PDRS or method == "CR":
        from .baselines.pdr import run_rule

        sim = run_rule(inst, trace, method)
        return Run(method, sim.makespan, sim.start, sim.end, time.perf_counter() - t0)
    if method == "Random":
        from .baselines.random import run_random

        sim = run_random(inst, trace, make_rng(RANDOM_SEED, *case.keys))
        return Run(method, sim.makespan, sim.start, sim.end, time.perf_counter() - t0)
    if method in ("GA", "TS"):
        if budget is None:
            raise ValueError("GA/TS need the model's time as budget")
        if not dynamic:
            from .baselines.ga import solve_ga
            from .baselines.ts import solve_ts

            fn = solve_ga if method == "GA" else solve_ts
            res, start, end = fn(inst, time_limit=budget, seed=seed)
            return Run(method, int(round(res.makespan)), start, end, time.perf_counter() - t0,
                       dict(evals=res.evals, budget=budget))
        from .baselines.replan import run_replanning

        events = count_events(trace, 10**9 if horizon is None else horizon)
        if budget_mode == "floor":
            per_event = max(budget / events, EVENT_FLOOR)
            rr = run_replanning(inst, trace, method.lower(), event_budget=per_event, seed=seed)
        elif budget_mode == "total":
            per_event = budget / events
            rr = run_replanning(inst, trace, method.lower(), total_budget=budget, expected_replans=events,
                                seed=seed)
        else:
            raise ValueError(f"unknown budget_mode {budget_mode}")
        info = dict(budget=budget, events=events, per_event=per_event, replans=rr.n_replans,
                    plan_time=rr.plan_time)
        return Run(method, rr.makespan, rr.sim.start, rr.sim.end, time.perf_counter() - t0, info)
    raise KeyError(f"unknown method {method}")


# ------------------------------------------------------------------ metrics

def due_dates(inst: Instance, trace: EventTrace | None, factor: float = 1.5) -> np.ndarray:
    """SPEC §8: d_j = r_j + factor * sum_j p_ij."""
    r = np.zeros(inst.n_jobs) if trace is None else trace.arrivals.astype(float)
    return r + factor * inst.durations.sum(axis=1)


def total_tardiness(inst: Instance, trace: EventTrace | None, end: np.ndarray, factor: float = 1.5) -> float:
    return float(np.maximum(0.0, end[:, -1] - due_dates(inst, trace, factor)).sum())


def utilization(inst: Instance, makespan: int) -> float:
    """Processing time / (|M| * C_max); downtime is not processing."""
    return float(inst.durations.sum()) / (inst.n_machines * makespan)


def recovery_times(inst: Instance, trace: EventTrace | None, start: np.ndarray, end: np.ndarray) -> list[float]:
    """Decision R1: for each repair end t before the makespan, the time until the machine's queue of
    ready, unstarted operations is first empty (0 if it is empty at t)."""
    if trace is None or not trace.has_breakdowns:
        return []
    cmax = int(end.max())
    J, O = inst.durations.shape
    arr = trace.arrivals
    ready = np.where(np.arange(O)[None, :] == 0, arr[:, None], np.concatenate([arr[:, None], end[:, :-1]], axis=1))
    out = []
    for m in range(inst.n_machines):
        mask = inst.machines == m
        r_m, s_m = ready[mask], start[mask]
        for b0, d in zip(trace.bd_start[m], trace.bd_dur[m]):
            t = int(b0 + d)
            if t >= cmax:
                break
            for tau in sorted({t, *[int(s) for s in s_m if s > t]}):
                if not np.any((r_m <= tau) & (tau < s_m)):
                    out.append(float(tau - t))
                    break
    return out


def pool_scores(makespans, pool: list[str]) -> dict[str, tuple[float, float]]:
    """WR and total RSS (Eqs. 14-15) of every method in ``pool``. ``makespans``: a DataFrame,
    instances x methods. WR counts ties as wins; RSS is (min of the others - C) / C for a win, else 0."""
    X = makespans[pool].to_numpy(dtype=float)
    out = {}
    for k, m in enumerate(pool):
        c = X[:, k]
        others = np.delete(X, k, axis=1).min(axis=1)
        win = c <= others
        out[m] = (float(win.mean()), float(np.where(win, (others - c) / c, 0.0).sum()))
    return out


def valid(inst: Instance, trace: EventTrace | None, run: Run) -> bool:
    from .validate import validate

    return validate(inst, trace, run.start, run.end, run.makespan).ok


# ------------------------------------------------------------------ tasks

def warmup() -> None:
    """Load every model and run it once, so no measured run pays for imports or first calls."""
    case = make_dataset(1, 3, 3, 1)[0]
    for tr in ("6x6", "10x10"):
        for pattern in MODEL_METHODS.values():
            run_model(pattern.format(tr=tr), case.instance, None)


def init_worker_warm() -> None:
    init_worker()
    warmup()


STATIC_METHODS = [*MODEL_METHODS, *PDRS, "Random", "GA", "TS"]
DYNAMIC_METHODS = [*MODEL_METHODS, *PDRS, "CR", "Random", "GA", "TS"]
BENCHMARK_METHODS = [PROPOSED, "Proposed (Fig. 5 setup)", *PDRS, "Random", "GA", "TS"]


def _rows_for(case: Case, n: int, dynamic: bool, methods, base: dict, extras: bool,
              no_breakdowns: bool = False) -> list[dict]:
    trace = (case.trace.without_breakdowns() if no_breakdowns else case.trace) if dynamic else None
    first = run_method(PROPOSED, case, n=n, dynamic=dynamic, no_breakdowns=no_breakdowns)
    rows = []
    for m in methods:
        r = first if m == PROPOSED else run_method(m, case, n=n, dynamic=dynamic, budget=first.wall,
                                                    horizon=first.makespan, seed=int(case.keys[-1]),
                                                    no_breakdowns=no_breakdowns)
        row = dict(base, method=m, makespan=r.makespan, time=r.wall, valid=valid(case.instance, trace, r),
                   evals=r.info.get("evals", ""), replans=r.info.get("replans", ""))
        if extras:
            rec = recovery_times(case.instance, trace, r.start, r.end)
            row.update(tardiness=total_tardiness(case.instance, trace, r.end),
                       utilization=utilization(case.instance, r.makespan),
                       recovery_mean=float(np.mean(rec)) if rec else "", recovery_events=len(rec))
        rows.append(row)
    return rows


def static_task(n: int, idx: int) -> list[dict]:
    case = static_cases(n, idx + 1)[idx]
    return _rows_for(case, n, False, STATIC_METHODS, dict(size=n, idx=idx), extras=True)


def dynamic_task(n: int, idx: int) -> list[dict]:
    case = dynamic_cases(n, idx + 1)[idx]
    rows = _rows_for(case, n, True, DYNAMIC_METHODS, dict(size=n, idx=idx), extras=True)
    nobd = {r["method"]: r for r in _rows_for(case, n, True, DYNAMIC_METHODS, dict(size=n, idx=idx),
                                              extras=False, no_breakdowns=True)}
    n_bd = sum(int((s < max(r["makespan"] for r in rows)).sum()) for s in case.trace.bd_start)
    for r in rows:
        r["makespan_no_bd"] = nobd[r["method"]]["makespan"]
        r["valid_no_bd"] = nobd[r["method"]]["valid"]
        r["breakdowns"] = n_bd
    return rows


def benchmark_task(name: str) -> list[dict]:
    from .instances import load_benchmark

    inst = load_benchmark(ROOT / "data" / "benchmarks" / "instances" / name)
    case = Case(inst, EventTrace.static(inst.n_jobs, inst.n_machines), (0,))
    return _rows_for(case, 10, False, BENCHMARK_METHODS, dict(name=name), extras=False)


def run_tasks(fn, tasks: list[tuple], out_csv: Path, key_fields: tuple[str, ...], workers: int,
              label: str = "") -> None:
    """Run ``fn(*task)`` for every task in a process pool, appending its rows to ``out_csv``.
    Tasks whose key already appears in the file are skipped, so an interrupted run resumes."""
    import csv
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                done.add(tuple(str(row[k]) for k in key_fields))
    pending = [t for t in tasks if tuple(str(v) for v in t[:len(key_fields)]) not in done]
    print(f"{label}: {len(tasks) - len(pending)} of {len(tasks)} tasks already done, {len(pending)} to run "
          f"on {workers} workers", flush=True)
    if not pending:
        return
    t0 = time.perf_counter()
    fields = None
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker_warm) as ex:
        futs = {ex.submit(fn, *t): t for t in pending}
        for k, f in enumerate(as_completed(futs), 1):
            rows = f.result()
            new = not out_csv.exists()
            with open(out_csv, "a", newline="", encoding="utf-8") as fh:
                if fields is None:
                    if new:
                        fields = list(rows[0])
                    else:
                        with open(out_csv, newline="", encoding="utf-8") as rf:
                            fields = next(csv.reader(rf))
                w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerows(rows)
            if k % max(1, len(pending) // 20) == 0 or k == len(pending):
                el = time.perf_counter() - t0
                print(f"{label}: {k}/{len(pending)} done, {el / 60:.1f} min, about "
                      f"{el / k * (len(pending) - k) / 60:.1f} min left", flush=True)
