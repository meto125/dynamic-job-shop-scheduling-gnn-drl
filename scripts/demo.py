"""Short live demo: one test instance, the trained model against a rule, tabu search and the optimum.

    python scripts/demo.py                      # static 10x10, test instance 0
    python scripts/demo.py --size 6 --index 3   # another size or instance
    python scripts/demo.py --dynamic            # dynamic 10x10, test instance 16: arrivals and breakdowns
    python scripts/demo.py --show               # also open the Gantt chart window

Runs in a few seconds. Prints each method's makespan, its gap to the optimum (static only), its
time and whether the independent validator accepts the schedule, then draws all the schedules
as Gantt charts in results/demo/. The instances are the E3/E6 test instances, so the numbers can
be checked against results/static/runs.csv and results/dynamic/runs.csv. The model, the rule and
CP-SAT give the saved numbers exactly; tabu search stops on a clock, so on a rare instance it can
end somewhere else than in the saved run (29 of the first 30 dynamic 10x10 instances match).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.evaluate import (PROPOSED, SAMPLED, dynamic_cases, run_method, static_cases,  # noqa: E402
                            training_size, valid, warmup)

OUT = ROOT / "results" / "demo"


def gantt(ax, inst, run, trace, title: str, horizon: int) -> None:
    """One schedule: a row per machine, one colour per job, breakdowns hatched in grey."""
    import matplotlib.pyplot as plt

    J, O, M = inst.n_jobs, inst.n_ops, inst.n_machines
    cmap = plt.get_cmap("tab20" if J > 10 else "tab10")
    for i in range(J):
        for j in range(O):
            m = int(inst.machines[i, j])
            s, e = int(run.start[i, j]), int(run.end[i, j])
            ax.barh(m, e - s, left=s, height=0.8, color=cmap(i % cmap.N), edgecolor="white", linewidth=0.6)
            if e - s >= 4:
                ax.text(s + (e - s) / 2, m, str(i + 1), ha="center", va="center", fontsize=6, color="white")
    if trace is not None:
        for m in range(M):
            for s, d in zip(trace.bd_start[m], trace.bd_dur[m]):
                if s < run.makespan:
                    ax.barh(m, int(d), left=int(s), height=0.8, color="none", edgecolor="#555",
                            hatch="////", linewidth=0.8)
        for a in np.unique(trace.arrivals[trace.arrivals > 0]):
            ax.axvline(int(a), color="#999", linewidth=0.6, linestyle=":")
    ax.axvline(run.makespan, color="#c0392b", linewidth=1.2)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_yticks(range(M), [f"M{m + 1}" for m in range(M)], fontsize=7)
    ax.set_xlim(0, horizon * 1.02)
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=10, help="n for an n x n instance (static 4-12, dynamic 6-10)")
    ap.add_argument("--index", type=int, default=None,
                    help="which test instance (0-99 static, 0-499 dynamic; default 0 static, 16 dynamic)")
    ap.add_argument("--dynamic", action="store_true", help="use a dynamic test instance")
    ap.add_argument("--samples", type=int, default=50, help="sampled schedules for 'Proposed + sampling' (0: skip)")
    ap.add_argument("--show", action="store_true", help="open the Gantt chart window")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    n, dyn = args.size, args.dynamic
    if args.index is None:  # dynamic #16 is a typical case (TS < model < MPTR); #0 ends in a tie
        args.index = 16 if dyn else 0
    case = (dynamic_cases(n, args.index + 1) if dyn else static_cases(n, args.index + 1))[args.index]
    inst, trace = case.instance, (case.trace if dyn else None)
    kind = "dynamic" if dyn else "static"
    print(f"\n{kind} {n}x{n} test instance #{args.index}  (model trained on {training_size(n)})")
    if dyn:
        print(f"  jobs arrive at times {', '.join(str(int(a)) for a in np.sort(trace.arrivals))}")
        print("  machine breakdowns are pre-drawn; a scheduler learns of each one only when it starts,")
        print("  and never sees how long the repair will take")
    warmup()  # load the models first, so the timings below are the scheduling alone

    runs = []
    mptr = run_method("MPTR", case, n=n, dynamic=dyn)
    model = run_method(PROPOSED, case, n=n, dynamic=dyn)
    runs += [("MPTR (best dispatching rule)", mptr), ("Our model (one greedy pass)", model)]
    if args.samples > 0:
        name = f"{SAMPLED} ({args.samples})"
        runs.append((f"Our model + best of {args.samples + 1}", run_method(name, case, n=n, dynamic=dyn, seed=args.index)))
    # same budget rule as E3/E6 (decisions M2, M2b), so the numbers match results/*/runs.csv
    ts = run_method("TS", case, n=n, dynamic=dyn, budget=model.wall, horizon=model.makespan, seed=case.keys[-1])
    runs.append(("Tabu search, re-plans at events" if dyn else "Tabu search (model's time)", ts))

    opt = None
    if not dyn:
        from djssp.baselines.cpsat import solve
        from djssp.evaluate import Run

        t0 = time.perf_counter()
        r = solve(inst, time_limit=60)
        opt = r.makespan
        tag = "optimum, proven" if r.optimal else "best found in 60 s"
        runs.append((f"CP-SAT ({tag})", Run("OPT", r.makespan, r.start, r.end, time.perf_counter() - t0)))

    if dyn:
        nb = sum(int((s < model.makespan).sum()) for s in trace.bd_start)
        print(f"  {nb} breakdowns happen before our model's schedule ends")
    print()
    head = f"  {'method':<34}{'makespan':>9}" + (f"{'above opt':>11}" if opt else "") + f"{'time':>9}   valid"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, r in runs:
        gap = f"{100 * (r.makespan - opt) / opt:>10.1f}%" if opt else ""
        ok = "yes" if valid(inst, trace, r) else "NO"
        print(f"  {label:<34}{r.makespan:>9}{gap}{r.wall:>8.2f}s   {ok}")

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    horizon = max(r.makespan for _, r in runs)
    fig, axes = plt.subplots(len(runs), 1, figsize=(11, 1.0 + 0.32 * inst.n_machines * len(runs)), sharex=True)
    for ax, (label, r) in zip(axes, runs):
        gantt(ax, inst, r, trace, f"{label}: makespan {r.makespan}", horizon)
    axes[-1].set_xlabel("time")
    note = " · hatched: machine breakdown · dotted: job arrival" if dyn else ""
    fig.suptitle(f"{kind} {n}x{n} test instance #{args.index} · colour = job · red line = makespan{note}",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"demo_{kind}_{n}x{n}_{args.index}.png"
    fig.savefig(path, dpi=150)
    print(f"\n  Gantt charts: {path.relative_to(ROOT)}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
