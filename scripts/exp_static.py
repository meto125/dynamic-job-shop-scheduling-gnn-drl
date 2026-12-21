"""Static experiments E2, E3, E4 and the static half of E7 (SPEC §7).

    python scripts/exp_static.py [--sizes 4 6 8 10 12] [--count 100] [--workers 6]

1. OPT for every instance with CP-SAT (8 threads, one instance at a time) -> results/static/opt.csv
2. Every method on every instance (process pool, one thread per worker) -> results/static/runs.csv
   Methods: the four trained models (Proposed, its Fig. 5 version, two ablations), the 10 PDRs,
   Random, GA and TS; GA and TS get the Proposed model's time on that instance (decision M2).
Both files are appended to as work finishes; rerunning skips what is already there.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.baselines.cpsat import solve  # noqa: E402
from djssp.evaluate import STATIC_SIZES, run_tasks, static_cases, static_task  # noqa: E402


def compute_opt(sizes, count, path: Path, time_limit: float) -> None:
    done = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            done = {(int(r["size"]), int(r["idx"])) for r in csv.DictReader(fh)}
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["size", "idx", "opt", "optimal", "lower_bound", "time"])
        for n in sizes:
            for i, c in enumerate(static_cases(n, count)):
                if (n, i) in done:
                    continue
                r = solve(c.instance, time_limit=time_limit)
                w.writerow([n, i, r.makespan, r.optimal, r.lower_bound, f"{r.wall_time:.4f}"])
                fh.flush()
            print(f"OPT {n}x{n}: done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=list(STATIC_SIZES))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--opt-time-limit", type=float, default=600.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "static"))
    args = ap.parse_args()
    out = Path(args.out)
    compute_opt(args.sizes, args.count, out / "opt.csv", args.opt_time_limit)
    tasks = [(n, i) for n in sorted(args.sizes, reverse=True) for i in range(args.count)]
    run_tasks(static_task, tasks, out / "runs.csv", ("size", "idx"), args.workers, label="static")


if __name__ == "__main__":
    main()
