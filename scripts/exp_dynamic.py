"""Dynamic experiments E6, the dynamic half of E7, and the extra metrics of SPEC §8.

    python scripts/exp_dynamic.py [--sizes 6 8 10] [--count 500] [--workers 6]

Every method on every dynamic instance, once with the instance's breakdowns and once with the
same arrivals and no breakdowns (breakdown cost, decision R1) -> results/dynamic/runs.csv.
Methods: the four trained models, the 10 PDRs, CR, Random, GA and TS (re-planning at each event,
the Proposed model's time on that instance split across events, 50 ms floor; decision M2).
Rerunning skips instances already in the file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.evaluate import DYNAMIC_SIZES, dynamic_task, run_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=list(DYNAMIC_SIZES))
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "results" / "dynamic"))
    args = ap.parse_args()
    tasks = [(n, i) for n in sorted(args.sizes, reverse=True) for i in range(args.count)]
    run_tasks(dynamic_task, tasks, Path(args.out) / "runs.csv", ("size", "idx"), args.workers, label="dynamic")


if __name__ == "__main__":
    main()
