"""Benchmark experiment E5: the 162 public instances with the 10x10 model (SPEC §7).

    python scripts/exp_benchmarks.py [--workers 6] [--names ft06 la01 ...]

Methods: Proposed and its Fig. 5 version (10x10 models), the 10 PDRs, Random, GA and TS
(GA/TS get the Proposed model's time on the instance). Feature scaling uses each instance's
own maximum processing time (decision F6). -> results/benchmarks/runs.csv; RSE against
data/benchmarks/bks.csv is computed by make_figures.py. Largest instances run first.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.evaluate import benchmark_task, run_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmarks"))
    args = ap.parse_args()
    with open(ROOT / "data" / "benchmarks" / "bks.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.names:
        rows = [r for r in rows if r["name"] in set(args.names)]
    rows.sort(key=lambda r: -int(r["jobs"]) * int(r["machines"]))
    run_tasks(benchmark_task, [(r["name"],) for r in rows], Path(args.out) / "runs.csv", ("name",),
              args.workers, label="benchmarks")


if __name__ == "__main__":
    main()
