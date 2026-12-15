"""Build step 10 check: static GA and TS against CP-SAT optima (SPEC §11: TS on 6x6 should land near
Table IV, a few percent RSE, when given generous time).

    python scripts/check_search_baselines.py [--size 6] [--count 100] [--limits 1.0 0.05]

Instances come from their own seed (CHECK_SEED), kept apart from the validation and test seeds.
Writes results/step10_search_check.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.baselines.cpsat import solve as cpsat  # noqa: E402
from djssp.baselines.ga import solve_ga  # noqa: E402
from djssp.baselines.pdr import PAPER_PDRS, run_rule  # noqa: E402
from djssp.baselines.ts import solve_ts  # noqa: E402
from djssp.instances import make_dataset  # noqa: E402
from djssp.validate import validate  # noqa: E402

CHECK_SEED = 4242


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--limits", type=float, nargs="+", default=[1.0, 0.05])
    ap.add_argument("--out", default=str(ROOT / "results" / "step10_search_check"))
    args = ap.parse_args()
    n = args.size
    cases = make_dataset(CHECK_SEED, n, n, args.count)
    opt = []
    t = time.perf_counter()
    for c in cases:
        r = cpsat(c.instance, time_limit=60)
        assert r.optimal, c.instance.name
        opt.append(r.makespan)
    opt = np.asarray(opt, dtype=float)
    print(f"CP-SAT optima for {len(cases)} {n}x{n} instances in {time.perf_counter() - t:.1f} s", flush=True)

    def rse(ms):
        ms = np.asarray(ms, dtype=float)
        return 100 * np.mean((ms - opt) / opt), 100 * np.mean(ms == opt)

    rows = []
    pdr = {r: [run_rule(c.instance, None, r).makespan for c in cases] for r in PAPER_PDRS}
    best_rule = min(PAPER_PDRS, key=lambda r: np.mean(pdr[r]))
    rows.append((f"Best PDR ({best_rule})", "-", "-", *rse(pdr[best_rule]), "-"))
    for limit in args.limits:
        for method, fn in (("TS", solve_ts), ("GA", solve_ga)):
            for dec in ("nondelay", "semiactive"):
                ms, evals = [], []
                for k, c in enumerate(cases):
                    res, start, end = fn(c.instance, time_limit=limit, decoder=dec, seed=k)
                    validate(c.instance, None, start, end, int(round(res.makespan))).raise_if_invalid()
                    ms.append(res.makespan)
                    evals.append(res.evals)
                m, o = rse(ms)
                rows.append((method, dec, f"{limit:g}", m, o, f"{np.mean(evals):.0f}"))
                print(f"{method} {dec:10s} {limit:g}s: RSE {m:.2f}%  OR {o:.0f}%  evals {np.mean(evals):.0f}", flush=True)

    lines = [f"# Build step 10 check: static GA and TS on {args.count} random {n}x{n} instances", "",
             f"Instances: `make_dataset({CHECK_SEED}, {n}, {n}, {args.count})`, p ~ U{{1..10}}. OPT from CP-SAT "
             "(all proven optimal). RSE = mean (C - OPT) / OPT; OR = share of instances solved to optimality. "
             "Every schedule passed the validator.", "",
             "Paper, Table IV (6x6): TS RSE 0.64%, MPTR 10.29%, proposed method 9.00%.", "",
             "| Method | Decoder | Time limit (s) | RSE (%) | OR (%) | Evaluations per instance |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]:.0f} | {r[5]} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
