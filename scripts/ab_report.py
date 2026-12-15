"""Compare training runs on the validation set against Random and the PDRs.

Usage: python scripts/ab_report.py runs/ab_fig5 runs/ab_literal --labels "Fig. 5 setup" "Literal Alg. 1"
           [--out results/step7_ab] [--title "..."]
Writes <out>.png and <out>.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.baselines.pdr import PAPER_PDRS, run_rule  # noqa: E402
from djssp.baselines.random import run_random  # noqa: E402
from djssp.instances import make_dataset, make_rng  # noqa: E402

SERIES = ["#257de0", "#f47230"]       # categorical slots 1-2 (validated reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def baselines(cfg: dict) -> dict[str, float]:
    e = cfg["env"]
    cases = make_dataset(cfg["val_seed"], e["n_jobs"], e["n_machines"], cfg["val_size"], low=e["low"], high=e["high"])
    out = {r: float(np.mean([run_rule(c.instance, None, r).makespan for c in cases])) for r in PAPER_PDRS}
    rng = make_rng(12345)
    out["Random"] = float(np.mean([run_random(c.instance, None, rng).makespan for c in cases]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "step7_ab"))
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    runs = [Path(r) for r in args.runs]
    labels = args.labels or [r.name for r in runs]
    cfg = yaml.safe_load((runs[0] / "config.yaml").read_text(encoding="utf-8"))
    base = baselines(cfg)
    best_pdr = min(PAPER_PDRS, key=lambda r: base[r])

    frames = []
    for r in runs:
        df = pd.read_csv(r / "metrics.csv")
        v0 = r / "val0.txt"
        val0 = float(v0.read_text().split(",")[1]) if v0.exists() else np.nan
        frames.append((df, val0))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    n_iter = max(len(df) for df, _ in frames)
    window = max(10, n_iter // 50)        # ~50 smoothed points whatever the run length
    for (df, val0), lab, col in zip(frames, labels, SERIES):
        if n_iter <= 500:
            ax1.plot(df["iteration"], df["mean_makespan"], color=col, lw=0.8, alpha=0.25)
        ax1.plot(df["iteration"], df["mean_makespan"].rolling(window, min_periods=1).mean(), color=col, lw=2, label=lab)
        v = df.dropna(subset=["val_makespan"])
        xs = np.concatenate([[0], v["iteration"].to_numpy()])
        ys = np.concatenate([[val0], v["val_makespan"].to_numpy()])
        dense = len(xs) > 15
        ax2.plot(xs, ys, color=col, lw=1.6 if dense else 2, marker="o", ms=4 if dense else 8, mec="white",
                 mew=1 if dense else 2, label=lab)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlabel("Iteration")
    for name, style in (("Random", (0, (4, 3))), (best_pdr, (0, (1, 2)))):
        ax2.axhline(base[name], color=INK2, lw=1.2, ls=style)
        ax2.annotate(f"{name} {base[name]:.1f}", xy=(1.0, base[name]), xycoords=("axes fraction", "data"),
                     xytext=(4, 0), textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax1.set_ylabel(f"Mean makespan, sampled, 10 episodes ({window}-it. mean)")
    ax2.set_ylabel(f"Mean makespan, greedy, {cfg['val_size']} validation instances")
    ax1.set_title("Training episodes", loc="left", color=INK)
    ax2.set_title("Validation set", loc="left", color=INK)
    ax1.legend(frameon=False)
    handles = [Line2D([0], [0], color=c, lw=2) for c in SERIES[:len(labels)]]
    ax2.legend(handles, labels, frameon=False, loc="upper right")
    fig.text(0.01, -0.02, "Both runs train on the same instance pool, so the training curves move together with "
             "instance difficulty; the validation set is fixed.", color=INK2, fontsize=8.5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")

    size = f"{cfg['env']['n_jobs']}x{cfg['env']['n_machines']}"
    title = args.title or f"{n_iter}-iteration comparison on {size}"
    lines = [f"# {title}", "",
             f"| Run | Val. makespan at 0 | Best val. makespan (iteration) | Final val. makespan | Mean of last 5 val. | "
             f"Train makespan, first {window} it. | Train makespan, last {window} it. | s/iteration |",
             "|---|---|---|---|---|---|---|---|"]
    for (df, val0), lab in zip(frames, labels):
        v = df.dropna(subset=["val_makespan"])
        best = v.loc[v["val_makespan"].idxmin()]
        lines.append(f"| {lab} | {val0:.2f} | {best['val_makespan']:.2f} ({int(best['iteration'])}) | "
                     f"{v['val_makespan'].iloc[-1]:.2f} | {v['val_makespan'].tail(5).mean():.2f} | "
                     f"{df['mean_makespan'].head(window).mean():.2f} | {df['mean_makespan'].tail(window).mean():.2f} | "
                     f"{df['iter_time'].mean():.2f} |")
    lines += ["", "Baselines on the same validation instances (mean makespan):", "",
              "| " + " | ".join(sorted(base, key=base.get)) + " |", "|" + "---|" * len(base),
              "| " + " | ".join(f"{base[k]:.2f}" for k in sorted(base, key=base.get)) + " |"]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
