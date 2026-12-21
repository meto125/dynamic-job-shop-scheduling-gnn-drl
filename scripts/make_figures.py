"""Tables and figures for the experiments E2-E7 and the extra metrics (SPEC §7, §8).

    python scripts/make_figures.py

Reads whatever exists of results/static/{opt,runs}.csv, results/benchmarks/runs.csv and
results/dynamic/runs.csv, and writes results/tables/*.csv, results/figures/*.png and
results/REPORT.md. E1 (training curves) comes from scripts/ab_report.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.evaluate import PAPER_POOL, PDRS, PROPOSED, pool_scores  # noqa: E402

RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"

FIG5 = "Proposed (Fig. 5 setup)"
NOSD = "No solved disjunctive arcs"
NOMLP = "No MLP_a"
KEY = [PROPOSED, "MPTR", "MPSR", "FIFO", "SPT", "GA", "TS"]
COMPARE = ["MPTR", "MPSR", "FIFO", "SPT", "GA", "TS"]           # Table III
TABLE_METHODS = [PROPOSED, FIG5, *PDRS, "Random", "GA", "TS"]

# reference palette (light mode); colour follows the method in every figure
COLOR = {PROPOSED: "#257de0", "MPTR": "#f47230", "MPSR": "#00b894", "FIFO": "#f2a600",
         "SPT": "#ee7fac", "GA": "#008a17", "TS": "#6a4ce2", FIG5: "#ec4647"}
VARIANT_COLOR = {PROPOSED: "#257de0", NOSD: "#f47230", NOMLP: "#00b894"}
INK, INK2, GRID, AXIS, BOX = "#191919", "#666666", "#e8e8e8", "#b8b8b8", "#d4d4d4"

PAPER_T4 = {  # Table IV mean RSE (%), 4x4 ... 12x12 (SPEC §7; GA from DECISIONS E4b)
    PROPOSED: [7.46, 9.00, 12.44, 14.43, 16.04],
    "MPTR": [8.96, 10.29, 14.11, 15.52, 17.40],
    "TS": [0.09, 0.64, 3.13, 5.39, 7.14],
    "GA": [0.16, 7.08, None, None, None],
}
PAPER_F13 = {"static": {6: 60, 8: 81, 10: 103}, "dynamic": {6: 68, 8: 91, 10: 116}}  # DECISIONS V1

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK2,
                     "axes.titlecolor": INK, "text.color": INK, "savefig.dpi": 160})


# ------------------------------------------------------------------ helpers

def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def md(df: pd.DataFrame, index: bool = True) -> str:
    d = df.rename_axis(df.index.name or "method").reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        cells = ["" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def fmt_p(p: float) -> str:
    return "n/a" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def save(fig, name: str) -> str:
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


def size_label(n: int) -> str:
    return f"{n}×{n}"


def signed_rank(a: np.ndarray, b: np.ndarray, alternative: str) -> float:
    if np.all(a == b):
        return float("nan")
    return float(stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox").pvalue)


# ------------------------------------------------------------------ static: E2, E3, E4

def load_static():
    p = RES / "static"
    if not (p / "runs.csv").exists():
        return None, None
    runs = pd.read_csv(p / "runs.csv")
    opt = pd.read_csv(p / "opt.csv")
    df = runs.merge(opt[["size", "idx", "opt", "optimal"]], on=["size", "idx"], how="left")
    df["rse"] = (df.makespan - df.opt) / df.opt
    df["is_opt"] = df.makespan == df.opt
    return df, opt


def e2_time(df, opt, rep):
    t = df.groupby(["method", "size"]).time.mean().unstack() * 1000
    t.loc["OPT (CP-SAT, 8 threads)"] = opt.groupby("size").time.mean() * 1000
    t.loc["PDRs (mean of 10)"] = t.loc[PDRS].mean()
    rows = ["OPT (CP-SAT, 8 threads)", PROPOSED, FIG5, "GA", "TS", "PDRs (mean of 10)", "Random"]
    t = t.loc[[r for r in rows if r in t.index]]
    t.to_csv(TAB / "e2_time_ms.csv")
    tt = t.map(lambda v: f"{v:.1f}" if v < 100 else f"{v:.0f}")
    tt.columns = [size_label(c) for c in tt.columns]

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    series = [("OPT (CP-SAT, 8 threads)", "#ec4647", "OPT (CP-SAT)"), (PROPOSED, COLOR[PROPOSED], "Proposed = GA/TS budget"),
              ("PDRs (mean of 10)", "#f47230", "PDRs (mean)"), ("Random", "#00b894", "Random")]
    sizes = list(t.columns)
    ends = []
    for key, c, lab in series:
        if key in t.index:
            ax.plot(sizes, t.loc[key].values, color=c, lw=2, marker="o", ms=5, label=lab)
            ends.append([np.log10(t.loc[key].values[-1]), lab])
    ends.sort()
    for k in range(1, len(ends)):               # keep the end labels at least 0.13 decades apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.13)
    for y, lab in ends:
        ax.text(sizes[-1] + 0.35, 10 ** y, lab, va="center", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(sizes, [size_label(s) for s in sizes])
    ax.set_xlim(sizes[0] - 0.5, sizes[-1] + 4.5)
    ax.set_ylabel("mean wall time per instance (ms, log scale)")
    ax.set_title("E2 (Fig. 7): computation time, 100 static instances per size", loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    f = save(fig, "e2_time.png")
    rep += ["## E2 · Computation time (paper Fig. 7)", "",
            "Mean wall time per instance, in milliseconds. The model and the rules run on one CPU thread "
            "(6 instances in parallel); CP-SAT uses 8 threads, one instance at a time. GA and TS are given "
            "the model's time on each instance (decision M2), so their rows match it plus the fixed start-up "
            "cost of decision M3.", "", md(tt), "", f"![E2]({f})", ""]


def e3_rse(df, rep):
    unproven = int((~df.drop_duplicates(["size", "idx"]).optimal.astype(bool)).sum())
    sizes = sorted(df["size"].unique())
    g = df[df.method.isin(TABLE_METHODS)].groupby(["method", "size"])
    s = pd.DataFrame({"rse_mean": g.rse.mean() * 100, "rse_sd": g.rse.std() * 100,
                      "or": g.is_opt.mean() * 100, "n": g.size()}).reset_index()
    s.to_csv(TAB / "e3_rse.csv", index=False)
    wide = s.pivot(index="method", columns="size", values="rse_mean")
    order = [m for m in TABLE_METHODS if m in wide.index]
    cell = s.assign(c=lambda d: d.apply(lambda r: f"{r.rse_mean:.2f} ± {r.rse_sd:.2f} ({r['or']:.0f}%)", axis=1))
    tab = cell.pivot(index="method", columns="size", values="c").loc[order]
    allm = df[df.method.isin(TABLE_METHODS)].groupby("method").rse.mean().loc[order] * 100
    tab["all"] = allm.map(lambda v: f"{v:.2f}")
    tab.columns = [size_label(c) if c != "all" else "mean of all" for c in tab.columns]

    cmp_tab = pd.DataFrame(index=[m for m in PAPER_T4 if m in wide.index])
    for k, n in enumerate([4, 6, 8, 10, 12]):
        if n in wide.columns:
            cmp_tab[size_label(n)] = [f"{wide.loc[m, n]:.2f}" + ("" if PAPER_T4[m][k] is None else
                                      f" (paper {PAPER_T4[m][k]:.2f})") for m in cmp_tab.index]

    best_pdr = wide.loc[PDRS].min()
    lead = pd.DataFrame({"best PDR": wide.loc[PDRS].idxmin(), "best PDR RSE": best_pdr.round(2),
                         "Proposed RSE": wide.loc[PROPOSED].round(2),
                         "Proposed − best PDR": (wide.loc[PROPOSED] - best_pdr).round(2)})
    if FIG5 in wide.index:
        lead[f"{FIG5} − best PDR"] = (wide.loc[FIG5] - best_pdr).round(2)
    lead["paper: Proposed − MPTR"] = [round(PAPER_T4[PROPOSED][k] - PAPER_T4["MPTR"][k], 2)
                                      for k, n in enumerate([4, 6, 8, 10, 12]) if n in sizes]
    lead.index = pd.Index([size_label(n) for n in lead.index], name="size")

    # Fig. 8: all 500 instances per method, sorted by mean RSE
    means = df[df.method.isin(TABLE_METHODS)].groupby("method").rse.mean().sort_values()
    order8 = list(means.index)
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(order8) + 1.0))
    data = [df.loc[df.method == m, "rse"].values * 100 for m in order8][::-1]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showmeans=True,
                    flierprops=dict(marker="o", ms=2.2, mfc="#a0a0a0", mec="none", alpha=0.7),
                    medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(color="#a0a0a0", lw=0.9),
                    capprops=dict(color="#a0a0a0", lw=0.9),
                    meanprops=dict(marker="D", ms=3.8, mfc="white", mec=INK, mew=0.8))
    for patch, m in zip(bp["boxes"], order8[::-1]):
        patch.set_facecolor(COLOR[m] if m in (PROPOSED, FIG5) else BOX)
        patch.set_edgecolor("white")
    ax.set_yticks(range(1, len(order8) + 1), order8[::-1])
    for lab in ax.get_yticklabels():
        if lab.get_text() in (PROPOSED, FIG5):
            lab.set_fontweight("bold")
    ax.set_xlabel("RSE to the CP-SAT optimum (%)")
    ax.set_title(f"E3 (Fig. 8): RSE on {df.drop_duplicates(['size', 'idx']).shape[0]} static instances, "
                 "4×4 to 12×12, sorted by mean", loc="left")
    style(ax, grid="x")
    ax.legend([Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=4), Line2D([], [], color=INK, lw=1.1)],
              ["mean", "median"], frameon=False, fontsize=8, loc="upper right")
    f = save(fig, "e3_rse_box.png")

    rep += ["## E3 · Static results against the optimum (paper Fig. 8, Table IV)", "",
            f"100 instances per size; the 6×6 model solves 4×4–8×8 and the 10×10 model 10×10–12×12. "
            f"OPT is CP-SAT's proven optimum ({unproven} instances without a proof). "
            "Cells: mean RSE ± SD in %, optimal rate in brackets.", "", md(tab), "",
            "**Against the paper's Table IV (mean RSE, %):**", "", md(cmp_tab), "",
            "**The model's lead over the best rule** (negative = the model is better; mean RSE points):", "",
            md(lead), "", f"![E3]({f})", ""]
    return wide


def e4_wilcoxon(df, rep):
    piv = df.pivot_table(index=["size", "idx"], columns="method", values="rse")
    rows = []
    for a in (PROPOSED, FIG5):
        if a not in piv:
            continue
        for b in COMPARE:
            x, y = piv[a].values, piv[b].values
            r = dict(A=a, B=b, mean_rse_A=x.mean() * 100, mean_rse_B=y.mean() * 100,
                     A_better=int((x < y).sum()), ties=int((x == y).sum()), B_better=int((x > y).sum()))
            for test, fn in (("ranksum", lambda alt: stats.ranksums(x, y, alternative=alt).pvalue),
                             ("signedrank", lambda alt: signed_rank(x, y, alt))):
                for alt, tag in (("two-sided", "2s"), ("less", "A<B"), ("greater", "A>B")):
                    r[f"{test}_{tag}"] = float(fn(alt))
            rows.append(r)
    w = pd.DataFrame(rows)
    w.to_csv(TAB / "e4_wilcoxon.csv", index=False)

    def verdict(r, t):
        if r[f"{t}_A<B"] < 0.05:
            return "A better"
        if r[f"{t}_A>B"] < 0.05:
            return "B better"
        return "no significant difference"

    show = pd.DataFrame({
        "A": w.A, "B": w.B, "mean RSE A / B (%)": [f"{a:.2f} / {b:.2f}" for a, b in zip(w.mean_rse_A, w.mean_rse_B)],
        "A better / tie / B better": [f"{a} / {t} / {b}" for a, t, b in zip(w.A_better, w.ties, w.B_better)],
        "rank-sum p (2-sided; A<B; A>B)": [f"{fmt_p(r['ranksum_2s'])}; {fmt_p(r['ranksum_A<B'])}; {fmt_p(r['ranksum_A>B'])}"
                                           for _, r in w.iterrows()],
        "signed-rank p (2-sided; A<B; A>B)": [f"{fmt_p(r['signedrank_2s'])}; {fmt_p(r['signedrank_A<B'])}; "
                                              f"{fmt_p(r['signedrank_A>B'])}" for _, r in w.iterrows()],
        "verdict (signed-rank, α = 0.05)": [verdict(r, "signedrank") for _, r in w.iterrows()],
    })
    rep += ["## E4 · Wilcoxon tests (paper Table III)", "",
            "All 500 static instances pooled, on RSE. A<B tests whether A has the lower RSE (the paper's "
            "one-sided H0: A ≥ B). The rank-sum test matches the paper's wording; the signed-rank test is the "
            "right one for paired data (SPEC §7). Zero differences are dropped in the signed-rank test. "
            "Both directions are reported (decision E4b).", "", md(show, index=False), ""]


# ------------------------------------------------------------------ benchmarks: E5

def e5_benchmarks(rep):
    p = RES / "benchmarks" / "runs.csv"
    if not p.exists():
        rep += ["## E5 · Public benchmarks (paper Fig. 9)", "", "Not run yet.", ""]
        return
    bks = pd.read_csv(ROOT / "data" / "benchmarks" / "bks.csv")
    b = pd.read_csv(p).merge(bks, on="name")
    b["rse"] = (b.makespan - b.bks) / b.bks
    b["size"] = [f"{j}×{m}" for j, m in zip(b.jobs, b.machines)]
    methods = [m for m in TABLE_METHODS if m in set(b.method)]
    main = b[b.jobs < 100]
    n_main = main.name.nunique()
    if n_main == 0:
        rep += ["## E5 · Public benchmarks (paper Fig. 9)", "", "Not finished yet.", ""]
        return
    by_fam = main.pivot_table(index="method", columns="family", values="rse", aggfunc="mean").loc[methods] * 100
    by_fam[f"all {n_main}"] = main.groupby("method").rse.mean().loc[methods] * 100
    size_order = (main.drop_duplicates("size").assign(k=lambda d: d.jobs * d.machines)
                  .sort_values(["k", "jobs"])["size"].tolist())
    by_size = main.pivot_table(index="method", columns="size", values="rse", aggfunc="mean").loc[methods, size_order] * 100
    by_fam.to_csv(TAB / "e5_by_family.csv")
    by_size.to_csv(TAB / "e5_by_size.csv")
    counts_f = main.drop_duplicates("name")["family"].value_counts()
    counts_s = main.drop_duplicates("name")["size"].value_counts()
    fam_tab = by_fam.round(2)
    fam_tab.columns = [f"{c} ({counts_f[c]})" if c in counts_f else c for c in fam_tab.columns]
    size_tab = by_size.round(2)
    size_tab.columns = [f"{c} ({counts_s[c]})" for c in size_tab.columns]

    big = b[b.jobs >= 100]
    big_tab = None
    if len(big):
        big_tab = pd.DataFrame({"mean makespan": big.groupby("method").makespan.mean().loc[methods].round(1)})
        if big.bks.notna().all():   # JSPLIB gives no best-known values for ta71-80
            big_tab["mean RSE to BKS (%)"] = (big.groupby("method").rse.mean().loc[methods] * 100).round(2)
        big_tab.to_csv(TAB / "e5_ta71_80.csv")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), gridspec_kw=dict(height_ratios=[1, 1], hspace=0.45))
    for ax, tabl, title in ((axes[0], by_fam.drop(columns=[f"all {n_main}"]), "by family"),
                            (axes[1], by_size, "by size (jobs × machines)")):
        keys = [m for m in KEY if m in tabl.index]
        x = np.arange(tabl.shape[1])
        w = 0.84 / len(keys)
        for k, m in enumerate(keys):
            ax.bar(x - 0.42 + w * (k + 0.5), tabl.loc[m].values, width=w, color=COLOR[m], label=m,
                   edgecolor="white", linewidth=0.6)
        ax.set_xticks(x, tabl.columns)
        ax.set_ylabel("mean RSE to BKS (%)")
        ax.set_title(f"{title}", loc="left")
        style(ax)
    axes[0].legend(frameon=False, ncol=len(KEY), fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.22))
    fig.suptitle(f"E5 (Fig. 9): mean RSE on {n_main} public benchmarks, 10×10 model, GA/TS at the model's time",
                 x=0.06, ha="left", y=1.0, fontsize=10)
    f = save(fig, "e5_benchmarks.png")

    rep += ["## E5 · Public benchmarks (paper Fig. 9)", "",
            f"The 10×10 models on {n_main} instances (the 162 listed minus ta71–80, decision E5b); RSE against "
            "the best-known makespan in `data/benchmarks/bks.csv`. Instance counts in brackets.", "",
            "**By family (mean RSE, %):**", "", md(fam_tab), "", "**By size (mean RSE, %):**", "", md(size_tab), ""]
    if big_tab is not None:
        rep += ["**ta71–80 (100×20), mean makespan as in the paper's Fig. 10** (no best-known values in "
                "JSPLIB, and the paper also reports makespans here):", "", md(big_tab), ""]
    rep += [f"![E5]({f})", ""]


# ------------------------------------------------------------------ dynamic: E6, extras

def load_dynamic():
    p = RES / "dynamic" / "runs.csv"
    return pd.read_csv(p) if p.exists() else None


def e6_dynamic(d, rep):
    sizes = sorted(d["size"].unique())
    rows, cr_rows = [], []
    for n in sizes:
        P = d[d["size"] == n].pivot(index="idx", columns="method", values="makespan")
        for m, (wr, rss) in pool_scores(P, PAPER_POOL).items():
            rows.append(dict(size=n, method=m, pool="paper", wr=wr, rss=rss))
        for rep_m in (FIG5, NOSD, NOMLP):
            if rep_m in P:
                pool = [rep_m if m == PROPOSED else m for m in PAPER_POOL]
                wr, rss = pool_scores(P, pool)[rep_m]
                rows.append(dict(size=n, method=rep_m, pool="paper, replacing Proposed", wr=wr, rss=rss))
        if "CR" in P:
            for m, (wr, rss) in pool_scores(P, [*PAPER_POOL, "CR"]).items():
                cr_rows.append(dict(size=n, method=m, pool="paper + CR", wr=wr, rss=rss))
    sc = pd.DataFrame(rows + cr_rows)
    sc.to_csv(TAB / "e6_wr_rss.csv", index=False)
    mk = d.groupby(["method", "size"]).makespan.mean().unstack()
    mk.to_csv(TAB / "e6_mean_makespan.csv")

    main = sc[sc.pool != "paper + CR"]
    order = (main.groupby("method").wr.mean().sort_values(ascending=False).index.tolist())
    tab = pd.DataFrame(index=order)
    for n in sizes:
        s = main[main["size"] == n].set_index("method")
        tab[f"{size_label(n)} WR"] = (s.wr.reindex(order) * 100).map(lambda v: f"{v:.1f}%")
        tab[f"{size_label(n)} RSS"] = s.rss.reindex(order).map(lambda v: f"{v:.2f}")
        tab[f"{size_label(n)} Cmax"] = mk[n].reindex(order).map(lambda v: f"{v:.2f}")
    tab.index = [f"{m} †" if m in (FIG5, NOSD, NOMLP) else m for m in tab.index]

    crs = sc[sc.pool == "paper + CR"]
    cr_tab = None
    if len(crs):
        cr_order = crs.groupby("method").wr.mean().sort_values(ascending=False).index.tolist()
        cr_tab = pd.DataFrame(index=cr_order)
        for n in sizes:
            s = crs[crs["size"] == n].set_index("method")
            cr_tab[f"{size_label(n)} WR"] = (s.wr.reindex(cr_order) * 100).map(lambda v: f"{v:.1f}%")
            cr_tab[f"{size_label(n)} RSS"] = s.rss.reindex(cr_order).map(lambda v: f"{v:.2f}")

    # Fig. 12 as a dot plot: methods down, WR and total RSS across, one marker shape per size
    plot_methods = [m for m in order if m not in (NOSD, NOMLP)]
    shapes = dict(zip(sizes, ["o", "s", "^"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.34 * len(plot_methods) + 1.4), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    ypos = {m: len(plot_methods) - 1 - k for k, m in enumerate(plot_methods)}
    for ax, col, xl in ((axes[0], "wr", "winning rate WR (%)"), (axes[1], "rss", "total RSS")):
        for m in plot_methods:
            s = main[main.method == m].set_index("size")
            vals = [s.loc[n, col] * (100 if col == "wr" else 1) for n in sizes]
            c = COLOR[m] if m in (PROPOSED, FIG5) else "#8a8a8a"
            ax.plot(vals, [ypos[m]] * len(vals), color=c, lw=0.8, alpha=0.6)
            for n, v in zip(sizes, vals):
                ax.plot(v, ypos[m], marker=shapes[n], ms=6.5, ls="", mfc=c, mec="white", mew=1.0)
        ax.set_xlabel(xl)
        style(ax, grid="x")
        ax.set_xlim(left=0)
    axes[0].set_yticks([ypos[m] for m in plot_methods],
                       [f"{m} †" if m == FIG5 else m for m in plot_methods])
    for lab in axes[0].get_yticklabels():
        if lab.get_text().startswith("Proposed"):
            lab.set_fontweight("bold")
    axes[1].legend([Line2D([], [], marker=shapes[n], ls="", mfc="#8a8a8a", mec="white", ms=7) for n in sizes],
                   [f"{size_label(n)}, {d[d['size'] == n].idx.nunique()} instances" for n in sizes],
                   frameon=False, fontsize=8, loc="lower right")
    fig.subplots_adjust(top=1 - 0.45 / fig.get_figheight())
    fig.suptitle("E6 (Fig. 12): dynamic instances, WR and total RSS over the paper's 14 methods  "
                 "(† scored in place of Proposed)", x=0.12, ha="left", fontsize=10)
    f = save(fig, "e6_dynamic.png")

    rep += ["## E6 · Dynamic results (paper Fig. 12)", "",
            "Job arrivals and machine breakdowns; the 6×6 model solves 6×6 and 8×8, the 10×10 model 10×10. "
            "WR and total RSS (Eqs. 14–15) are computed over the paper's 14 methods (decision E6b). Rows "
            "marked † are not in that pool: each is scored as if it replaced Proposed. Cmax = mean makespan. "
            "GA and TS re-plan at every event, with the model's time on the instance split across the events "
            "(50 ms floor; decisions M2, R2).", "", md(tab), ""]
    if cr_tab is not None:
        rep += ["**With the extra CR rule added to the pool** (SPEC §8; a separate pool so it does not change "
                "the scores above):", "", md(cr_tab), ""]
    rep += [f"![E6]({f})", ""]


def extras(static, d, rep):
    rep += ["## Extra metrics (SPEC §8, not in the paper)", ""]
    feas = []
    if static is not None:
        feas.append(("static", static.valid.mean(), len(static)))
    if d is not None:
        feas.append(("dynamic", d.valid.mean(), len(d)))
        feas.append(("dynamic, breakdowns removed", d.valid_no_bd.mean(), len(d)))
    bp = RES / "benchmarks" / "runs.csv"
    if bp.exists():
        b = pd.read_csv(bp)
        feas.append(("benchmarks", b.valid.mean(), len(b)))
    ft = pd.DataFrame(feas, columns=["set", "feasible", "schedules"]).set_index("set")
    ft["feasible"] = (ft.feasible * 100).map(lambda v: f"{v:.2f}%")
    rep += ["**Feasibility rate** (schedules passing the independent validator):", "", md(ft), ""]

    show = [PROPOSED, FIG5, "MPTR", "MPSR", "FIFO", "SPT", "CR", "Random", "GA", "TS"]
    if d is not None:
        d = d.assign(bd_cost=d.makespan - d.makespan_no_bd,
                     rec_sum=d.recovery_mean.fillna(0) * d.recovery_events)
        g = d.groupby(["method", "size"])
        ex = pd.DataFrame({"tardiness": g.tardiness.mean(), "utilization": g.utilization.mean() * 100,
                           "breakdown_cost": g.bd_cost.mean(),
                           "recovery_time": g.rec_sum.sum() / g.recovery_events.sum().replace(0, np.nan)})
        ex.to_csv(TAB / "extras_dynamic.csv")
        sizes = sorted(d["size"].unique())
        ex_tab = pd.DataFrame(index=[m for m in show if m in set(d.method)])
        for n in sizes:
            e = ex.xs(n, level="size")
            ex_tab[f"{size_label(n)} tardiness"] = e.tardiness.reindex(ex_tab.index).map(lambda v: f"{v:.1f}")
            ex_tab[f"{size_label(n)} util."] = e.utilization.reindex(ex_tab.index).map(lambda v: f"{v:.1f}%")
            ex_tab[f"{size_label(n)} bd. cost"] = e.breakdown_cost.reindex(ex_tab.index).map(lambda v: f"{v:.2f}")
            ex_tab[f"{size_label(n)} recovery"] = e.recovery_time.reindex(ex_tab.index).map(lambda v: f"{v:.2f}")
        bd = d.drop_duplicates(["size", "idx"]).groupby("size").breakdowns.mean()
        rep += ["**Dynamic instances.** Tardiness: total tardiness with due dates d_j = r_j + 1.5·Σp. "
                "Util.: processing time / (|M|·C_max). Bd. cost: C_max with breakdowns − C_max on the same "
                "instance and arrivals without them, same method. Recovery: mean time from a repair end until "
                "that machine's queue of ready operations is first empty (decision R1). Breakdowns per "
                "instance before the model's makespan: "
                + ", ".join(f"{size_label(n)} {bd[n]:.2f}" for n in sizes) + ".", "", md(ex_tab), ""]
    if static is not None:
        g = static.groupby(["method", "size"])
        es = pd.DataFrame({"tardiness": g.tardiness.mean(), "utilization": g.utilization.mean() * 100})
        es.to_csv(TAB / "extras_static.csv")
        sizes = sorted(static["size"].unique())
        es_tab = pd.DataFrame(index=[m for m in show if m in set(static.method)])
        for n in sizes:
            e = es.xs(n, level="size")
            es_tab[f"{size_label(n)} tardiness"] = e.tardiness.reindex(es_tab.index).map(lambda v: f"{v:.1f}")
            es_tab[f"{size_label(n)} util."] = e.utilization.reindex(es_tab.index).map(lambda v: f"{v:.1f}%")
        rep += ["**Static instances** (same definitions, all jobs released at 0):", "", md(es_tab), ""]
    rep += ["The hindsight optimum (SPEC §8, optional) is not computed: see decision R3.", ""]


# ------------------------------------------------------------------ ablations: E7

def e7_ablation(static, d, rep):
    variants = [PROPOSED, NOSD, NOMLP]
    blocks = []
    for setting, df in (("static", static), ("dynamic", d)):
        if df is None:
            continue
        df = df[df["size"].isin([6, 8, 10])]
        P = df.pivot_table(index=["size", "idx"], columns="method", values="makespan")
        for n in sorted(df["size"].unique()):
            Pn = P.loc[n]
            for v in variants:
                if v not in Pn:
                    continue
                p = float("nan") if v == PROPOSED else signed_rank(Pn[PROPOSED].values, Pn[v].values, "two-sided")
                blocks.append(dict(setting=setting, size=n, variant=v, mean_makespan=Pn[v].mean(),
                                   n=len(Pn), p_vs_full=p))
    if not blocks:
        return
    ab = pd.DataFrame(blocks)
    ab.to_csv(TAB / "e7_ablation.csv", index=False)
    tab = pd.DataFrame(index=variants)
    for (setting, n), g in ab.groupby(["setting", "size"], sort=False):
        s = g.set_index("variant")
        tab[f"{setting} {size_label(n)}"] = [
            f"{s.loc[v, 'mean_makespan']:.2f}" + ("" if v == PROPOSED else f" (p {fmt_p(s.loc[v, 'p_vs_full'])})")
            for v in variants]
    paper = [f"{PAPER_F13[c.split()[0]][int(c.split()[1].split('×')[0])]}" for c in tab.columns]
    tab.loc["paper Fig. 13, full model (read off the figure)"] = paper

    settings = list(dict.fromkeys(ab.setting))
    fig, axes = plt.subplots(1, len(settings), figsize=(4.6 * len(settings), 3.4), squeeze=False)
    for ax, setting in zip(axes[0], settings):
        g = ab[ab.setting == setting]
        sizes = sorted(g["size"].unique())
        x = np.arange(len(sizes))
        w = 0.8 / len(variants)
        for k, v in enumerate(variants):
            vals = [g[(g["size"] == n) & (g.variant == v)].mean_makespan.mean() for n in sizes]
            ax.bar(x - 0.4 + w * (k + 0.5), vals, width=w, color=VARIANT_COLOR[v], label=v,
                   edgecolor="white", linewidth=0.6)
        for i, n in enumerate(sizes):
            ax.plot([i - 0.42, i + 0.42], [PAPER_F13[setting][n]] * 2, color=INK, lw=1, ls=(0, (3, 2)))
        ax.set_xticks(x, [size_label(n) for n in sizes])
        ax.set_title(f"{setting} ({g.n.iloc[0]} instances per size)", loc="left")
        ax.set_ylabel("mean makespan")
        style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=VARIANT_COLOR[v]) for v in variants]
    handles.append(Line2D([], [], color=INK, lw=1, ls=(0, (3, 2))))
    fig.legend(handles, ["full model", "no solved disjunctive arcs", "no MLP_a", "paper, full model"],
               frameon=False, ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0.06, 1.06))
    fig.suptitle("E7 (Fig. 13): ablations", x=0.06, ha="left", y=1.13, fontsize=10)
    f = save(fig, "e7_ablation.png")
    rep += ["## E7 · Ablations (paper Fig. 13)", "",
            "Mean makespan of the full model and the two retrained variants (same seed, decision X1), on the "
            "E3 static instances and the E6 dynamic instances of 6×6, 8×8 and 10×10. In brackets: two-sided "
            "Wilcoxon signed-rank p against the full model on the same instances. The paper's Fig. 13 shows "
            "only the no-solved-disjunctions variant (decision X2).", "", md(tab), "", f"![E7]({f})", ""]


# ------------------------------------------------------------------ main

def main() -> None:
    import argparse

    global RES, TAB, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RES), help="folder with static/, benchmarks/, dynamic/")
    args = ap.parse_args()
    RES = Path(args.results)
    TAB, FIG = RES / "tables", RES / "figures"
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    rep = ["# Experiment results", "",
           "Generated by `scripts/make_figures.py` from the CSV files in `results/static`, `results/benchmarks` "
           "and `results/dynamic`. All models are the best validation checkpoints (`best.pt`). **Proposed** is "
           "the literal Algorithm 1 model; **Proposed (Fig. 5 setup)** is the model trained with the loss "
           "scaling fitted to the paper's Fig. 5 (decision T4). Test sets use their own seeds (static 1000, "
           "dynamic 2000), apart from training, validation (9001) and the step-10 check (4242).", "",
           "E1 (training curves): `results/full_6x6_ab.png` and `results/full_10x10_ab.png`.", ""]
    static, _ = load_static()
    if static is not None:
        opt = pd.read_csv(RES / "static" / "opt.csv")
        e2_time(static, opt, rep)
        e3_rse(static, rep)
        e4_wilcoxon(static, rep)
    else:
        rep += ["## E2–E4 · Static", "", "Not run yet.", ""]
    e5_benchmarks(rep)
    d = load_dynamic()
    if d is not None:
        e6_dynamic(d, rep)
    else:
        rep += ["## E6 · Dynamic", "", "Not run yet.", ""]
    e7_ablation(static, d, rep)
    extras(static, d, rep)
    (RES / "REPORT.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"wrote {RES / 'REPORT.md'}, {len(list(TAB.glob('*.csv')))} tables, {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
