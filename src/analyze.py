"""Aggregate results: select configs on VALIDATION only, report test mean +/- std,
paired differences with 95% t-intervals, figures, and error analysis."""
import argparse
import glob
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METHODS = ["probe", "finetune"]
NAME = {"probe": "Linear probe", "finetune": "Full fine-tuning"}
STYLE = {"probe": dict(marker="o", ls="-", color="black"),
         "finetune": dict(marker="s", ls="--", color="0.45")}  # readable in grayscale


def load_results(results_dir):
    rows, preds = [], {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "f*", "cfg*_seed*.json"))):
        with open(p) as f:
            r = json.load(f)
        preds[(r["method"], r["fraction"], r["cfg_id"], r["seed"])] = r.pop("test_preds")
        rows.append(r)
    if not rows:
        raise SystemExit(f"no results found in {results_dir}")
    return pd.DataFrame(rows), preds


def select_best(df, n_seeds):
    """Best config per (method, fraction) by MEAN VALIDATION accuracy over seeds."""
    g = (df.groupby(["method", "fraction", "cfg_id"])
           .agg(val_mean=("val_acc", "mean"), n=("seed", "nunique")).reset_index())
    incomplete = g[g.n < n_seeds]
    if len(incomplete):
        print(f"warning: ignoring {len(incomplete)} configs with fewer than {n_seeds} seeds")
    g = g[g.n == n_seeds]
    return g, g.loc[g.groupby(["method", "fraction"])["val_mean"].idxmax()]


def summarize(df, best):
    rows = []
    for _, b in best.iterrows():
        sub = df[(df.method == b.method) & (df.fraction == b.fraction)
                 & (df.cfg_id == b.cfg_id)].sort_values("seed")
        rows.append({
            "method": b.method, "fraction": b.fraction, "cfg_id": int(b.cfg_id),
            "lr": sub.lr.iloc[0], "wd": sub.wd.iloc[0], "n_train": int(sub.n_train.iloc[0]),
            "val_mean": b.val_mean,
            "acc_mean": sub.test_acc.mean(), "acc_std": sub.test_acc.std(ddof=1),
            "f1_mean": sub.test_macro_f1.mean(), "f1_std": sub.test_macro_f1.std(ddof=1),
            "test_acc_by_seed": sub.test_acc.tolist(), "seeds": sub.seed.tolist()})
    return pd.DataFrame(rows).sort_values(["fraction", "method"])


def paired_differences(summary):
    out = []
    for frac in sorted(summary.fraction.unique()):
        ft = summary[(summary.method == "finetune") & (summary.fraction == frac)]
        pr = summary[(summary.method == "probe") & (summary.fraction == frac)]
        if ft.empty or pr.empty:
            continue
        d = np.array(ft.test_acc_by_seed.iloc[0]) - np.array(pr.test_acc_by_seed.iloc[0])
        n = len(d)
        sem = d.std(ddof=1) / np.sqrt(n)
        half = stats.t.ppf(0.975, n - 1) * sem
        out.append({"fraction": frac, "diff_mean": d.mean(), "ci_low": d.mean() - half,
                    "ci_high": d.mean() + half, "n_seeds": n,
                    "excludes_zero": bool(d.mean() - half > 0 or d.mean() + half < 0)})
    return pd.DataFrame(out)


def fig_accuracy(summary, path):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for m in METHODS:
        s = summary[summary.method == m].sort_values("fraction")
        ax.errorbar(s.fraction * 100, s.acc_mean * 100, yerr=s.acc_std * 100, capsize=3,
                    label=NAME[m], markersize=6, **STYLE[m])
    ax.set_xscale("log")
    ticks = sorted(summary.fraction.unique() * 100)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.set_xlabel("Fraction of labeled training images")
    ax.set_ylabel("Test top-1 accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_tuning(grid, path):
    fracs = sorted(grid.fraction.unique())
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for j, m in enumerate(METHODS):
        for i, f in enumerate(fracs):
            v = grid[(grid.method == m) & (grid.fraction == f)].val_mean * 100
            ax.scatter(np.full(len(v), i + (j - 0.5) * 0.25), v, s=18,
                       marker=STYLE[m]["marker"], color=STYLE[m]["color"],
                       label=NAME[m] if i == 0 else None)
    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f * 100:g}%" for f in fracs])
    ax.set_xlabel("Fraction of labeled training images")
    ax.set_ylabel("Mean validation accuracy (%)\n(one dot per config)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def error_analysis(summary, preds, meta, out_dir, top_k=10):
    classes = meta["classes"]
    y = np.array(meta["test_labels"])
    per_breed, lines = {}, ["# Error analysis (test set, selected configs, seeds pooled)\n"]
    for _, s in summary.iterrows():
        p = np.concatenate([preds[(s.method, s.fraction, s.cfg_id, sd)] for sd in s.seeds])
        yt = np.tile(y, len(s.seeds))
        col = f"{s.method}_{s.fraction * 100:g}%"
        per_breed[col] = [float((p[yt == c] == c).mean()) for c in range(len(classes))]
        conf = Counter((int(t), int(q)) for t, q in zip(yt, p) if t != q)
        lines.append(f"\n## {NAME[s.method]}, {s.fraction * 100:g}% of labels\n")
        lines.append("Most common confusions (true -> predicted, count over pooled seeds):\n")
        for (t, q), c in conf.most_common(top_k):
            lines.append(f"- {classes[t]} -> {classes[q]}: {c}")
    pb = pd.DataFrame(per_breed, index=classes)
    pb.to_csv(os.path.join(out_dir, "per_breed_accuracy.csv"))
    with open(os.path.join(out_dir, "error_analysis.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return pb


def write_markdown(summary, diffs, df, path, n_seeds):
    L = ["# Results summary\n",
         "Config selection: best mean validation accuracy over seeds. "
         f"Test numbers are mean +/- std (ddof=1) over {n_seeds} seeds.\n",
         "| Fraction | Method | n_train | lr | wd | Test acc (%) | Macro-F1 (%) |",
         "|---|---|---|---|---|---|---|"]
    for _, s in summary.iterrows():
        L.append(f"| {s.fraction * 100:g}% | {NAME[s.method]} | {s.n_train} | {s.lr:.2e} | "
                 f"{s.wd:.2e} | {s.acc_mean * 100:.2f} +/- {s.acc_std * 100:.2f} | "
                 f"{s.f1_mean * 100:.2f} +/- {s.f1_std * 100:.2f} |")
    L += ["\n## Paired difference (fine-tuning minus probe), per-seed, 95% t-interval\n",
          "| Fraction | Mean diff (pts) | 95% interval (pts) | Excludes 0? |", "|---|---|---|---|"]
    for _, d in diffs.iterrows():
        L.append(f"| {d.fraction * 100:g}% | {d.diff_mean * 100:+.2f} | "
                 f"[{d.ci_low * 100:+.2f}, {d.ci_high * 100:+.2f}] | "
                 f"{'yes' if d.excludes_zero else 'no'} |")
    hours = df.groupby("method").seconds.sum() / 3600
    L += ["\n## Compute (sum of per-run wall-clock)\n"] + \
         [f"- {NAME[m]}: {h:.2f} GPU-hours" for m, h in hours.items()] + \
         [f"- Total: {hours.sum():.2f} GPU-hours"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--splits_dir", default="splits")
    p.add_argument("--n_seeds", type=int, default=3)
    a = p.parse_args()
    out = os.path.join(a.results_dir, "analysis")
    os.makedirs(out, exist_ok=True)

    df, preds = load_results(a.results_dir)
    grid, best = select_best(df, a.n_seeds)
    summary = summarize(df, best)
    diffs = paired_differences(summary)
    with open(os.path.join(a.splits_dir, "meta.json")) as f:
        meta = json.load(f)

    summary.drop(columns=["test_acc_by_seed", "seeds"]).to_csv(os.path.join(out, "summary.csv"), index=False)
    diffs.to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    grid.to_csv(os.path.join(out, "all_configs_validation.csv"), index=False)
    fig_accuracy(summary, os.path.join(out, "fig1_accuracy_vs_fraction.png"))
    fig_tuning(grid, os.path.join(out, "fig2_tuning_sensitivity.png"))
    error_analysis(summary, preds, meta, out)
    write_markdown(summary, diffs, df, os.path.join(out, "summary.md"), a.n_seeds)
    print(open(os.path.join(out, "summary.md")).read())


if __name__ == "__main__":
    main()
