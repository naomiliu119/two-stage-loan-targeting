"""Result figures for Section 4 of the paper.

Draws five figures from results that are already saved; no model is fitted here.

  discrimination_auc.png      AUC by stage, training vs. test
  effect_contributions.png    what drives each stage's predicted effect of the letter
  stage_rank_order.png        rank-order test for each part of the model
  policy_value.png            loans per 1,000 letters against the two uniform policies
  heterogeneity_groups.png    effect of the one-example letter by customer group

Run the scripts that produce results/supplementary first, then from the
repository root:  python -m scripts.plot_results
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUP = ROOT / "results/supplementary"
OUT = ROOT / "results/figures"
INK, MUTED, GRID = "#1d1d1f", "#5f5f66", "#e4e4e8"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a93"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED})
FS, FS_SMALL = 11.5, 10.5   # sized to stay readable when the figure is placed about 5.5 inches wide


def tidy(ax, grid="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    getattr(ax, f"{grid}axis").grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelsize=FS, labelcolor=INK)
    ax.tick_params(axis="x", labelsize=FS_SMALL)


def discrimination():
    d = pd.read_csv(SUP / "ranking_metrics_auc_ks.csv")
    d = d[d["Feature set"] == "history"]
    rows = [("Stage 1: applied", m) for m in ("Logistic", "XGBoost S", "XGBoost T")] + \
           [("Stage 2: borrowed, given application", m) for m in ("Logistic", "XGBoost S")] + \
           [("Combined: took up a loan", m) for m in ("Logistic", "XGBoost S", "XGBoost T")]
    short = {"Stage 1: applied": "Stage 1", "Stage 2: borrowed, given application": "Stage 2", "Combined: took up a loan": "Combined"}
    fig, ax = plt.subplots(figsize=(6.5, 3.3), dpi=200)
    y = np.arange(len(rows))[::-1]
    for yy, (stage, model) in zip(y, rows):
        g = d[(d.Stage == stage) & (d.Model == model)].set_index("Data set")["AUC"]
        ax.plot([g["training"], g["test"]], [yy, yy], color=GRID, linewidth=1.5, zorder=1)
        ax.scatter(g["training"], yy, s=38, facecolor="white", edgecolor=BLUE, linewidth=1.3, zorder=3)
        ax.scatter(g["test"], yy, s=38, color=BLUE, zorder=3)
    ax.set_yticks(y, [f"{short[s]}, {m}" for s, m in rows])
    ax.axvline(0.5, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(0.503, y.max() + 0.45, "chance", fontsize=FS_SMALL, color=MUTED, va="bottom")
    ax.set_xlim(0.49, 0.72)
    ax.set_ylim(-0.6, y.max() + 0.9)
    ax.set_xlabel("Area under the ROC curve (AUC)", fontsize=FS, color=INK)
    ax.scatter([], [], s=38, facecolor="white", edgecolor=BLUE, linewidth=1.3, label="Training set")
    ax.scatter([], [], s=38, color=BLUE, label="Test set")
    ax.legend(frameon=False, fontsize=FS_SMALL, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "discrimination_auc.png", facecolor="white"); plt.close(fig)


def contributions():
    d = pd.read_csv(SUP / "uplift_attribution_validation.csv")
    models = [("Stage 1 · history logistic", "Stage 1, logistic", BLUE),
              ("Stage 1 · history XGBoost S", "Stage 1, XGBoost S", BLUE),
              ("Stage 2 · history logistic", "Stage 2, logistic", ORANGE)]
    variables = ["Offered interest rate", "Mailing round", "Previous loans", "Risk category"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.5), dpi=200, sharex=True, sharey=True)
    y = np.arange(len(variables))[::-1]
    for ax, (key, title, color) in zip(axes, models):
        g = d[d.Model == key].set_index("Variable")["Mean |contribution| (pp)"].reindex(variables)
        ax.barh(y, g.values, height=0.55, color=color, zorder=2)
        for yy, v in zip(y, g.values):
            ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=FS_SMALL, color=INK)
        ax.set_title(title, fontsize=FS, color=INK)
        ax.set_yticks(y, variables)
        ax.set_xlim(0, 2.75)
        tidy(ax)
    axes[1].set_xlabel("Mean absolute contribution to the predicted effect (percentage points)", fontsize=FS, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "effect_contributions.png", facecolor="white"); plt.close(fig)


def rank_order():
    d = pd.read_csv(SUP / "stage_rank_order_tests.csv")
    parts = [("Stage 1: application uplift", "Stage 1: effect on applications"),
             ("Stage 2: conversion among applicants", "Stage 2: conversion among applicants"),
             ("Combined: loan uplift", "Combined: effect on loans")]
    rows = [(p, lab, m) for p, lab in parts for m in ("Logistic", "XGBoost S")]
    fig, ax = plt.subplots(figsize=(6.5, 3.0), dpi=200)
    y = np.arange(len(rows))[::-1]
    for yy, (part, lab, model) in zip(y, rows):
        g = d[(d.Part == part) & (d.Model == model)].set_index("Data set")
        t, tr = g.loc["Test"], g.loc["Training"]
        color = ORANGE if part.startswith("Stage 2") else BLUE
        ax.plot([t["95% low"], t["95% high"]], [yy, yy], color=color, linewidth=1.6, zorder=2)
        ax.scatter(t["Spearman rho"], yy, s=40, color=color, zorder=3)
        ax.scatter(tr["Spearman rho"], yy, s=34, facecolor="white", edgecolor=MUTED, linewidth=1.1, zorder=3)
    ax.set_yticks(y, [f"{lab}, {m}" for _, lab, m in rows])
    ax.axvline(0, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_xlim(-0.75, 1.08)
    ax.set_xlabel("Spearman rank correlation", fontsize=FS, color=INK)
    ax.scatter([], [], s=40, color=INK, label="Test set, with 95% interval")
    ax.scatter([], [], s=34, facecolor="white", edgecolor=MUTED, linewidth=1.1, label="Training set")
    ax.legend(frameon=False, fontsize=FS_SMALL, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "stage_rank_order.png", facecolor="white"); plt.close(fig)


def policy_value():
    ref = json.loads((ROOT / "results/reference/original_final_aggregates.json").read_text())
    pv = pd.DataFrame(ref["policy_values"]).set_index("Representative label")
    rows = [("Always four examples", "Every customer: four-example letter"),
            ("Always one example", "Every customer: one-example letter"),
            ("Two-stage | history | Logistic S", "Two-stage model, logistic"),
            ("Application | history | XGB S", "Two-stage model, XGBoost S"),   # identical recommendations
            ("Application | history | XGB T", "Two-stage model, XGBoost T")]   # identical recommendations
    panels = [("Gain vs all-four / 1,000", "Conditional 95% low vs four", "Conditional 95% high vs four",
               "Compared with sending\neveryone four examples"),
              ("Gain vs all-one / 1,000", "Conditional 95% low vs one", "Conditional 95% high vs one",
               "Compared with sending\neveryone one example")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), dpi=200, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (est, lo, hi, title) in zip(axes, panels):
        for yy, (key, _) in zip(y, rows):
            r = pv.loc[key]
            uniform = key.startswith("Always")
            color = GREY if uniform else BLUE
            if abs(r[est]) < 1e-9 and uniform:
                ax.scatter(0, yy, s=40, marker="D", facecolor="white", edgecolor=GREY, linewidth=1.2, zorder=3)
                continue
            ax.plot([r[lo], r[hi]], [yy, yy], color=color, linewidth=1.6, zorder=2)
            ax.scatter(r[est], yy, s=40, color=color, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
        ax.set_title(title, fontsize=FS, color=INK)
        ax.set_xlabel("Loans per 1,000 letters", fontsize=FS, color=INK)
        tidy(ax)
    axes[0].set_yticks(y, [f"{lab}  ({pv.loc[k, 'DR loans / 1,000']:.1f})" for k, lab in rows])
    axes[0].set_xlim(-32, 32); axes[1].set_xlim(-32, 32)
    fig.tight_layout()
    fig.savefig(OUT / "policy_value.png", facecolor="white"); plt.close(fig)


def heterogeneity():
    d = pd.read_csv(SUP / "heterogeneity_by_group_test.csv")
    tests = pd.read_csv(SUP / "heterogeneity_tests_test.csv").set_index("Grouping")
    order = {"Risk category": ["High", "Medium", "Low"],
             "Mailing round": ["Wave 2", "Wave 3"],
             "Offered interest rate": [g for g in d[d.Grouping == "Offered interest rate"].Group if g.startswith("Low")] + ["Middle"] +
                                      [g for g in d[d.Grouping == "Offered interest rate"].Group if g.startswith("High")],
             "Previous loans": ["1", "2–4", "5 or more"]}
    overall = 14.78
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=200)
    labels, ys, heads, y = [], [], [], 0
    for grouping, groups in order.items():
        p = tests.loc[grouping, "p-value"]
        labels.append(grouping); ys.append(y); heads.append(len(labels) - 1)
        ax.text(103, y, f"test of equal effects: p = {p:.2f}" if p >= 0.1 else f"test of equal effects: p = {p:.3f}",
                fontsize=FS_SMALL, color=MUTED, va="center", ha="right", style="italic")
        y -= 1
        for g in groups:
            r = d[(d.Grouping == grouping) & (d.Group == g)].iloc[0]
            ax.plot([r["95% low"], r["95% high"]], [y, y], color=BLUE, linewidth=1.6, zorder=2)
            ax.scatter(r["Effect (loans per 1,000)"], y, s=40, color=BLUE, zorder=3)
            labels.append(f"{g}  (n = {int(r['Letters']):,})"); ys.append(y)
            y -= 1
        y -= 0.4
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.axvline(overall, color=INK, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.set_yticks(ys, labels)
    for k in heads:
        ax.get_yticklabels()[k].set_fontweight("bold")
    ax.text(overall, y + 0.75, "all letters: 14.8", fontsize=FS_SMALL, color=INK, va="center", ha="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(-45, 105); ax.set_ylim(y + 0.3, 0.7)
    ax.set_xlabel("Effect of the one-example letter (loans per 1,000 letters)", fontsize=FS, color=INK)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(OUT / "heterogeneity_groups.png", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (discrimination, contributions, rank_order, policy_value, heterogeneity):
        f()
    print("Saved five result figures to", OUT)
