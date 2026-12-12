"""Draw every report / poster figure from data/ and results/final/ (run after summarize_final.py).

Each figure is written to figures/final/ as a 300-dpi PNG (report) and a vector PDF (poster).
Palette: categorical slots 1-3 of the validated reference palette (blue / orange / aqua), checked
with the dataviz validator for colour-vision-deficiency separation; every multi-series chart has a legend.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(REPO))  # import zerotrace without installing it
os.chdir(REPO)  # every path in this script is relative to the repository root


import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import precision_recall_curve, roc_curve

from zerotrace import CATEGORIES, CATEGORY, MODELS, TARGET, clean_train, feature_columns, load_data
from zerotrace.config import PRIMARY_SEED

F = Path(os.environ.get("ZT_RESULTS", "results/final"))
FIG = Path(os.environ.get("ZT_FIGURES", "figures/final"))
FIG.mkdir(parents=True, exist_ok=True)
COL = {"Logistic Regression": "#257de0", "Random Forest": "#f47230", "XGBoost": "#00b894"}
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "XGBoost": "XGBoost"}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b5b5b5"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CAT_LABEL = {c: ("Recon." if c == "Reconnaissance" else c) for c in CATEGORIES}
W1, W2 = 3.5, 7.16          # IEEE single / double column width (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=.03)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    print("wrote", name)


def ygrid_only(ax):
    ax.grid(axis="x", visible=False)


# ------------------------------------------------------------------ data
tr_raw, te, _ = load_data(Path("data"))
tr, _ = clean_train(tr_raw)
D = json.loads((F / "report_data.json").read_text())
E, R = D["eda"], D["results"]
runs = pd.read_csv(F / "runs.csv")
catr = pd.read_csv(F / "e1_category_recall.csv"); catr["recall"] = catr.flagged / catr.n
probs = pd.read_parquet(F / "seed42_probs.parquet")
te = te.loc[np.sort(probs[probs.exp == "E1"].test_row.unique())]   # full test set (subset only in --quick runs)
th = pd.read_csv(F / "threshold_results.csv")
ab = pd.read_csv(F / "ablation_results.csv")
nd = pd.read_parquet(F / "neardup_records.parquet")
ndr = pd.read_csv(F / "neardup_results.csv")
imp = pd.read_csv(F / "permutation_importance.csv")
iso = pd.read_csv(F / "iforest_results.csv")
timing = pd.read_csv(F / "timing.csv")
s42 = runs[runs.seed == PRIMARY_SEED]


def pvec(exp, model, cat, index):
    p = probs[(probs.exp == exp) & (probs.model == model) & (probs.heldout == cat)].set_index("test_row").prob
    return p.loc[index].to_numpy()


# ------------------------------------------------------------------ 1. workflow diagram
def box(ax, x, y, w, h, text, fc, ec=INK2, fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", fc=fc, ec=ec, lw=.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=.8, color=INK2))


def fig_workflow():
    fig, ax = plt.subplots(figsize=(W2, 2.25))
    ax.set_xlim(-.02, 1.02); ax.set_ylim(.05, 1.0); ax.axis("off")
    c_data, c_prep, c_model, c_eval = "#eef5fe", "#fdf0e8", "#e6f7f3", "#f3f3f3"
    xs, ws = [.005, .19, .385, .615, .80], [.15, .165, .195, .155, .19]
    texts = ["UNSW-NB15\nofficial partitions\ntrain 175,341\ntest 82,332",
             "Verify & clean (train)\nshape, counts, SHA-256\n−67,601 duplicates\n−458 conflicting labels",
             "Fold-local pipeline\n4 engineered features\n|r|>0.95 pruning · log1p\nscaling · one-hot",
             "Models\nLR (baseline)\nRandom Forest\nXGBoost",
             "3-fold stratified CV\ngrid search on F1\n(training data only)"]
    for x, w, t, c in zip(xs, ws, texts, [c_data, c_data, c_prep, c_model, c_model]):
        box(ax, x, .62, w, .30, t, c)
    for i in range(4):
        arrow(ax, xs[i] + ws[i] + .004, .77, xs[i + 1] - .004, .77)
    box(ax, .05, .10, .26, .34, "E1 reference\ntrain: all 9 attack categories + Normal\ntest: full official test set", c_eval)
    box(ax, .37, .10, .26, .34, "E2 leave-one-category-out\ntrain: Normal + 8 categories\ntest: Normal + the held-out one\n(9 runs per model)", c_eval)
    box(ax, .685, .10, .305, .34, "Analyses\n10 seeds · Wilson CIs · thresholds from\ntrain-only validation · TTL/proto ablation\nnear-duplicates · errors · importance", c_eval)
    ax.plot([.895, .895], [.62, .52], color=INK2, lw=.8); ax.plot([.18, .895], [.52, .52], color=INK2, lw=.8)
    for xm in (.18, .50, .845):
        arrow(ax, xm, .52, xm, .445)
    ax.text(.5, .985, "Official test labels are used only for final scoring, never for fitting, tuning or thresholds",
            ha="center", va="top", fontsize=7, color=INK2, style="italic")
    save(fig, "fig01_workflow")


# ------------------------------------------------------------------ 2. E1 / E2 protocol grid
def fig_protocol():
    classes = ["Normal"] + CATEGORIES
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.0), sharey=True)
    for ax, (title, held) in zip(axes, [("E1 reference", None), ("E2 example: Fuzzers held out", "Fuzzers")]):
        for i, c in enumerate(classes):
            for j, part in enumerate(["Train", "Test"]):
                if part == "Train":
                    on = c != held
                else:
                    on = held is None or c in ("Normal", held)
                fc = ("#338ced" if part == "Train" else "#00b894") if on else "#f3f3f3"
                if held is not None and c == held:
                    fc = "#f47230" if part == "Test" else "#f3f3f3"
                ax.add_patch(plt.Rectangle((j + .06, i + .08), .88, .84, fc=fc, ec="white", lw=1))
                if not on:
                    ax.text(j + .5, i + .5, "–", ha="center", va="center", color=INK2, fontsize=7)
        ax.set_xlim(0, 2); ax.set_ylim(len(classes), 0)
        ax.set_xticks([.5, 1.5], ["Train", "Test"]); ax.set_title(title, fontsize=7.5)
        ax.set_yticks(np.arange(len(classes)) + .5, [CAT_LABEL.get(c, c) for c in classes])
        ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
    axes[1].text(2.05, classes.index("Fuzzers") + .5, "unseen\nattack", fontsize=6.5, va="center", color=INK)
    fig.tight_layout(w_pad=.6)
    save(fig, "fig02_protocol")


# ------------------------------------------------------------------ 3. class distribution
def fig_classes():
    cls = pd.DataFrame(E["classes"]).set_index("class")
    order = list(cls.index)
    y = np.arange(len(order)); h = .26
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for k, (col, lab, c) in enumerate([("train", "Train (raw)", "#257de0"), ("train_clean", "Train (cleaned)", "#84b9f3"),
                                       ("test", "Test", "#00b894")]):
        ax.barh(y + (k - 1) * h, cls.loc[order, col], h * .92, color=c, label=lab)
    ax.set_xscale("log"); ax.set_yticks(y, [CAT_LABEL.get(c, c) for c in order]); ax.invert_yaxis()
    ax.set_xlabel("Records (log scale)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_title("Records per class: official partitions and cleaned training set", loc="left")
    save(fig, "fig03_class_distribution")


# ------------------------------------------------------------------ 4. duplicates and overlap
def fig_duplicates():
    d = pd.DataFrame(E["duplicates"]).set_index("class")
    order = list(d.index); y = np.arange(len(order)); h = .38
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ax.barh(y - h / 2, d.loc[order, "train_dup_share"], h * .92, color="#257de0", label="Exact duplicates within train")
    ax.barh(y + h / 2, d.loc[order, "test_seen_in_train_share"], h * .92, color="#f47230",
            label="Test rows with an identical train vector")
    for i, c in enumerate(order):
        ax.text(d.loc[c, "train_dup_share"] + .01, i - h / 2, f"{100 * d.loc[c, 'train_dup_share']:.0f}%", va="center", fontsize=6)
        ax.text(d.loc[c, "test_seen_in_train_share"] + .01, i + h / 2, f"{100 * d.loc[c, 'test_seen_in_train_share']:.0f}%",
                va="center", fontsize=6)
    ax.set_yticks(y, [CAT_LABEL.get(c, c) for c in order]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=6.3)
    ax.set_title("Duplicate and train–test overlap share by class", loc="left")
    save(fig, "fig04_duplicates_overlap")


# ------------------------------------------------------------------ 5. sttl shift
def fig_sttl():
    groups = [("Train normal", tr_raw[tr_raw[TARGET] == 0]), ("Test normal", te[te[TARGET] == 0]),
              ("Train attack", tr_raw[tr_raw[TARGET] == 1]), ("Test attack", te[te[TARGET] == 1])]
    labs, cols = ["sttl = 31", "sttl = 62", "sttl = 254", "other"], ["#9dc8f7", "#2370cd", "#f47230", NEUTRAL]
    vals = np.array([[(d.sttl == 31).mean(), (d.sttl == 62).mean(), (d.sttl == 254).mean(),
                      (~d.sttl.isin([31, 62, 254])).mean()] for _, d in groups])
    fig, ax = plt.subplots(figsize=(W1, 1.7))
    left = np.zeros(len(groups))
    for j in range(4):
        ax.barh([g for g, _ in groups], vals[:, j], left=left, color=cols[j], label=labs[j], height=.62,
                edgecolor="white", linewidth=1)
        for i, v in enumerate(vals[:, j]):
            if v > .07:
                ax.text(left[i] + v / 2, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if j in (1,) else INK)
        left += vals[:, j]
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(False); ax.set_xlabel("Share of flows")
    ax.legend(ncol=4, fontsize=6.3, loc="lower center", bbox_to_anchor=(.45, 1.0), handlelength=1, columnspacing=.8)
    save(fig, "fig05_sttl_shift")


# ------------------------------------------------------------------ 6. correlation heatmap
def fig_corr():
    num = [c for c in feature_columns(tr_raw) if pd.api.types.is_numeric_dtype(tr_raw[c])]
    c = tr_raw[num].corr().fillna(0)
    fig, ax = plt.subplots(figsize=(W1, 3.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f2a0a0", "#c62f30"])
    im = ax.imshow(c.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)), num, rotation=90, fontsize=4.6); ax.set_yticks(range(len(num)), num, fontsize=4.6)
    ax.grid(False); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    ax.set_title(f"Pearson correlation, numeric features (train); {E['quality']['pairs_over_095']} pairs with |r| > 0.95",
                 fontsize=7, loc="left")
    save(fig, "fig06_correlation")


# ------------------------------------------------------------------ 7. feature distributions
def fig_feature_dists():
    feats = ["sttl", "dttl", "sbytes", "dbytes", "rate", "sload", "smean", "ct_srv_src"]
    fig, axes = plt.subplots(2, 4, figsize=(W2, 2.6))
    for ax, f in zip(axes.flat, feats):
        x = np.log1p(tr_raw[f].clip(lower=0))
        bins = np.linspace(x.min(), x.max(), 40)
        for lab, val, c in [("Normal", 0, "#257de0"), ("Attack", 1, "#f47230")]:
            ax.hist(x[tr_raw[TARGET] == val], bins=bins, density=True, alpha=.55, color=c, label=lab, lw=0)
        ax.set_title(f"log1p({f})", fontsize=7); ax.set_yticks([]); ax.grid(False)
    axes.flat[0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Normal vs attack distributions in the training partition (densities)", fontsize=8, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig07_feature_distributions")


# ------------------------------------------------------------------ 8. confusion matrices
def fig_confusion():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.0))
    for ax, m in zip(axes, MODELS):
        e = R["e1"][m]
        mat = np.array([[e["tn"], e["fp"]], [e["fn"], e["tp"]]])
        rates = mat / mat.sum(axis=1, keepdims=True)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#338ced", "#0e3d7e"])
        ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}\n({100 * rates[i, j]:.1f}%)", ha="center", va="center", fontsize=7,
                        color="white" if rates[i, j] > .55 else INK)
        ax.set_xticks([0, 1], ["Pred. normal", "Pred. attack"]); ax.set_yticks([0, 1], ["Normal", "Attack"])
        ax.set_title(m, fontsize=8); ax.grid(False); ax.tick_params(length=0)
        [s.set_visible(False) for s in ax.spines.values()]
    fig.suptitle("E1 confusion matrices on the official test set (threshold 0.5; row percentages)", fontsize=8, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig08_confusion_e1")


# ------------------------------------------------------------------ 9. ROC and PR (E1)
def fig_roc_pr():
    y = te[TARGET].to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2 * .75, 2.3))
    for m in MODELS:
        p = pvec("E1", m, "All", te.index)
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        a.plot(fpr, tpr, color=COL[m], lw=1.6, label=f"{SHORT[m]} (AUC {R['e1'][m]['roc_auc']:.3f})")
        b.plot(rc, pr, color=COL[m], lw=1.6, label=f"{SHORT[m]} (AP {R['e1'][m]['average_precision']:.3f})")
        e = R["e1"][m]
        a.scatter(e["fpr"], e["recall"], color=COL[m], s=22, edgecolor="white", lw=1.2, zorder=4)
    a.plot([0, 1], [0, 1], color=NEUTRAL, lw=.7, ls="--")
    a.set_xlabel("False-positive rate"); a.set_ylabel("Attack recall (TPR)"); a.set_title("ROC (dots: threshold 0.5)", loc="left")
    b.set_xlabel("Recall"); b.set_ylabel("Precision"); b.set_ylim(.5, 1.01); b.set_title("Precision–recall", loc="left")
    a.legend(loc="lower right", fontsize=6.3); b.legend(loc="lower left", fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig09_roc_pr_e1")


# ------------------------------------------------------------------ 10. E2 recall by category (10 seeds) with E1 marks
def fig_e2_recall():
    fig, ax = plt.subplots(figsize=(W2, 2.5))
    x = np.arange(len(CATEGORIES)); w = .26
    for j, m in enumerate(MODELS):
        d = runs[(runs.model == m) & (runs.experiment == "E2")].groupby("category").recall
        mu, lo, hi = d.mean().loc[CATEGORIES], d.min().loc[CATEGORIES], d.max().loc[CATEGORIES]
        xs = x + (j - 1) * w
        ax.bar(xs, mu, w * .9, color=COL[m], label=f"{SHORT[m]} held-out recall (E2)")
        ax.errorbar(xs, mu, yerr=[(mu - lo).clip(lower=0), (hi - mu).clip(lower=0)], fmt="none", ecolor=INK, elinewidth=.7, capsize=1.6)
        e1 = catr[(catr.model == m) & (catr.category.isin(CATEGORIES))].groupby("category").recall.mean().loc[CATEGORIES]
        ax.scatter(xs, e1, marker="_", s=60, color=INK, lw=1.2, zorder=4, label="Same category seen in training (E1)" if j == 0 else None)
    ax.set_xticks(x, [CAT_LABEL[c] for c in CATEGORIES]); ax.set_ylim(0, 1.05); ygrid_only(ax)
    ax.set_ylabel("Recall on the category")
    ax.legend(ncol=4, fontsize=6.3, loc="lower center", bbox_to_anchor=(.5, 1.0), handlelength=1.2)
    ax.text(1.0, -0.14, f"Bars: mean of {R['n_seeds']} seeds; whiskers: min–max across seeds; threshold 0.5",
            transform=ax.transAxes, ha="right", va="top", fontsize=6, color=INK2)
    save(fig, "fig10_e2_recall_by_category")


# ------------------------------------------------------------------ 11. dumbbell E1 vs E2 per model
def fig_dumbbell():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.4), sharey=True)
    y = np.arange(len(CATEGORIES))
    for ax, m in zip(axes, MODELS):
        e1 = [R["e2"][m][c]["e1_recall"] for c in CATEGORIES]
        e2 = [R["e2"][m][c]["recall"] for c in CATEGORIES]
        for i in range(len(y)):
            ax.plot([e2[i], e1[i]], [y[i], y[i]], color=NEUTRAL, lw=1.4, zorder=1)
        ax.scatter(e1, y, color=INK, s=16, zorder=3, label="E1 (seen)")
        ax.scatter(e2, y, color=COL[m], s=22, zorder=4, edgecolor="white", lw=.8, label="E2 (held out)")
        ax.set_title(m, fontsize=8); ax.set_xlim(.35, 1.02); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Recall")
        ax.legend(loc="lower left", fontsize=6.2, handletextpad=.2)
    axes[0].set_yticks(y, [CAT_LABEL[c] for c in CATEGORIES]); axes[0].invert_yaxis()
    fig.suptitle("Recall when a category is seen in training (E1) vs held out (E2), seed 42", fontsize=8, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig11_e1_vs_e2_dumbbell")


# ------------------------------------------------------------------ 12. heatmap recall
def fig_heatmap():
    mat = np.array([[R["e2"][m][c]["recall"] for c in CATEGORIES] for m in MODELS])
    fig, ax = plt.subplots(figsize=(W2 * .72, 1.35))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
    im = ax.imshow(mat, cmap=cmap, vmin=0.4, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(len(CATEGORIES)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color="white" if mat[i, j] > .8 else INK)
    ax.set_xticks(range(len(CATEGORIES)), [CAT_LABEL[c] for c in CATEGORIES]); ax.set_yticks(range(3), [SHORT[m] for m in MODELS])
    ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.01); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    ax.set_title("Held-out (E2) recall, seed 42, threshold 0.5", loc="left", fontsize=7.5)
    save(fig, "fig12_e2_recall_heatmap")


# ------------------------------------------------------------------ 13. E2 normal FPR
def fig_e2_fpr():
    fig, ax = plt.subplots(figsize=(W2, 2.0))
    x = np.arange(len(CATEGORIES)); w = .26
    for j, m in enumerate(MODELS):
        ax.bar(x + (j - 1) * w, [R["e2"][m][c]["fpr"] for c in CATEGORIES], w * .9, color=COL[m], label=SHORT[m])
        ax.axhline(R["e1"][m]["fpr"], color=COL[m], lw=.9, ls="--")
    ax.set_xticks(x, [CAT_LABEL[c] for c in CATEGORIES]); ygrid_only(ax)
    ax.set_ylabel("False-positive rate\n(37,000 normal test flows)")
    ax.legend(ncol=3, fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Normal-traffic FPR in each E2 run (dashed: E1 FPR of the same model)", loc="left")
    save(fig, "fig13_e2_fpr")


# ------------------------------------------------------------------ 14. seed variability
def fig_seeds():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1 * 1.25, 1.9))
    rng = np.random.default_rng(0)
    for j, m in enumerate(MODELS):
        e1 = runs[(runs.model == m) & (runs.experiment == "E1")].fpr
        fz = runs[(runs.model == m) & (runs.category == "Fuzzers")].recall
        for ax, v in [(a, e1), (b, fz)]:
            ax.scatter(j + rng.uniform(-.12, .12, len(v)), v, color=COL[m], s=12, alpha=.85, edgecolor="white", lw=.4)
            ax.hlines(v.mean(), j - .25, j + .25, color=INK, lw=1)
    for ax, t in [(a, "E1 false-positive rate"), (b, "E2 Fuzzers recall")]:
        ax.set_xticks(range(3), [SHORT[m] for m in MODELS]); ax.set_title(t, loc="left", fontsize=7.5); ax.grid(axis="x", visible=False)
    fig.suptitle(f"Spread across {R['n_seeds']} seeds (full CV each; line = mean)", fontsize=7.5, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig14_seed_spread")


# ------------------------------------------------------------------ 15. operating thresholds
def fig_threshold():
    y = te[TARGET].to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    for m in MODELS:
        p = pvec("E1", m, "All", te.index)
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, color=COL[m], lw=1.4, label=SHORT[m])
        for rule, mk in [("default_0.5", "o"), ("val_max_F1", "^"), ("val_FPR_1pct", "s")]:
            r = th[(th.model == m) & (th.heldout == "All") & (th.rule == rule)].iloc[0]
            a.scatter(r.test_fpr, r.test_recall, marker=mk, s=24, color=COL[m], edgecolor=INK, lw=.5, zorder=4)
    for lab, mk in [("t = 0.5", "o"), ("validation max-F1", "^"), ("validation FPR ≤ 1%", "s")]:
        a.scatter([], [], marker=mk, s=24, color="white", edgecolor=INK, lw=.6, label=lab)
    a.set_xscale("log"); a.set_xlim(1e-3, 1); a.set_ylim(.5, 1.005)
    a.set_xlabel("FPR on normal test flows (log scale)"); a.set_ylabel("Attack recall")
    a.legend(fontsize=6, loc="lower right", ncol=2); a.set_title("E1 test ROC with operating points", loc="left")
    rules = ["default_0.5", "val_max_F1", "val_FPR_1pct"]; x = np.arange(3); w = .26
    for j, m in enumerate(MODELS):
        fp = [th[(th.model == m) & (th.heldout == "All") & (th.rule == r)].test_fp.iloc[0] for r in rules]
        b.bar(x + (j - 1) * w, fp, w * .9, color=COL[m], label=SHORT[m])
    b.set_xticks(x, ["t = 0.5", "Val. max-F1", "Val. FPR ≤ 1%"]); ygrid_only(b)
    b.set_ylabel("False alarms on 37,000\nnormal test flows"); b.legend(fontsize=6.3)
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    b.set_title("Alert burden by threshold rule", loc="left")
    fig.tight_layout()
    save(fig, "fig15_thresholds")


# ------------------------------------------------------------------ 16. base rate vs precision
def fig_prevalence():
    pi = np.logspace(-4, np.log10(.5), 200)
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for m in MODELS:
        for rule, ls in [("default_0.5", "-"), ("val_FPR_1pct", "--")]:
            r = th[(th.model == m) & (th.heldout == "All") & (th.rule == rule)].iloc[0]
            prec = r.test_recall * pi / (r.test_recall * pi + r.test_fpr * (1 - pi))
            ax.plot(pi, prec, color=COL[m], lw=1.3, ls=ls)
    for m in MODELS:
        ax.plot([], [], color=COL[m], lw=1.3, label=SHORT[m])
    ax.plot([], [], color=INK2, ls="-", label="t = 0.5"); ax.plot([], [], color=INK2, ls="--", label="val. FPR ≤ 1%")
    ax.axvline(te[TARGET].mean(), color=NEUTRAL, lw=.8); ax.text(te[TARGET].mean() * .93, .03, "test set\nmix", ha="right", fontsize=6, color=INK2)
    ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_xlabel("Share of traffic that is malicious (base rate)")
    ax.set_ylabel("Precision of alerts"); ax.legend(fontsize=6, loc="upper left", ncol=2)
    ax.set_title("Expected alert precision vs base rate (test recall & FPR fixed)", loc="left", fontsize=7.2)
    save(fig, "fig16_base_rate_precision")


# ------------------------------------------------------------------ 17. ablation
def fig_ablation():
    full = s42.assign(variant="full")
    allab = pd.concat([full, ab], ignore_index=True)
    variants = ["full", "no_TTL", "no_TTL_no_proto", "no_engineered"]
    vlab = ["All features", "No TTL", "No TTL,\nno proto", "No engineered"]
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.1))
    metrics = [("E1", "fpr", "E1 false-positive rate"), ("E2mean", "recall", "E2 mean held-out recall"),
               ("Fuzzers", "recall", "E2 Fuzzers recall")]
    x = np.arange(len(variants)); w = .26
    for ax, (which, col, title) in zip(axes, metrics):
        for j, m in enumerate(MODELS):
            vals = []
            for v in variants:
                d = allab[(allab.model == m) & (allab.variant == v)]
                if which == "E1":
                    vals.append(d[d.experiment == "E1"][col].iloc[0])
                elif which == "E2mean":
                    vals.append(d[d.experiment == "E2"][col].mean())
                else:
                    vals.append(d[d.category == "Fuzzers"][col].iloc[0])
            ax.bar(x + (j - 1) * w, vals, w * .9, color=COL[m], label=SHORT[m])
        ax.set_xticks(x, vlab, fontsize=6); ax.set_title(title, loc="left", fontsize=7.5); ygrid_only(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=6.3, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.02))
    fig.suptitle("Shortcut and feature ablation (seed 42, each variant re-tuned with CV)", fontsize=8, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig17_ablation")


# ------------------------------------------------------------------ 18. permutation importance
def fig_importance():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.6))
    for ax, m in zip(axes, MODELS):
        a = imp[(imp.model == m) & (imp.fit == "E1")].set_index("feature")
        b = imp[(imp.model == m) & (imp.fit == "E2_Fuzzers")].set_index("feature")
        top = (a.importance_mean + b.importance_mean).sort_values(ascending=False).head(8).index[::-1]
        y = np.arange(len(top)); h = .38
        ax.barh(y + h / 2, a.loc[top].importance_mean, h * .92, color=COL[m], label="E1 model")
        ax.barh(y - h / 2, b.loc[top].importance_mean, h * .92, color=NEUTRAL, label="Fuzzers-held-out model")
        ax.set_yticks(y, top, fontsize=6.3); ax.set_title(m, fontsize=8); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Drop in validation AP", fontsize=6.8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=INK2, label="E1 model (bars in each model's colour)"),
                        Patch(color=NEUTRAL, label="Fuzzers-held-out model")],
               fontsize=6.3, loc="upper right", bbox_to_anchor=(1.0, .965), ncol=2)
    fig.suptitle("Permutation importance on a training-only validation split (association, not causation)",
                 fontsize=8, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "fig18_permutation_importance")


# ------------------------------------------------------------------ 19. why Fuzzers is missed
def fig_fuzzers():
    f = nd[(nd.model == "XGBoost") & (nd.heldout == "Fuzzers")]
    rec = te.loc[f.test_row]; miss = (f.prob < .5).to_numpy()
    groups = [("Fuzzers missed", rec[miss], "#f47230"), ("Fuzzers detected", rec[~miss], "#00b894"),
              ("Normal (test)", te[te[CATEGORY] == "Normal"], "#257de0")]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 2.0))
    for ax, title, fn in [(axes[0], "sttl = 254", lambda g: (g.sttl == 254).mean()),
                          (axes[1], "Server replied (dpkts > 0)", lambda g: (g.dpkts > 0).mean())]:
        shares = [fn(g) for _, g, _ in groups]
        ax.bar(range(3), shares, .62, color=[c for *_, c in groups])
        for i, v in enumerate(shares):
            ax.text(i, v + .02, f"{100 * v:.0f}%", ha="center", fontsize=6.3)
        ax.set_xticks(range(3), ["Missed", "Detected", "Normal"], fontsize=6.3); ax.set_ylim(0, 1.12); ygrid_only(ax)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.set_title(title, loc="left", fontsize=7.3)
    for ax, feat, title, lt in [(axes[2], "rate", "Packets/s (ECDF)", 1), (axes[3], "dur", "Duration, s (ECDF)", .01)]:
        for lab, g, c in groups:
            v = np.sort(g[feat].to_numpy()); ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1.3, label=lab)
        ax.set_xscale("symlog", linthresh=lt); ax.set_title(title, loc="left", fontsize=7.3); ax.set_ylim(0, 1)
    fig.legend(*axes[3].get_legend_handles_labels(), fontsize=6.3, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.03))
    fig.suptitle("XGBoost, Fuzzers held out: missed vs detected Fuzzers vs normal", fontsize=8, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "fig19_fuzzers_errors")


# ------------------------------------------------------------------ 20. nearest-neighbour label vs recall
def fig_nn():
    nn = pd.DataFrame(R["nn_label"])
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for m in MODELS:
        d = nn[nn.model == m]
        rec = 1 - d.missed / d.n
        ax.scatter(d.nn_normal_share, rec, color=COL[m], s=26, edgecolor="white", lw=.8, label=SHORT[m], zorder=3)
    d = nn[nn.model == "XGBoost"].set_index("heldout")
    ax.annotate("Fuzzers (all three models)", (d.loc["Fuzzers"].nn_normal_share, 1 - d.loc["Fuzzers"].missed / d.loc["Fuzzers"].n),
                xytext=(-8, 0), textcoords="offset points", fontsize=6.3, color=INK2, ha="right", va="center")
    ax.annotate("other eight categories", xy=(0.012, 0.985), xycoords=("axes fraction", "axes fraction"),
                xytext=(.32, .80), textcoords="axes fraction", fontsize=6.3, color=INK2,
                arrowprops={"arrowstyle": "-", "color": NEUTRAL, "lw": .6})
    ax.set_xlabel("Held-out flows whose nearest training neighbour is Normal")
    ax.set_ylabel("Held-out recall (E2)"); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(fontsize=6.3, loc="lower center", ncol=3, bbox_to_anchor=(.5, 1.0))
    ax.set_title("E2 recall vs nearest-neighbour label of held-out flows (seed 42)", loc="left", fontsize=7.2, pad=16)
    save(fig, "fig20_nearest_neighbour")


# ------------------------------------------------------------------ 21. near-duplicate sensitivity
def fig_neardup():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1 * 1.3, 2.0))
    tols = sorted(ndr.tolerance.unique())
    for m in MODELS:
        d = ndr[ndr.model == m].groupby("tolerance")
        a.plot(tols, d.recall_kept.mean().loc[tols], marker="o", ms=3.5, color=COL[m], lw=1.3, label=SHORT[m])
        fz = ndr[(ndr.model == m) & (ndr.heldout == "Fuzzers")].set_index("tolerance")
        b.plot(tols, fz.recall_kept.loc[tols], marker="o", ms=3.5, color=COL[m], lw=1.3)
    kept = ndr[ndr.model == "XGBoost"].groupby("tolerance").kept_share.mean()
    for t in tols:
        a.text(t, 1.01, f"{100 * kept.loc[t]:.0f}%", ha="center", fontsize=5.6, color=INK2, transform=a.get_xaxis_transform())
    a.set_title("Mean E2 recall, far flows only", loc="left", fontsize=7.2, pad=14); b.set_title("Fuzzers recall, far flows only", loc="left", fontsize=7.2, pad=14)
    for ax in (a, b):
        ax.set_xlabel("Distance tolerance (std. units)")
    a.set_ylim(top=1.0); fig.legend(*a.get_legend_handles_labels(), fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(.5, -0.08))
    a.text(-0.02, 1.075, "share of flows kept:", fontsize=5.6, color=INK2, transform=a.transAxes)
    fig.tight_layout()
    save(fig, "fig21_near_duplicate")


# ------------------------------------------------------------------ 22. isolation forest
def fig_iforest():
    d = iso[iso.rule == "val_p99"].set_index("heldout")
    cats = ["All"] + CATEGORIES
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.1), gridspec_kw={"width_ratios": [3, 1]})
    x = np.arange(len(cats)); w = .26
    for j, (col, lab, c) in enumerate([("if_recall", "Isolation Forest (normal-only)", "#6a4ce2"),
                                       ("xgb_recall", "XGBoost", "#00b894"), ("hybrid_recall", "Either fires (OR)", "#f2a600")]):
        a.bar(x + (j - 1) * w, d.loc[cats, col], w * .9, color=c, label=lab)
    a.set_xticks(x, ["E1 (all)"] + [CAT_LABEL[c] for c in CATEGORIES], fontsize=6.3); a.set_ylim(0, 1.05); ygrid_only(a)
    a.set_ylabel("Recall"); a.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    vals = [d.loc["All", "if_fpr"], d.loc["All", "xgb_fpr"], d.loc["All", "hybrid_fpr"]]
    b.bar(range(3), vals, .6, color=["#6a4ce2", "#00b894", "#f2a600"])
    for i, v in enumerate(vals):
        b.text(i, v + .01, f"{v:.3f}", ha="center", fontsize=6)
    b.set_xticks(range(3), ["IF", "XGB", "OR"]); ygrid_only(b); b.set_title("E1 normal FPR", loc="left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig22_isolation_forest")


# ------------------------------------------------------------------ 23. score distributions
def fig_scores():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 1.9), sharey=True)
    for ax, m in zip(axes, MODELS):
        sub = te[te[CATEGORY].isin(["Normal", "Fuzzers"])]
        p = pvec("E2", m, "Fuzzers", sub.index)
        bins = np.linspace(0, 1, 41)
        for lab, cat, c in [("Normal", "Normal", "#257de0"), ("Fuzzers (held out)", "Fuzzers", "#f47230")]:
            ax.hist(p[(sub[CATEGORY] == cat).to_numpy()], bins=bins, density=True, alpha=.6, color=c, label=lab, lw=0)
        ax.axvline(.5, color=INK, lw=.8, ls="--"); ax.set_title(m, fontsize=8); ax.set_xlabel("Predicted attack probability")
        ax.grid(False)
    axes[0].set_ylabel("Density"); axes[0].legend(fontsize=6.3)
    fig.suptitle("Score distributions with Fuzzers held out (dashed: threshold 0.5)", fontsize=8, x=.01, ha="left")
    fig.tight_layout()
    save(fig, "fig23_score_distributions")


# ------------------------------------------------------------------ 24. timing
def fig_timing():
    t = timing.set_index("model").loc[MODELS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 1.6))
    a.barh(range(3), t.fit_s, color=[COL[m] for m in MODELS]); b.barh(range(3), t.us_per_flow, color=[COL[m] for m in MODELS])
    for ax, col, fmt in [(a, "fit_s", "{:.1f} s"), (b, "us_per_flow", "{:.1f} µs")]:
        for i, v in enumerate(t[col]):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=6.3)
        ax.set_yticks(range(3), [SHORT[m] for m in MODELS]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, t[col].max() * 1.45)
    a.set_title("Training time (1 thread)", loc="left", fontsize=7.3); b.set_title("Prediction per flow", loc="left", fontsize=7.3)
    fig.tight_layout()
    save(fig, "fig24_timing")


if __name__ == "__main__":
    for fn in [fig_workflow, fig_protocol, fig_classes, fig_duplicates, fig_sttl, fig_corr, fig_feature_dists,
               fig_confusion, fig_roc_pr, fig_e2_recall, fig_dumbbell, fig_heatmap, fig_e2_fpr, fig_seeds,
               fig_threshold, fig_prevalence, fig_ablation, fig_importance, fig_fuzzers, fig_nn, fig_neardup,
               fig_iforest, fig_scores, fig_timing]:
        fn()
