"""Collects results/final/* into report tables (results/final/report_data.json) and draws the
final-report figures (figures/final/). Run after run_final.py stages."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

import run_pr02 as base

F = Path("results/final"); FIG = Path("figures/final"); FIG.mkdir(parents=True, exist_ok=True)
MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "XGBoost": "XGB"}
CATS = [c for c in base.EXPECTED if c != "Normal"]
COL = {"Logistic Regression": "#4C72B0", "Random Forest": "#55A868", "XGBoost": "#C44E52"}
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6})

tr_raw, te, _ = base.load_data(Path("data"))
tr, _ = base.clean_train(tr_raw)
out = {}

# ---------------- seed 42 main results
runs = pd.read_csv(F / "seeds_runs.csv"); s42 = runs[runs.seed == 42]
probs = pd.read_parquet(F / "seed42_probs.parquet")
e1 = s42[s42.experiment == "E1"].set_index("model")
out["e1"] = {m: {k: float(e1.loc[m, k]) for k in ["recall", "fpr", "precision", "f1", "roc_auc", "fp", "fn", "fit_s", "pred_s"]}
             for m in MODELS}
for m in MODELS:
    p = probs[(probs.exp == "E1") & (probs.model == m)].set_index("test_row").prob.loc[te.index].to_numpy()
    y = te.label.to_numpy(); pr = p >= .5
    out["e1"][m].update({"accuracy": float((pr == y).mean()), "tp": int((pr & (y == 1)).sum()), "tn": int((~pr & (y == 0)).sum())})
    from sklearn.metrics import average_precision_score
    out["e1"][m]["ap"] = float(average_precision_score(y, p))
    out["e1"][m]["per_cat"] = {c: float((p[te.attack_cat.eq(c).to_numpy()] >= .5).mean()) for c in CATS}

e2 = s42[s42.experiment == "E2"]
ov = {}
for c in CATS:
    trc = tr[tr.attack_cat != c]; feat = [x for x in tr.columns if x not in ["id", "attack_cat", "label"]]
    hs = set(pd.util.hash_pandas_object(trc[feat].astype(str), index=False).tolist())
    h = pd.util.hash_pandas_object(te.loc[te.attack_cat == c, feat].astype(str), index=False)
    ov[c] = float(np.isin(h.to_numpy(), list(hs)).mean())
out["e2"] = {c: {"n": int(base.EXPECTED[c][1]), "exact_overlap": ov[c],
                 **{m: {"recall": float(e2[(e2.model == m) & (e2.category == c)].recall.iloc[0]),
                        "fpr": float(e2[(e2.model == m) & (e2.category == c)].fpr.iloc[0]),
                        "fn": int(e2[(e2.model == m) & (e2.category == c)].fn.iloc[0])} for m in MODELS}}
             for c in CATS}
for m in MODELS:
    r = [out["e2"][c][m]["recall"] for c in CATS]; s = [out["e1"][m]["per_cat"][c] for c in CATS]
    out.setdefault("e2_summary", {})[m] = {"mean_e2": float(np.mean(r)), "mean_e1": float(np.mean(s)),
        "gap": float(np.mean(s) - np.mean(r)),
        "fpr_min": float(min(out["e2"][c][m]["fpr"] for c in CATS)), "fpr_max": float(max(out["e2"][c][m]["fpr"] for c in CATS)),
        "fn_total": int(sum(out["e2"][c][m]["fn"] for c in CATS)),
        "e2_fit_s_total": float(e2[e2.model == m].fit_s.sum())}

# Wilson for Worms / Fuzzers
def wilson(k, n): return [float(x) for x in base.wilson(k, n)]
out["wilson"] = {c: {m: wilson(round(out["e2"][c][m]["recall"] * out["e2"][c]["n"]), out["e2"][c]["n"]) for m in MODELS}
                 for c in CATS}

# ---------------- seeds (10 seeds)
fixed = pd.concat([pd.read_csv(f) for f in glob.glob(str(F / "seeds_fixed_*.csv"))], ignore_index=True) if glob.glob(str(F / "seeds_fixed_*.csv")) else pd.DataFrame()
old = pd.read_csv("results/pr02/seed_sensitivity.csv"); old = old[old.seed.isin([7, 21])]
cols = ["seed", "model", "experiment", "category", "recall", "fpr"]
allseeds = pd.concat([runs[cols].assign(protocol="full_cv"), old[cols].assign(protocol="full_cv_pr02"),
                      fixed[cols + ["protocol"]] if len(fixed) else None], ignore_index=True)
allseeds.to_csv(F / "seeds_all.csv", index=False)
seedtab = {}
for m in MODELS:
    d = allseeds[allseeds.model == m]
    e1s = d[d.experiment == "E1"]; e2s = d[d.experiment == "E2"]
    mean_e2 = e2s.groupby("seed").recall.mean()
    fz = e2s[e2s.category == "Fuzzers"].recall
    seedtab[m] = {"n_seeds": int(e1s.seed.nunique()),
        "e1_recall": [float(e1s.recall.mean()), float(e1s.recall.std(ddof=1))],
        "e1_fpr": [float(e1s.fpr.mean()), float(e1s.fpr.std(ddof=1))],
        "e2_mean": [float(mean_e2.mean()), float(mean_e2.std(ddof=1))],
        "fuzzers": [float(fz.mean()), float(fz.std(ddof=1)), float(fz.min()), float(fz.max())],
        "max_cat_sd": float(e2s.groupby("category").recall.std(ddof=1).max()),
        "max_cat_sd_name": str(e2s.groupby("category").recall.std(ddof=1).idxmax())}
out["seeds"] = seedtab

# ---------------- threshold
th = pd.read_csv(F / "threshold_results.csv")
out["threshold"] = {}
for m in MODELS:
    for rule in ["default_0.5", "val_max_F1", "val_FPR_1pct"]:
        r = th[(th.model == m) & (th.heldout == "All") & (th.rule == rule)].iloc[0]
        ee = th[(th.model == m) & (th.heldout != "All") & (th.rule == rule)]
        prec = r.test_tp / (r.test_tp + r.test_fp)
        def prev_prec(pi): return float(r.test_recall * pi / (r.test_recall * pi + r.test_fpr * (1 - pi)))
        out["threshold"][f"{m}|{rule}"] = {"t": float(r.threshold), "val_fpr": float(r.val_fpr), "val_recall": float(r.val_recall),
            "test_recall": float(r.test_recall), "test_fpr": float(r.test_fpr), "test_fp": int(r.test_fp),
            "precision": float(prec), "prec_1pct": prev_prec(.01), "prec_10pct": prev_prec(.10),
            "e2_mean_recall": float(ee.test_recall.mean()), "e2_fuzzers": float(ee[ee.heldout == "Fuzzers"].test_recall.iloc[0]),
            "e2_generic": float(ee[ee.heldout == "Generic"].test_recall.iloc[0]),
            "e2_min": float(ee.test_recall.min()), "e2_min_cat": str(ee.loc[ee.test_recall.idxmin(), "heldout"]),
            "e2_fpr_mean": float(ee.test_fpr.mean())}
# default-threshold precision at 1% prevalence for reference
# ---------------- ablation
ab = pd.read_csv(F / "ablation_results.csv")
out["ablation"] = {}
for v, g in ab.groupby("variant"):
    for m in MODELS:
        gm = g[g.model == m].set_index("heldout")
        out["ablation"][f"{v}|{m}"] = {"e1_recall": float(gm.loc["All", "recall"]), "e1_fpr": float(gm.loc["All", "fpr"]),
            "e2_mean": float(gm.loc[CATS, "recall"].mean()), "fuzzers": float(gm.loc["Fuzzers", "recall"]),
            "generic": float(gm.loc["Generic", "recall"]), "exploits": float(gm.loc["Exploits", "recall"])}

# ---------------- near duplicates
nd = pd.read_csv(F / "neardup_results.csv")
out["neardup"] = {c: {str(t): {"kept_share": float(nd[(nd.heldout == c) & (nd.tolerance == t) & (nd.model == "XGBoost")].kept_share.iloc[0]),
                               **{m: float(nd[(nd.heldout == c) & (nd.tolerance == t) & (nd.model == m)].recall_kept.iloc[0]) for m in MODELS}}
                      for t in [0.0, 0.5, 2.0]} for c in CATS}
# ---------------- errors
out["fuzz_profile"] = pd.read_csv(F / "fuzzers_miss_profile.csv").to_dict("records")
out["nn_vs_miss"] = pd.read_csv(F / "nn_label_vs_miss.csv").to_dict("records")
imp = pd.read_csv(F / "permutation_importance.csv")
out["importance"] = {t: g.sort_values("importance_mean", ascending=False).head(6)[["feature", "importance_mean"]].to_dict("records")
                     for t, g in imp.groupby("model_fit")}
# data facts
out["sttl"] = {"train_normal_254": float((tr_raw[tr_raw.label == 0].sttl == 254).mean()),
               "test_normal_254": float((te[te.label == 0].sttl == 254).mean()),
               "train_attack_254": float((tr_raw[tr_raw.label == 1].sttl == 254).mean())}
out["timing"] = {r["model"]: r for r in json.load(open(F / "timing.json"))}
out["iforest"] = pd.read_csv(F / "iforest_results.csv").to_dict("records")
out["iforest_fp"] = pd.read_csv(F / "iforest_fp_profile.csv").to_dict("records")[0]
out["significance"] = pd.read_csv(F / "model_significance.csv").to_dict("records")
out["fuzz_rf_xgb"] = pd.read_csv(F / "fuzzers_rf_vs_xgb.csv").to_dict("records")[0]
out["eng_auc"] = pd.read_csv(F / "engineered_feature_auc.csv").to_dict("records")
out["eng_ablation"] = pd.read_csv(F / "engineered_feature_ablation.csv").to_dict("records")
open(F / "report_data.json", "w").write(json.dumps(out, indent=1).replace("NaN", "null"))

# ================= figures
# Fig 1: sttl shares
def shares(d):
    v = d.sttl
    return [float((v == 31).mean()), float((v == 62).mean()), float((v == 254).mean()), float((~v.isin([31, 62, 254])).mean())]
groups = [("Train normal", tr_raw[tr_raw.label == 0]), ("Test normal", te[te.label == 0]),
          ("Train attack", tr_raw[tr_raw.label == 1]), ("Test attack", te[te.label == 1])]
fig, ax = plt.subplots(figsize=(3.35, 1.55))
left = np.zeros(len(groups)); labs = ["sttl = 31", "sttl = 62", "sttl = 254", "other"]
colors = ["#9ecae1", "#4292c6", "#d94801", "#bdbdbd"]
vals = np.array([shares(d) for _, d in groups])
for j in range(4):
    ax.barh([g for g, _ in groups], vals[:, j], left=left, color=colors[j], label=labs[j], height=.62, edgecolor="white", linewidth=.4)
    for i, v in enumerate(vals[:, j]):
        if v > .08: ax.text(left[i] + v / 2, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=6.5, color="black")
    left += vals[:, j]
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Share of flows"); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.legend(ncol=4, fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0), handlelength=1, columnspacing=.8)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(pad=.3); fig.savefig(FIG / "fig1_sttl.png", dpi=300); plt.close(fig)

# Fig 2: E2 recall by category with seed range
fig, ax = plt.subplots(figsize=(3.35, 1.95))
x = np.arange(len(CATS)); w = .27
for j, m in enumerate(MODELS):
    d = allseeds[(allseeds.model == m) & (allseeds.experiment == "E2")].groupby("category").recall
    mu = d.mean().loc[CATS]; lo = d.min().loc[CATS]; hi = d.max().loc[CATS]
    ax.bar(x + (j - 1) * w, mu, w, color=COL[m], label=SHORT[m], yerr=[(mu - lo).clip(lower=0), (hi - mu).clip(lower=0)], capsize=1.2,
           error_kw={"elinewidth": .6, "capthick": .6})
    ax.scatter(x + (j - 1) * w, [out["e1"][m]["per_cat"][c] for c in CATS], marker="_", s=22, color="black", linewidths=.9,
               zorder=3, label="E1 recall (seen)" if j == 0 else None)
ax.set_xticks(x, [c if c != "Reconnaissance" else "Recon." for c in CATS], rotation=30, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Held-out recall (E2)")
ax.legend(ncol=4, fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), handlelength=1.2)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(pad=.3); fig.savefig(FIG / "fig2_e2_recall.png", dpi=300); plt.close(fig)

# Fig 3: E1 operating curve for XGBoost with chosen thresholds (curve is descriptive only)
fig, ax = plt.subplots(figsize=(3.35, 1.85))
y = te.label.to_numpy()
for m in MODELS:
    p = probs[(probs.exp == "E1") & (probs.model == m)].set_index("test_row").prob.loc[te.index].to_numpy()
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, color=COL[m], lw=.9, label=SHORT[m])
    for rule, mk in [("default_0.5", "o"), ("val_FPR_1pct", "s")]:
        r = out["threshold"][f"{m}|{rule}"]
        ax.scatter(r["test_fpr"], r["test_recall"], marker=mk, s=14, color=COL[m], edgecolor="black", linewidths=.4, zorder=4)
ax.scatter([], [], marker="o", s=14, color="white", edgecolor="black", label="t = 0.5")
ax.scatter([], [], marker="s", s=14, color="white", edgecolor="black", label="t from train-only val. (FPR 1%)")
ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(.5, 1.005)
ax.set_xlabel("False-positive rate on normal test flows (log)"); ax.set_ylabel("Attack recall")
ax.legend(fontsize=5.8, frameon=False, loc="lower right")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(pad=.3); fig.savefig(FIG / "fig3_threshold.png", dpi=300); plt.close(fig)
print(json.dumps({k: out[k] for k in ["e1", "e2_summary", "seeds"]}, indent=1)[:6000])
