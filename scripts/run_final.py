"""Final-report experiments for the UNSW-NB15 category-holdout study.

One protocol for every number in the final report: the same cleaned training data, the same
fold-local pipeline (zerotrace.FlowFeatures), 3-fold stratified CV over the same grids, the same
pinned library versions (requirements-lock.txt), and a fixed 0.5 test threshold unless a stage
says otherwise. The official test partition is never used to fit, tune or choose anything.

Stages (run in this order; `all` runs every stage):
  main       E1 + E2 (LOACO) for LR, RF and XGBoost over 10 prespecified seeds, full CV each time;
             seed-42 per-record test probabilities are saved for the later stages.
  threshold  operating thresholds chosen on a training-only validation split (rules fixed in advance:
             maximise validation F1; or the lowest threshold with validation FPR <= 1%), then applied to test.
  ablation   E1 + E2 with TTL fields removed, with TTL + proto removed, and without the four engineered
             features (each variant re-tuned with CV).
  neardup    nearest training neighbour of every held-out test flow; E2 recall after removing near-duplicates.
  errors     Fuzzers miss profile, nearest-neighbour label vs miss, and permutation importance on a
             training-only validation split for all three models.
  iforest    Isolation Forest trained on normal training flows only, alone and OR-ed with XGBoost.
  stats      McNemar tests and bootstrap CIs for paired model differences (E1, and E2 Fuzzers).
  features   training-only univariate ROC-AUC of the engineered features.
  timing     single-thread fit and prediction time per model (E1, seed-42 hyperparameters).

Usage:
  python scripts/run_final.py --stage all            # everything (about 1 hour on a 10-core laptop)
  python scripts/run_final.py --stage main           # one stage
  python scripts/run_final.py --stage all --quick    # small-sample smoke test (few minutes) -> results/quick/
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(REPO))  # import zerotrace without installing it
os.chdir(REPO)  # every path in this script is relative to the repository root


import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from zerotrace import (CATEGORIES, CATEGORY, MODELS, SEEDS, TARGET, FlowFeatures, clean_train,
                       feature_columns, fit_eval, fit_fixed, heldout_split, load_data,
                       mcnemar, row_hashes)
from zerotrace.config import PRIMARY_SEED, TTL_FEATURES
from zerotrace.features import ENGINEERED

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT = Path("results/final")
SEED_LIST = list(SEEDS)
QUICK = False


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def get_data():
    tr_raw, te, info = load_data(Path("data"), check_hash=not QUICK)
    tr, clean = clean_train(tr_raw)
    if QUICK:   # stratified subsample so every stage runs end to end in minutes
        tr = tr.sample(frac=1, random_state=0).groupby(CATEGORY).head(1500).reset_index(drop=True)
        te = te.sample(frac=1, random_state=0).groupby(CATEGORY).head(800).sort_index()
    return tr_raw, tr, te, {**info, **clean}


def split_for(tr, te, cat):
    return (tr, te) if cat == "All" else heldout_split(tr, te, cat)


def heldout_recall(sub, prob, cat, threshold=0.5):
    cm = (sub[CATEGORY] == cat).to_numpy()
    return int((prob[cm] >= threshold).sum()), int(cm.sum())


def run_row(seed, model, cat, sub, prob, m):
    """One results row. For E2, recall/fn/tp refer to the held-out category, fpr to normal flows."""
    row = {"seed": seed, "model": model, "experiment": "E1" if cat == "All" else "E2", "category": cat,
           "fpr": m["fpr"], "fp": m["fp"], "tn": m["tn"], "roc_auc": m["roc_auc"],
           "average_precision": m["average_precision"], "best_params": m["best_params"],
           "cv_best_f1": m["cv_best_f1"], "fit_and_cv_s": m["fit_and_cv_seconds"], "pred_s": m["prediction_seconds"]}
    if cat == "All":
        row.update({"n_attack": m["tp"] + m["fn"], "tp": m["tp"], "fn": m["fn"], "recall": m["recall"],
                    "precision": m["precision"], "f1": m["f1"], "accuracy": m["accuracy"]})
    else:
        k, n = heldout_recall(sub, prob, cat)
        row.update({"n_attack": n, "tp": k, "fn": n - k, "recall": k / n, "precision": m["precision"],
                    "f1": m["f1"], "accuracy": m["accuracy"]})
    return row


# ------------------------------------------------------------------ main: 10 seeds x 3 models x (E1 + 9 E2)
def stage_main(tr_raw, tr, te, info):
    path, cat_path = OUT / "runs.csv", OUT / "e1_category_recall.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    cat_rows = pd.read_csv(cat_path).to_dict("records") if cat_path.exists() else []
    done = {(r["seed"], r["model"], r["category"]) for r in rows}
    probs_path = OUT / "seed42_probs.parquet"
    probs = [pd.read_parquet(probs_path)] if probs_path.exists() else []
    for seed in SEED_LIST:
        for model in MODELS:
            for cat in ["All"] + CATEGORIES:
                if (seed, model, cat) in done:
                    continue
                trc, sub = split_for(tr, te, cat)
                _, p, m = fit_eval(model, trc, sub, seed)
                rows.append(run_row(seed, model, cat, sub, p, m))
                if cat == "All":
                    for c in ["Normal"] + CATEGORIES:
                        cm = (sub[CATEGORY] == c).to_numpy()
                        cat_rows.append({"seed": seed, "model": model, "category": c, "n": int(cm.sum()),
                                         "flagged": int((p[cm] >= .5).sum())})
                if seed == PRIMARY_SEED:
                    probs.append(pd.DataFrame({"exp": rows[-1]["experiment"], "model": model, "heldout": cat,
                                               "test_row": sub.index, "prob": p}))
                    pd.concat(probs).to_parquet(probs_path, index=False)
                pd.DataFrame(rows).to_csv(path, index=False)
                pd.DataFrame(cat_rows).to_csv(cat_path, index=False)
                log(f"main seed={seed} {model} {cat}: recall={rows[-1]['recall']:.4f} fpr={rows[-1]['fpr']:.4f}")
    # exact feature-vector overlap of each held-out category with the remaining cleaned training data
    feats = feature_columns(tr)
    ov = []
    for cat in CATEGORIES:
        trc, sub = heldout_split(tr, te, cat)
        held = sub[sub[CATEGORY] == cat]
        seen = np.isin(row_hashes(held, feats), row_hashes(trc, feats))
        ov.append({"category": cat, "n": len(held), "exact_seen_n": int(seen.sum()), "exact_seen_share": float(seen.mean())})
    pd.DataFrame(ov).to_csv(OUT / "e2_exact_overlap.csv", index=False)
    log("main done")


def seed42_params():
    r = pd.read_csv(OUT / "runs.csv")
    r = r[r.seed == PRIMARY_SEED]
    return {(m, c): json.loads(p) for m, c, p in zip(r.model, r.category, r.best_params)}


def seed42_probs():
    return pd.read_parquet(OUT / "seed42_probs.parquet")


def prob_vector(probs, exp, model, cat, index):
    p = probs[(probs.exp == exp) & (probs.model == model) & (probs.heldout == cat)].set_index("test_row").prob
    return p.loc[index].to_numpy()


# ------------------------------------------------------------------ threshold
def pick_thresholds(yv, pv):
    """Validation-only rules, fixed before the test partition is scored."""
    neg, pos = yv == 0, yv == 1
    best_f1, t_f1 = -1.0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        pr = pv >= t
        tp, fp, fn = (pr & pos).sum(), (pr & neg).sum(), (~pr & pos).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, t_f1 = f1, float(t)
    # lowest threshold that keeps validation FPR <= 1% (i.e. the most recall at <= 1% false alarms)
    sneg = np.sort(pv[neg])
    q = sneg[int(np.ceil(0.99 * len(sneg))) - 1]
    return {"default_0.5": 0.5, "val_max_F1": t_f1, "val_FPR_1pct": float(np.nextafter(q, 1))}


def stage_threshold(tr_raw, tr, te, info, seed=PRIMARY_SEED):
    rows = []
    for model in MODELS:
        for cat in ["All"] + CATEGORIES:
            trc, sub = split_for(tr, te, cat)
            fit_part, val_part = train_test_split(trc, test_size=0.2, random_state=seed, stratify=trc[CATEGORY])
            best, _, _ = fit_eval(model, fit_part, val_part, seed)
            pv, yv = best.predict_proba(val_part)[:, 1], val_part[TARGET].to_numpy()
            pt, yt = best.predict_proba(sub)[:, 1], sub[TARGET].to_numpy()
            for rule, t in pick_thresholds(yv, pv).items():
                v, s = pv >= t, pt >= t
                rows.append({"model": model, "heldout": cat, "rule": rule, "threshold": t,
                             "val_recall": v[yv == 1].mean(), "val_fpr": v[yv == 0].mean(),
                             "test_recall": s[yt == 1].mean(), "test_fpr": s[yt == 0].mean(),
                             "test_tp": int((s & (yt == 1)).sum()), "test_fp": int((s & (yt == 0)).sum()),
                             "test_n_attack": int((yt == 1).sum()), "test_n_normal": int((yt == 0).sum())})
            pd.DataFrame(rows).to_csv(OUT / "threshold_results.csv", index=False)
            log(f"threshold {model} {cat}")
    log("threshold done")


# ------------------------------------------------------------------ ablation
VARIANTS = {"no_TTL": {"drop": TTL_FEATURES},
            "no_TTL_no_proto": {"drop": TTL_FEATURES + ("proto",)},
            "no_engineered": {"engineer": False}}


def stage_ablation(tr_raw, tr, te, info, seed=PRIMARY_SEED):
    rows = []
    for vname, kw in VARIANTS.items():
        for model in MODELS:
            for cat in ["All"] + CATEGORIES:
                trc, sub = split_for(tr, te, cat)
                _, p, m = fit_eval(model, trc, sub, seed, **kw)
                rows.append({"variant": vname, **run_row(seed, model, cat, sub, p, m)})
                pd.DataFrame(rows).to_csv(OUT / "ablation_results.csv", index=False)
            log(f"ablation {vname} {model}")
    log("ablation done")


# ------------------------------------------------------------------ near duplicates
NUMERIC_EXCLUDE = ("proto", "service", "state", "is_ftp_login")


def nn_embedding(ref):
    """Distance space fitted on the reference (training) rows: log1p + standardise numerics; one-hot
    categoricals scaled by 10 so that a categorical mismatch is never counted as 'near'."""
    num = [c for c in feature_columns(ref) if c not in NUMERIC_EXCLUDE]
    z = np.log1p(ref[num].clip(lower=0).astype(float))
    mu, sd = z.mean(), z.std().replace(0, 1)

    def emb(d, cat_cols=None):
        zz = ((np.log1p(d[num].clip(lower=0).astype(float)) - mu) / sd).to_numpy()
        oh = pd.get_dummies(d[["proto", "service", "state"]].astype(str)).astype(float)
        if cat_cols is not None:
            oh = oh.reindex(columns=cat_cols, fill_value=0.0)
        return zz, oh
    return emb


TOLERANCES = [0.0, 0.25, 0.5, 1.0, 2.0]


def stage_neardup(tr_raw, tr, te, info):
    probs = seed42_probs()
    rows, recs = [], []
    for cat in CATEGORIES:
        trc, sub = heldout_split(tr, te, cat)
        held = sub[sub[CATEGORY] == cat]
        emb = nn_embedding(trc)
        zr, cr = emb(trc)
        cols = sorted(set(cr.columns) | set(pd.get_dummies(held[["proto", "service", "state"]].astype(str)).columns))
        zr, cr = emb(trc, cols)
        zh, ch = emb(held, cols)
        Xr, Xh = np.hstack([zr, cr.to_numpy() * 10]), np.hstack([zh, ch.to_numpy() * 10])
        d, j = NearestNeighbors(n_neighbors=1).fit(Xr).kneighbors(Xh)
        d, j = d[:, 0], j[:, 0]
        nn_label, nn_cat = trc[TARGET].to_numpy()[j], trc[CATEGORY].to_numpy()[j]
        for model in MODELS:
            det = prob_vector(probs, "E2", model, cat, held.index) >= .5
            for tol in TOLERANCES:
                keep = d > max(tol, 1e-9)
                rows.append({"model": model, "heldout": cat, "tolerance": tol, "n": len(d), "kept_n": int(keep.sum()),
                             "kept_share": float(keep.mean()), "recall_all": float(det.mean()),
                             "recall_kept": float(det[keep].mean()) if keep.any() else np.nan})
            recs.append(pd.DataFrame({"model": model, "heldout": cat, "test_row": held.index, "nn_dist": d,
                                      "nn_label": nn_label, "nn_cat": nn_cat,
                                      "prob": prob_vector(probs, "E2", model, cat, held.index)}))
        log(f"neardup {cat}: median distance {np.median(d):.3f}, nearest neighbour normal {np.mean(nn_label == 0):.3f}")
        pd.DataFrame(rows).to_csv(OUT / "neardup_results.csv", index=False)
    pd.concat(recs).to_parquet(OUT / "neardup_records.parquet", index=False)
    log("neardup done")


# ------------------------------------------------------------------ errors
PROFILE = ["sttl", "dttl", "dur", "sbytes", "dbytes", "spkts", "dpkts", "smean", "dmean", "rate", "sload",
           "ct_srv_src", "ct_state_ttl", "synack", "tcprtt"]


def profile_row(d, **extra):
    row = {**extra, "n": len(d), "tcp_share": float((d.proto == "tcp").mean()),
           "service_dash_share": float((d.service == "-").mean()), "sttl_254_share": float((d.sttl == 254).mean())}
    row.update({f"median_{c}": float(d[c].median()) for c in PROFILE})
    return row


def stage_errors(tr_raw, tr, te, info, seed=PRIMARY_SEED):
    nd = pd.read_parquet(OUT / "neardup_records.parquet")
    # 1) Fuzzers: missed vs detected vs normal
    out = []
    for model in MODELS:
        f = nd[(nd.model == model) & (nd.heldout == "Fuzzers")]
        rec, miss = te.loc[f.test_row], (f.prob < .5).to_numpy()
        for grp, mask in [("missed", miss), ("detected", ~miss)]:
            out.append(profile_row(rec[mask], model=model, group=grp,
                                   nn_normal_share=float((f.nn_label.to_numpy()[mask] == 0).mean())))
    out.append(profile_row(te[te[CATEGORY] == "Normal"], model="-", group="normal_test", nn_normal_share=np.nan))
    out.append(profile_row(tr[tr[CATEGORY] == "Normal"], model="-", group="normal_train_clean", nn_normal_share=np.nan))
    pd.DataFrame(out).to_csv(OUT / "fuzzers_miss_profile.csv", index=False)
    # 2) nearest-neighbour label vs miss for every held-out category
    nnrows = []
    for (model, cat), g in nd.groupby(["model", "heldout"]):
        miss, nn_norm = g.prob < .5, g.nn_label == 0
        nnrows.append({"model": model, "heldout": cat, "n": len(g), "missed": int(miss.sum()),
                       "nn_normal_share": float(nn_norm.mean()),
                       "miss_rate_if_nn_normal": float(miss[nn_norm].mean()) if nn_norm.any() else np.nan,
                       "miss_rate_if_nn_attack": float(miss[~nn_norm].mean()) if (~nn_norm).any() else np.nan})
    pd.DataFrame(nnrows).to_csv(OUT / "nn_label_vs_miss.csv", index=False)
    # 3) unique missed flows across models (E2, seed 42), so model/holdout records are not double counted
    miss_sets = {m: set(nd[(nd.model == m) & (nd.prob < .5)].test_row) for m in MODELS}
    allm = set.intersection(*miss_sets.values())
    anym = set.union(*miss_sets.values())
    pd.DataFrame([{"model": m, "missed_records": len(s)} for m, s in miss_sets.items()] +
                 [{"model": "missed_by_all_three", "missed_records": len(allm)},
                  {"model": "missed_by_any", "missed_records": len(anym)},
                  {"model": "missed_by_all_three_fuzzers",
                   "missed_records": int((te.loc[list(allm), CATEGORY] == "Fuzzers").sum())}]
                 ).to_csv(OUT / "missed_unique.csv", index=False)
    # 4) permutation importance on a training-only validation split (raw input columns permuted)
    imp = []
    n_val = 2000 if QUICK else 8000
    for tag, trc in [("E1", tr), ("E2_Fuzzers", tr[tr[CATEGORY] != "Fuzzers"])]:
        fit_part, val_part = train_test_split(trc, test_size=0.2, random_state=seed, stratify=trc[CATEGORY])
        vs = val_part.sample(min(n_val, len(val_part)), random_state=seed)
        X, y = vs[feature_columns(vs)], vs[TARGET]
        for model in MODELS:
            best, _, _ = fit_eval(model, fit_part, val_part, seed)
            r = permutation_importance(best, X, y, scoring="average_precision", n_repeats=5,
                                       random_state=seed, n_jobs=1)
            for nm, mu, sd in zip(X.columns, r.importances_mean, r.importances_std):
                imp.append({"fit": tag, "model": model, "feature": nm, "importance_mean": mu, "importance_std": sd})
            pd.DataFrame(imp).to_csv(OUT / "permutation_importance.csv", index=False)
            log(f"importance {tag} {model}")
    log("errors done")


# ------------------------------------------------------------------ Isolation Forest (normal-only)
def stage_iforest(tr_raw, tr, te, info, seed=PRIMARY_SEED):
    normal = tr[tr[TARGET] == 0]
    fit_part, val_part = train_test_split(normal, test_size=0.2, random_state=seed)
    prep = FlowFeatures().fit(fit_part)
    iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=-1)
    t = time.perf_counter()
    iso.fit(prep.transform(fit_part))
    fit_s = time.perf_counter() - t
    sv = -iso.score_samples(prep.transform(val_part))      # higher = more anomalous
    st = -iso.score_samples(prep.transform(te))
    probs = seed42_probs()
    nmask = (te[CATEGORY] == "Normal").to_numpy()
    rows = []
    for rule, q in [("val_p99", 0.99), ("val_p95", 0.95)]:
        thr = float(np.quantile(sv, q))
        flag = st >= thr
        for cat in ["All"] + CATEGORIES:
            if cat == "All":
                amask = (te[TARGET] == 1).to_numpy()
                xg = prob_vector(probs, "E1", "XGBoost", "All", te.index) >= .5
                xg_att, xg_norm = xg[amask], xg[nmask]
            else:
                amask = (te[CATEGORY] == cat).to_numpy()
                xg_att = prob_vector(probs, "E2", "XGBoost", cat, te.index[amask]) >= .5
                xg_norm = prob_vector(probs, "E2", "XGBoost", cat, te.index[nmask]) >= .5
            rows.append({"rule": rule, "threshold": thr, "val_fpr": float((sv >= thr).mean()), "heldout": cat,
                         "n_attack": int(amask.sum()), "if_recall": float(flag[amask].mean()),
                         "if_fpr": float(flag[nmask].mean()), "xgb_recall": float(xg_att.mean()),
                         "xgb_fpr": float(xg_norm.mean()), "hybrid_recall": float((flag[amask] | xg_att).mean()),
                         "hybrid_fpr": float((flag[nmask] | xg_norm).mean()),
                         "if_auc": float(roc_auc_score(np.r_[np.zeros(nmask.sum()), np.ones(amask.sum())],
                                                       np.r_[st[nmask], st[amask]])), "fit_s": fit_s})
    pd.DataFrame(rows).to_csv(OUT / "iforest_results.csv", index=False)
    flag = st >= float(np.quantile(sv, 0.99))
    s254 = (te.sttl == 254).to_numpy()
    pd.DataFrame([{"normal_flagged": int((flag & nmask).sum()), "share_flagged_with_sttl254": float(s254[flag & nmask].mean()),
                   "normal_test_sttl254_share": float(s254[nmask].mean()),
                   "fpr_on_sttl254_normals": float(flag[nmask & s254].mean()) if (nmask & s254).any() else np.nan,
                   "fpr_on_other_normals": float(flag[nmask & ~s254].mean())}]
                 ).to_csv(OUT / "iforest_fp_profile.csv", index=False)
    log("iforest done")


# ------------------------------------------------------------------ significance
def stage_stats(tr_raw, tr, te, info, seed=PRIMARY_SEED, B=1000):
    probs = seed42_probs()
    y = te[TARGET].to_numpy()
    P = {m: prob_vector(probs, "E1", m, "All", te.index) >= .5 for m in MODELS}
    rng = np.random.default_rng(seed)
    boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]

    def metr(pred, yy):
        tp, fp = (pred & (yy == 1)).sum(), (pred & (yy == 0)).sum()
        fn, tn = (~pred & (yy == 1)).sum(), (~pred & (yy == 0)).sum()
        return {"f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (fp + tn), "recall": tp / (tp + fn)}

    pairs = [("XGBoost", "Random Forest"), ("XGBoost", "Logistic Regression"), ("Random Forest", "Logistic Regression")]
    rows = []
    for a, b in pairs:
        row = {"experiment": "E1", "a": a, "b": b, **mcnemar(P[a] == y, P[b] == y)}
        fa, fb = metr(P[a], y), metr(P[b], y)
        diffs = {k: [] for k in fa}
        for ii in boot_idx:
            ma, mb = metr(P[a][ii], y[ii]), metr(P[b][ii], y[ii])
            for k in diffs:
                diffs[k].append(ma[k] - mb[k])
        for k in diffs:
            row[f"d_{k}"] = fa[k] - fb[k]
            row[f"d_{k}_lo"], row[f"d_{k}_hi"] = [float(x) for x in np.percentile(diffs[k], [2.5, 97.5])]
        rows.append(row)
    # E2 Fuzzers: paired comparison on the same held-out Fuzzers flows (detection only)
    fz = te.index[(te[CATEGORY] == "Fuzzers").to_numpy()]
    D = {m: prob_vector(probs, "E2", m, "Fuzzers", fz) >= .5 for m in MODELS}
    for a, b in pairs:
        rows.append({"experiment": "E2_Fuzzers_recall", "a": a, "b": b, **mcnemar(D[a], D[b]),
                     "d_recall": float(D[a].mean() - D[b].mean())})
    pd.DataFrame(rows).to_csv(OUT / "model_significance.csv", index=False)
    log("stats done")


# ------------------------------------------------------------------ engineered features (univariate)
def stage_features(tr_raw, tr, te, info):
    x = FlowFeatures()._engineer(tr)
    y = tr[TARGET].to_numpy()
    rows = []
    for c in list(ENGINEERED) + ["sbytes", "dbytes", "spkts", "dpkts"]:
        auc = roc_auc_score(y, x[c].astype(float))
        rows.append({"feature": c, "engineered": c in ENGINEERED, "auc_separation": float(max(auc, 1 - auc)),
                     "attack_median": float(x.loc[y == 1, c].median()), "normal_median": float(x.loc[y == 0, c].median())})
    pd.DataFrame(rows).to_csv(OUT / "engineered_feature_auc.csv", index=False)
    log("features done")


# ------------------------------------------------------------------ timing
def stage_timing(tr_raw, tr, te, info):
    P = seed42_params()
    rows = []
    for model in MODELS:
        _, _, m = fit_fixed(model, tr, te, PRIMARY_SEED, P[(model, "All")], n_jobs=1)
        rows.append({"model": model, "threads": 1, "fit_s": m["fit_s"], "predict_s": m["pred_s"], "n_test": len(te),
                     "us_per_flow": 1e6 * m["pred_s"] / len(te), "flows_per_s": len(te) / m["pred_s"]})
        log(f"timing {model}: fit {m['fit_s']:.1f}s, predict {m['pred_s']:.3f}s")
    pd.DataFrame(rows).to_csv(OUT / "timing.csv", index=False)


STAGES = {"main": stage_main, "threshold": stage_threshold, "ablation": stage_ablation, "neardup": stage_neardup,
          "errors": stage_errors, "iforest": stage_iforest, "stats": stage_stats, "features": stage_features,
          "timing": stage_timing}


def write_manifest(info):
    import sklearn, xgboost, scipy
    man = {**info, "seeds": SEED_LIST, "primary_seed": PRIMARY_SEED, "models": MODELS, "cv_folds": 3,
           "threshold": 0.5, "quick": QUICK, "python": platform.python_version(), "pandas": pd.__version__,
           "numpy": np.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
           "scipy": scipy.__version__, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT / "run_manifest.json").write_text(json.dumps(man, indent=2))


def main():
    global OUT, SEED_LIST, QUICK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["all", *STAGES])
    ap.add_argument("--quick", action="store_true", help="small stratified sample, seed 42 only, output to results/quick/")
    a = ap.parse_args()
    if a.quick:
        QUICK, OUT, SEED_LIST = True, Path("results/quick"), [PRIMARY_SEED]
    OUT.mkdir(parents=True, exist_ok=True)
    tr_raw, tr, te, info = get_data()
    write_manifest(info)
    for name in (STAGES if a.stage == "all" else [a.stage]):
        t = time.time()
        STAGES[name](tr_raw, tr, te, info)
        log(f"stage {name} finished in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
