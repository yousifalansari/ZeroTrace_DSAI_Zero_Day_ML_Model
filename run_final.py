"""Final-report experiments for the UNSW-NB15 category-holdout study.

Builds on run_pr02.py (same cleaning, features, models and grids) and adds:
  seeds      E1/E2 repeated over 10 prespecified seeds; per-record probabilities saved for seed 42
  threshold  operating thresholds chosen on a training-only validation split, then applied to test
  ablation   E1/E2 without the TTL features, and without TTL + proto (testbed shortcuts)
  neardup    E2 recall after removing held-out records with a near-duplicate in the remaining training data
  errors     Fuzzers miss analysis and training-only permutation importance

Usage: python run_final.py --stage seeds|threshold|ablation|neardup|errors
Outputs go to results/final/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.inspection import permutation_importance

import run_pr02 as base

warnings.filterwarnings("ignore")
import os
if os.environ.get("FINAL_NJOBS") == "1":   # avoid thread oversubscription when stages run side by side
    _orig_build = base.build_model
    def _build_single(name, seed):
        pipe, grid = _orig_build(name, seed)
        if name != "Logistic Regression":
            pipe.set_params(clf__n_jobs=1)
        return pipe, grid
    base.build_model = _build_single
OUT = Path("results/final")
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
CATS = [c for c in base.EXPECTED if c != "Normal"]
# Seeds 7, 21, 42 were used in PR02; seven more were fixed before running.
NEW_SEEDS = [42]  # full CV run; seeds 1-6 and 8 use stage seeds_fixed
REUSED_SEEDS = [7, 21]  # taken from results/pr02/seed_sensitivity.csv (same code and library versions)
FEATS = None


def data():
    tr_raw, te, _ = base.load_data(Path("data"))
    tr, _ = base.clean_train(tr_raw)
    return tr, te


def heldout(tr, te, cat):
    return tr.loc[tr[base.CATEGORY] != cat], te.loc[te[base.CATEGORY].isin(["Normal", cat])]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- seeds
def stage_seeds(tr, te):
    rows, probs = [], {}
    path = OUT / "seeds_runs.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["seed", "model", "experiment", "category"])
    rows = done.to_dict("records")
    for seed in NEW_SEEDS:
        for model in MODELS:
            if ((done.seed == seed) & (done.model == model) & (done.experiment == "E1")).any() and seed != 42:
                continue
            log(f"seed {seed} {model} E1")
            _, p, m = base.fit_eval(model, tr, te, seed)
            rows.append({"seed": seed, "model": model, "experiment": "E1", "category": "All",
                         "recall": m["recall"], "fpr": m["fpr"], "precision": m["precision"], "f1": m["f1"],
                         "roc_auc": m["roc_auc"], "n": m["n"], "fp": m["fp"], "fn": m["fn"],
                         "fit_s": m["fit_and_cv_seconds"], "pred_s": m["prediction_seconds"],
                         "params": m["best_params"]})
            if seed == 42:
                probs[("E1", model, "All")] = p
            for cat in CATS:
                trc, sub = heldout(tr, te, cat)
                _, pc, mc = base.fit_eval(model, trc, sub, seed)
                cm = (sub[base.CATEGORY] == cat).to_numpy()
                k = int((pc[cm] >= .5).sum()); n = int(cm.sum())
                rows.append({"seed": seed, "model": model, "experiment": "E2", "category": cat,
                             "recall": k / n, "fpr": mc["fpr"], "precision": np.nan, "f1": np.nan,
                             "roc_auc": mc["roc_auc"], "n": n, "fp": mc["fp"], "fn": n - k,
                             "fit_s": mc["fit_and_cv_seconds"], "pred_s": mc["prediction_seconds"],
                             "params": mc["best_params"]})
                if seed == 42:
                    probs[("E2", model, cat)] = pc
            pd.DataFrame(rows).to_csv(path, index=False)
        if seed == 42:
            # store per-record probabilities (test index aligned) for later stages
            recs = []
            for (exp, model, cat), p in probs.items():
                idx = te.index if exp == "E1" else heldout(tr, te, cat)[1].index
                recs.append(pd.DataFrame({"exp": exp, "model": model, "heldout": cat, "test_row": idx, "prob": p}))
            pd.concat(recs).to_parquet(OUT / "seed42_probs.parquet", index=False)
    # merge with PR02 seeds 7 and 21
    old = pd.read_csv("results/pr02/seed_sensitivity.csv")
    old = old[old.seed.isin(REUSED_SEEDS)].copy()
    allr = pd.concat([pd.DataFrame(rows), old], ignore_index=True)
    allr.to_csv(OUT / "seeds_all.csv", index=False)
    log("seeds done")



# ---------------------------------------------------------------- fixed-parameter fit (no grid search)
def seed42_params():
    r = pd.read_csv(OUT / "seeds_runs.csv")
    r = r[r.seed == 42]
    return {(m, c): json.loads(p) for m, c, p in zip(r.model, r.category, r.params)}


def fit_fixed(model, train, test, seed, params):
    pipe, _ = base.build_model(model, seed)
    if model == "XGBoost":
        pos = int((train[base.TARGET] == 1).sum()); neg = int((train[base.TARGET] == 0).sum())
        pipe.set_params(clf__scale_pos_weight=neg / max(pos, 1))
    pipe.set_params(**params)
    t = time.perf_counter(); pipe.fit(train, train[base.TARGET]); fit_s = time.perf_counter() - t
    t = time.perf_counter(); p = pipe.predict_proba(test)[:, 1]; pred_s = time.perf_counter() - t
    m = base.get_metrics(test[base.TARGET], p); m.update({"fit_s": fit_s, "pred_s": pred_s})
    return pipe, p, m


EXTRA_SEEDS = [int(x) for x in os.environ.get("FINAL_SEEDS", "1,2,3,4,5,6,8").split(",")]


def stage_probs42(tr, te):
    """Refit the seed-42 selected configurations on the full (remaining) training data and store
    per-record test probabilities. GridSearchCV(refit=True) does exactly this fit, so the models match."""
    P = seed42_params(); recs = []; chk = []
    for model in MODELS:
        for cat in ["All"] + CATS:
            trc, sub = (tr, te) if cat == "All" else heldout(tr, te, cat)
            _, p, m = fit_fixed(model, trc, sub, 42, P[(model, cat)])
            recs.append(pd.DataFrame({"exp": "E1" if cat == "All" else "E2", "model": model, "heldout": cat,
                                      "test_row": sub.index, "prob": p}))
            if cat == "All":
                chk.append((model, cat, m["recall"], m["fpr"]))
            else:
                cm = (sub[base.CATEGORY] == cat).to_numpy(); chk.append((model, cat, float((p[cm] >= .5).mean()), m["fpr"]))
            log(f"probs42 {model} {cat} recall={chk[-1][2]:.4f} fpr={chk[-1][3]:.4f}")
    pd.concat(recs).to_parquet(OUT / "seed42_probs.parquet", index=False)
    pd.DataFrame(chk, columns=["model", "heldout", "recall", "fpr"]).to_csv(OUT / "probs42_check.csv", index=False)


def stage_seeds_fixed(tr, te):
    P = seed42_params(); rows = []
    for seed in EXTRA_SEEDS:
        for model in ["Random Forest", "XGBoost"]:
            log(f"fixed seed {seed} {model}")
            for cat in ["All"] + CATS:
                trc, sub = (tr, te) if cat == "All" else heldout(tr, te, cat)
                _, p, m = fit_fixed(model, trc, sub, seed, P[(model, cat)])
                if cat == "All":
                    rec = m["recall"]
                else:
                    cm = (sub[base.CATEGORY] == cat).to_numpy(); rec = float((p[cm] >= .5).mean())
                rows.append({"seed": seed, "model": model, "experiment": "E1" if cat == "All" else "E2",
                             "category": cat, "recall": rec, "fpr": m["fpr"], "f1": m["f1"] if cat == "All" else np.nan,
                             "roc_auc": m["roc_auc"], "n": m["n"], "fit_s": m["fit_s"], "pred_s": m["pred_s"],
                             "protocol": "fixed_params"})
            pd.DataFrame(rows).to_csv(OUT / f"seeds_fixed_{os.environ.get('FINAL_SEEDS', 'all').replace(',', '-')}.csv", index=False)
    log("seeds_fixed done")

# ---------------------------------------------------------------- threshold
def pick_thresholds(yv, pv):
    """Rules fixed before looking at test data."""
    grid = np.unique(np.round(pv, 6))
    grid = np.concatenate([[0.0], grid, [1.0]])
    out = {"default_0.5": 0.5}
    neg = yv == 0; pos = yv == 1
    best_f1, t_f1 = -1, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        pr = pv >= t
        tp = (pr & pos).sum(); fp = (pr & neg).sum(); fn = (~pr & pos).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, t_f1 = f1, t
    out["val_max_F1"] = float(t_f1)
    # lowest threshold whose validation FPR <= 1%  (max recall at <=1% false alarms)
    sneg = np.sort(pv[neg])
    q = sneg[int(np.ceil(0.99 * len(sneg))) - 1]
    out["val_FPR_1pct"] = float(np.nextafter(q, 1))
    return out


def stage_threshold(tr, te, seed=42):
    rows = []
    for model in MODELS:
        for cat in ["All"] + CATS:
            trc, sub = (tr, te) if cat == "All" else heldout(tr, te, cat)
            fit_part, val_part = train_test_split(trc, test_size=0.2, random_state=seed,
                                                  stratify=trc[base.CATEGORY])
            log(f"threshold {model} {cat}")
            best, _, _ = base.fit_eval(model, fit_part, val_part, seed)
            pv = best.predict_proba(val_part)[:, 1]
            yv = val_part[base.TARGET].to_numpy()
            ths = pick_thresholds(yv, pv)
            pt = best.predict_proba(sub)[:, 1]
            yt = sub[base.TARGET].to_numpy()
            for rule, t in ths.items():
                pr_v = pv >= t; pr_t = pt >= t
                rows.append({"model": model, "heldout": cat, "rule": rule, "threshold": t,
                             "val_fpr": (pr_v & (yv == 0)).sum() / (yv == 0).sum(),
                             "val_recall": (pr_v & (yv == 1)).sum() / (yv == 1).sum(),
                             "test_fpr": (pr_t & (yt == 0)).sum() / (yt == 0).sum(),
                             "test_recall": (pr_t & (yt == 1)).sum() / (yt == 1).sum(),
                             "test_fp": int((pr_t & (yt == 0)).sum()),
                             "test_tp": int((pr_t & (yt == 1)).sum())})
            pd.DataFrame(rows).to_csv(OUT / "threshold_results.csv", index=False)
    log("threshold done")


# ---------------------------------------------------------------- ablation
class Dropper:
    def __init__(self, cols): self.cols = cols
    def __call__(self, d): return d.drop(columns=[c for c in self.cols if c in d.columns])


def stage_ablation(tr, te, seed=42):
    variants = {"no_TTL": ["sttl", "dttl", "ct_state_ttl"],
                "no_TTL_no_proto": ["sttl", "dttl", "ct_state_ttl", "proto"]}
    rows = []
    orig = list(base.CATEG)
    for vname, cols in variants.items():
        base.CATEG[:] = [c for c in orig if c not in cols]
        base.FlowFeatures.__init__.__defaults__ = (list(base.CATEG), 0.95, 100)
        trv, tev = Dropper(cols)(tr), Dropper(cols)(te)
        for model in MODELS:
            log(f"ablation {vname} {model} E1")
            P = seed42_params()
            _, p, m = fit_fixed(model, trv, tev, seed, P[(model, "All")])
            rows.append({"variant": vname, "model": model, "heldout": "All", "recall": m["recall"],
                         "fpr": m["fpr"], "f1": m["f1"], "roc_auc": m["roc_auc"]})
            for cat in CATS:
                trc, sub = heldout(trv, tev, cat)
                _, pc, mc = fit_fixed(model, trc, sub, seed, P[(model, cat)])
                cm = (sub[base.CATEGORY] == cat).to_numpy()
                rows.append({"variant": vname, "model": model, "heldout": cat,
                             "recall": float((pc[cm] >= .5).mean()), "fpr": mc["fpr"],
                             "f1": np.nan, "roc_auc": mc["roc_auc"]})
                pd.DataFrame(rows).to_csv(OUT / "ablation_results.csv", index=False)
    base.CATEG[:] = orig
    log("ablation done")


# ---------------------------------------------------------------- near duplicates
def nd_space(tr_ref, X):
    """Distance space fitted on the reference (training) rows: log1p + standardise numeric
    features; categorical one-hot scaled by 10 so a categorical mismatch is never 'near'."""
    feats = [c for c in tr_ref.columns if c not in [base.ID, base.CATEGORY, base.TARGET]]
    num = [c for c in feats if c not in ["proto", "service", "state", "is_ftp_login"]]
    def tf(d):
        z = np.log1p(d[num].clip(lower=0).astype(float))
        return z
    zr = tf(tr_ref); mu, sd = zr.mean(), zr.std().replace(0, 1)
    def emb(d):
        z = ((tf(d) - mu) / sd).to_numpy()
        cat = pd.get_dummies(d[["proto", "service", "state"]].astype(str)).astype(float)
        return z, cat
    return emb


def stage_neardup(tr, te):
    probs = pd.read_parquet(OUT / "seed42_probs.parquet")
    rows, dist_rows = [], []
    for cat in CATS:
        trc, sub = heldout(tr, te, cat)
        held = sub[sub[base.CATEGORY] == cat]
        emb = nd_space(trc, None)
        zr, cr = emb(trc); zh, ch = emb(held)
        cols = sorted(set(cr.columns) | set(ch.columns))
        cr = cr.reindex(columns=cols, fill_value=0).to_numpy() * 10
        ch = ch.reindex(columns=cols, fill_value=0).to_numpy() * 10
        Xr = np.hstack([zr, cr]); Xh = np.hstack([zh, ch])
        nn = NearestNeighbors(n_neighbors=1).fit(Xr)
        d, j = nn.kneighbors(Xh)
        d = d[:, 0]
        nn_label = trc[base.TARGET].to_numpy()[j[:, 0]]
        nn_cat = trc[base.CATEGORY].to_numpy()[j[:, 0]]
        log(f"neardup {cat}: median dist {np.median(d):.3f}")
        for model in MODELS:
            p = probs[(probs.exp == "E2") & (probs.model == model) & (probs.heldout == cat)].set_index("test_row").prob
            ph = p.loc[held.index].to_numpy()
            det = ph >= .5
            for tol in [0.0, 0.25, 0.5, 1.0, 2.0]:
                keep = d > tol if tol > 0 else d > 1e-9
                rows.append({"model": model, "heldout": cat, "tolerance": tol, "kept_n": int(keep.sum()),
                             "n": len(d), "kept_share": keep.mean(),
                             "recall_kept": det[keep].mean() if keep.any() else np.nan,
                             "recall_all": det.mean()})
            dist_rows.append(pd.DataFrame({"model": model, "heldout": cat, "test_row": held.index, "nn_dist": d,
                                           "nn_label": nn_label, "nn_cat": nn_cat, "prob": ph}))
        pd.DataFrame(rows).to_csv(OUT / "neardup_results.csv", index=False)
    pd.concat(dist_rows).to_parquet(OUT / "neardup_records.parquet", index=False)
    log("neardup done")


# ---------------------------------------------------------------- errors
def stage_errors(tr, te, seed=42):
    probs = pd.read_parquet(OUT / "neardup_records.parquet")
    feats = ["sttl", "dttl", "dur", "sbytes", "dbytes", "spkts", "dpkts", "smean", "dmean",
             "rate", "sload", "ct_srv_src", "ct_state_ttl", "synack", "tcprtt"]
    # 1. missed vs detected Fuzzers vs normal (XGBoost, seed 42), medians
    out = []
    norm_te = te[te[base.CATEGORY] == "Normal"]
    for model in MODELS:
        f = probs[(probs.model == model) & (probs.heldout == "Fuzzers")]
        rec = te.loc[f.test_row]
        miss = f.prob.to_numpy() < .5
        for grp, d in [("missed", rec[miss]), ("detected", rec[~miss])]:
            row = {"model": model, "group": grp, "n": len(d),
                   "nn_normal_share": float((f.nn_label.to_numpy()[miss if grp == 'missed' else ~miss] == 0).mean()),
                   "tcp_share": float((d.proto == "tcp").mean()), "service_dash_share": float((d.service == "-").mean())}
            row.update({c: float(d[c].median()) for c in feats})
            out.append(row)
    row = {"model": "-", "group": "normal_test", "n": len(norm_te), "nn_normal_share": np.nan,
           "tcp_share": float((norm_te.proto == "tcp").mean()),
           "service_dash_share": float((norm_te.service == "-").mean())}
    row.update({c: float(norm_te[c].median()) for c in feats}); out.append(row)
    ntr = tr[tr[base.CATEGORY] == "Normal"]
    row = {"model": "-", "group": "normal_train", "n": len(ntr), "nn_normal_share": np.nan,
           "tcp_share": float((ntr.proto == "tcp").mean()),
           "service_dash_share": float((ntr.service == "-").mean())}
    row.update({c: float(ntr[c].median()) for c in feats}); out.append(row)
    pd.DataFrame(out).to_csv(OUT / "fuzzers_miss_profile.csv", index=False)
    # nearest-neighbour label vs miss for every held-out category
    nnrows = []
    for (model, cat), g in probs.groupby(["model", "heldout"]):
        miss = g.prob < .5
        nnrows.append({"model": model, "heldout": cat, "n": len(g), "missed": int(miss.sum()),
                       "nn_normal_share_all": float((g.nn_label == 0).mean()),
                       "miss_rate_if_nn_normal": float(miss[g.nn_label == 0].mean()) if (g.nn_label == 0).any() else np.nan,
                       "miss_rate_if_nn_attack": float(miss[g.nn_label == 1].mean()) if (g.nn_label == 1).any() else np.nan})
    pd.DataFrame(nnrows).to_csv(OUT / "nn_label_vs_miss.csv", index=False)
    # 2. permutation importance on a training-only validation split (XGBoost, E1 and E2-Fuzzers)
    imp = []
    for tag, trc in [("E1", tr), ("E2_Fuzzers", tr[tr[base.CATEGORY] != "Fuzzers"])]:
        fit_part, val_part = train_test_split(trc, test_size=0.2, random_state=seed, stratify=trc[base.CATEGORY])
        log(f"importance {tag}")
        best, _, _ = base.fit_eval("XGBoost", fit_part, val_part, seed)
        cols = [c for c in val_part.columns if c not in [base.ID, base.CATEGORY, base.TARGET]]
        vs = val_part.sample(min(8000, len(val_part)), random_state=seed)
        r = permutation_importance(best, vs.drop(columns=[base.TARGET]), vs[base.TARGET],
                                   scoring="average_precision", n_repeats=5, random_state=seed, n_jobs=1)
        names = list(vs.drop(columns=[base.TARGET]).columns)
        for nm, m, s in zip(names, r.importances_mean, r.importances_std):
            if nm in [base.ID, base.CATEGORY]:
                continue
            imp.append({"model_fit": tag, "feature": nm, "importance_mean": m, "importance_std": s})
        pd.DataFrame(imp).to_csv(OUT / "permutation_importance.csv", index=False)
    log("errors done")


# ---------------------------------------------------------------- normal-only anomaly baseline (Isolation Forest)
def stage_iforest(tr, te, seed=42):
    """Isolation Forest fitted on normal training flows only, so it never sees any attack category.
    Threshold rule fixed in advance: the 99th or 95th percentile of anomaly scores on a held-back 20% of
    normal training flows (training data only). Also tested as a second layer next to XGBoost (alert if either fires)."""
    from sklearn.ensemble import IsolationForest
    normal = tr[tr[base.TARGET] == 0]
    fit_part, val_part = train_test_split(normal, test_size=0.2, random_state=seed)
    prep = base.FlowFeatures().fit(fit_part)
    iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=1)
    t = time.perf_counter(); iso.fit(prep.transform(fit_part)); fit_s = time.perf_counter() - t
    sv = -iso.score_samples(prep.transform(val_part))      # higher = more anomalous
    st = -iso.score_samples(prep.transform(te))
    probs = pd.read_parquet(OUT / "seed42_probs.parquet")
    rows = []
    for rule, q in [("val_p99", 0.99), ("val_p95", 0.95)]:
        thr = float(np.quantile(sv, q))
        flag = st >= thr
        nmask = (te[base.CATEGORY] == "Normal").to_numpy()
        for cat in ["All"] + CATS:
            if cat == "All":
                amask = (te[base.TARGET] == 1).to_numpy()
                xg = probs[(probs.exp == "E1") & (probs.model == "XGBoost")].set_index("test_row").prob.loc[te.index].to_numpy() >= .5
                xg_norm = xg[nmask]; xg_att = xg[amask]
            else:
                amask = (te[base.CATEGORY] == cat).to_numpy()
                sub = heldout(tr, te, cat)[1]
                p = probs[(probs.exp == "E2") & (probs.model == "XGBoost") & (probs.heldout == cat)].set_index("test_row").prob
                xg_att = p.loc[te.index[amask]].to_numpy() >= .5
                xg_norm = p.loc[te.index[nmask]].to_numpy() >= .5
            rows.append({"rule": rule, "threshold": thr, "heldout": cat, "n": int(amask.sum()),
                         "if_recall": float(flag[amask].mean()), "if_fpr": float(flag[nmask].mean()),
                         "xgb_recall": float(xg_att.mean()), "xgb_fpr": float(xg_norm.mean()),
                         "hybrid_recall": float((flag[amask] | xg_att).mean()),
                         "hybrid_fpr": float((flag[nmask] | xg_norm).mean()),
                         "val_fpr": float((sv >= thr).mean()), "fit_s": fit_s})
    pd.DataFrame(rows).to_csv(OUT / "iforest_results.csv", index=False)
    # where do the normal false alarms come from?
    flag = st >= float(np.quantile(sv, 0.99)); nm = (te[base.CATEGORY] == "Normal").to_numpy()
    s254 = (te.sttl == 254).to_numpy()
    pd.DataFrame([{"normal_flagged": int((flag & nm).sum()), "share_with_sttl254": float(s254[flag & nm].mean()),
                   "fpr_sttl254": float(flag[nm & s254].mean()), "fpr_other": float(flag[nm & ~s254].mean())}]
                 ).to_csv(OUT / "iforest_fp_profile.csv", index=False)
    log("iforest done")


# ---------------------------------------------------------------- significance of model differences
def stage_stats(tr, te, seed=42, B=1000):
    """McNemar tests on paired E1 test predictions and bootstrap 95% CIs for metric differences."""
    from scipy.stats import chi2
    probs = pd.read_parquet(OUT / "seed42_probs.parquet")
    y = te[base.TARGET].to_numpy()
    P = {m: probs[(probs.exp == "E1") & (probs.model == m)].set_index("test_row").prob.loc[te.index].to_numpy() >= .5
         for m in MODELS}
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    def metr(pred, yy):
        tp = (pred & (yy == 1)).sum(); fp = (pred & (yy == 0)).sum(); fn = (~pred & (yy == 1)).sum(); tn = (~pred & (yy == 0)).sum()
        return {"f1": 2 * tp / (2 * tp + fp + fn), "fpr": fp / (fp + tn), "recall": tp / (tp + fn)}
    rows = []
    for a, b in [("XGBoost", "Random Forest"), ("XGBoost", "Logistic Regression"), ("Random Forest", "Logistic Regression")]:
        ca = P[a] == y; cb = P[b] == y
        n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum())
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        pval = float(chi2.sf(stat, 1))
        boots = {k: [] for k in ["f1", "fpr", "recall"]}
        for ii in idx:
            ma, mb = metr(P[a][ii], y[ii]), metr(P[b][ii], y[ii])
            for k in boots: boots[k].append(ma[k] - mb[k])
        full_a, full_b = metr(P[a], y), metr(P[b], y)
        row = {"a": a, "b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10, "mcnemar_chi2": stat, "p_value": pval}
        for k in boots:
            row[f"d_{k}"] = full_a[k] - full_b[k]
            row[f"d_{k}_lo"], row[f"d_{k}_hi"] = [float(x) for x in np.percentile(boots[k], [2.5, 97.5])]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "model_significance.csv", index=False)
    # Fuzzers E2: RF vs XGBoost on the same held-out flows
    f = {m: probs[(probs.exp == "E2") & (probs.model == m) & (probs.heldout == "Fuzzers")].set_index("test_row").prob for m in MODELS}
    fz_idx = te.index[(te[base.CATEGORY] == "Fuzzers").to_numpy()]
    ra = f["Random Forest"].loc[fz_idx].to_numpy() >= .5; xb = f["XGBoost"].loc[fz_idx].to_numpy() >= .5
    n01 = int((ra & ~xb).sum()); n10 = int((~ra & xb).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    pd.DataFrame([{"rf_only": n01, "xgb_only": n10, "chi2": stat, "p_value": float(chi2.sf(stat, 1))}]).to_csv(OUT / "fuzzers_rf_vs_xgb.csv", index=False)
    log("stats done")


# ---------------------------------------------------------------- engineered features
ENG = ["byte_ratio", "pkt_ratio", "bytes_per_pkt", "no_response"]


def stage_features(tr, te, seed=42):
    """(1) Training-only univariate ROC-AUC of each engineered feature and its raw inputs (normal vs attack).
    (2) LR and XGBoost E1/E2 with and without the four engineered features (seed-42 hyperparameters)."""
    from sklearn.metrics import roc_auc_score
    x = base.FlowFeatures()._engineer(tr); y = tr[base.TARGET].to_numpy()
    rows = []
    for c in ENG + ["sbytes", "dbytes", "spkts", "dpkts"]:
        auc = roc_auc_score(y, x[c].astype(float))
        rows.append({"feature": c, "engineered": c in ENG, "auc": float(max(auc, 1 - auc)),
                     "attack_median": float(x.loc[y == 1, c].median()), "normal_median": float(x.loc[y == 0, c].median())})
    pd.DataFrame(rows).to_csv(OUT / "engineered_feature_auc.csv", index=False)
    orig = base.FlowFeatures._engineer
    def no_eng(self, X):
        return X.drop(columns=[c for c in [base.ID, base.CATEGORY, base.TARGET] if c in X.columns]).copy()
    P = seed42_params(); res = []
    for variant in ["with_engineered", "without_engineered"]:
        base.FlowFeatures._engineer = orig if variant == "with_engineered" else no_eng
        for model in ["Logistic Regression", "XGBoost"]:
            for cat in ["All"] + CATS:
                trc, sub = (tr, te) if cat == "All" else heldout(tr, te, cat)
                _, p, m = fit_fixed(model, trc, sub, seed, P[(model, cat)])
                if cat == "All":
                    rec = m["recall"]
                else:
                    cm = (sub[base.CATEGORY] == cat).to_numpy(); rec = float((p[cm] >= .5).mean())
                res.append({"variant": variant, "model": model, "heldout": cat, "recall": rec, "fpr": m["fpr"],
                            "f1": m["f1"] if cat == "All" else np.nan, "roc_auc": m["roc_auc"]})
            log(f"features {variant} {model}")
            pd.DataFrame(res).to_csv(OUT / "engineered_feature_ablation.csv", index=False)
    base.FlowFeatures._engineer = orig
    log("features done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["seeds", "probs42", "seeds_fixed", "iforest", "stats", "features", "threshold", "ablation", "neardup", "errors"])
    a = ap.parse_args()
    tr, te = data()
    {"seeds": stage_seeds, "probs42": stage_probs42, "iforest": stage_iforest, "stats": stage_stats, "features": stage_features, "seeds_fixed": stage_seeds_fixed, "threshold": stage_threshold, "ablation": stage_ablation,
     "neardup": stage_neardup, "errors": stage_errors}[a.stage](tr, te)
