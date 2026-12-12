"""Collect every number quoted in the final report from data/ and results/final/.

Outputs
  results/final/report_data.json   all report numbers, machine readable
  results/final/eda_*.csv          dataset tables recomputed from the partitions
  report/numbers.tex               LaTeX macros (\\NumXxx) used in the report text, so no number is typed by hand
  report/tables/*.tex              LaTeX tables

Run after scripts/run_final.py --stage all:  python scripts/summarize_final.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(REPO))  # import zerotrace without installing it
os.chdir(REPO)  # every path in this script is relative to the repository root


import json
import re

import numpy as np
import pandas as pd

from zerotrace import CATEGORIES, CATEGORY, MODELS, TARGET, clean_train, feature_columns, load_data, row_hashes, wilson
from zerotrace.config import EXPECTED, PRIMARY_SEED

F = Path(os.environ.get("ZT_RESULTS", "results/final"))
REP = Path(os.environ.get("ZT_REPORT", "report"))
TAB = REP / "tables"
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "XGBoost": "XGB"}
CAT_SHORT = {"Reconnaissance": "Recon."}


# ------------------------------------------------------------------ helpers
def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def f3(x):
    return f"{x:.3f}"


def comma(n):
    return f"{int(n):,}"


MACROS: dict[str, str] = {}


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in MACROS, f"duplicate macro {name}"
    MACROS[name] = str(value)


def mname(s):
    """Model / category name -> macro-safe CamelCase token."""
    return "".join(w.capitalize() for w in re.sub(r"[^A-Za-z ]", " ", s).split())


def write_table(name, header, rows, colspec, caption=None):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        if r == "MID":
            lines.append("\\midrule")
        else:
            lines.append(" & ".join(str(c) for c in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ dataset facts (recomputed, not copied)
def eda(tr_raw, tr, te, info):
    out = {}
    feats = feature_columns(tr_raw)
    # class table
    rows = []
    for c in EXPECTED:
        rows.append({"class": c, "train": int((tr_raw[CATEGORY] == c).sum()), "test": int((te[CATEGORY] == c).sum()),
                     "train_clean": int((tr[CATEGORY] == c).sum())})
    cls = pd.DataFrame(rows)
    cls["train_share"] = cls.train / cls.train.sum()
    cls["test_share"] = cls.test / cls.test.sum()
    cls.to_csv(F / "eda_class_counts.csv", index=False)
    out["classes"] = cls.to_dict("records")
    # duplicates and train/test overlap by category
    dup_rows = []
    tr_hash = set(row_hashes(tr_raw, feats).tolist())
    for c in EXPECTED:
        a, b = tr_raw[tr_raw[CATEGORY] == c], te[te[CATEGORY] == c]
        dup_rows.append({"class": c, "train_dup_share": float(a.duplicated(feats + [CATEGORY, TARGET]).mean()),
                         "test_dup_share": float(b.duplicated(feats + [CATEGORY, TARGET]).mean()),
                         "test_seen_in_train_share": float(np.isin(row_hashes(b, feats), list(tr_hash)).mean())})
    dups = pd.DataFrame(dup_rows)
    dups.to_csv(F / "eda_duplicates.csv", index=False)
    out["duplicates"] = dups.to_dict("records")
    # quality checks
    q = {}
    for nm, d in [("train", tr_raw), ("test", te)]:
        g = d.groupby(feats, dropna=False)
        q[nm] = {"rows": len(d), "missing": int(d.isna().sum().sum()),
                 "service_dash": int((d.service == "-").sum()), "service_dash_share": float((d.service == "-").mean()),
                 "exact_dup": int(d.duplicated(feats + [CATEGORY, TARGET]).sum()),
                 "exact_dup_share": float(d.duplicated(feats + [CATEGORY, TARGET]).mean()),
                 "conflict_label_rows": int((g[TARGET].transform("nunique") > 1).sum()),
                 "multi_category_rows": int((g[CATEGORY].transform("nunique") > 1).sum()),
                 "negative_numeric": int((d[[c for c in feats if pd.api.types.is_numeric_dtype(d[c])]] < 0).sum().sum()),
                 "is_ftp_login_values": sorted(int(v) for v in d.is_ftp_login.unique())}
    q["test_seen_in_train"] = int(np.isin(row_hashes(te, feats), list(tr_hash)).sum())
    q["test_states_unseen"] = sorted(set(te.state) - set(tr_raw.state))
    q["test_states_unseen_rows"] = int(te.state.isin(q["test_states_unseen"]).sum())
    q["attack_share_train"] = float(tr_raw[TARGET].mean())
    q["attack_share_test"] = float(te[TARGET].mean())
    q["attack_share_train_clean"] = float(tr[TARGET].mean())
    q["ftp_corr"] = float(tr_raw.is_ftp_login.corr(tr_raw.ct_ftp_cmd))
    num = [c for c in feats if pd.api.types.is_numeric_dtype(tr_raw[c])]
    corr = tr_raw[num].corr().abs()
    iu = np.triu_indices(len(num), 1)
    q["pairs_over_095"] = int((corr.to_numpy()[iu] > 0.95).sum())
    skew = tr_raw[num].skew().sort_values(ascending=False)
    q["skew_top"] = {k: float(v) for k, v in skew.head(8).items()}
    q["skewed_over_1"] = int((skew > 1).sum())
    q["n_numeric"] = len(num)
    # proto rare-value bucket (frequency on the cleaned training data, as the encoder sees it)
    vc = tr.proto.value_counts()
    frequent = set(vc[vc >= 100].index)
    q["proto_values"] = int(tr_raw.proto.nunique())
    q["proto_frequent"] = sorted(frequent)
    tb, sb = tr[~tr.proto.isin(frequent)], te[~te.proto.isin(frequent)]
    q["proto_bucket_train_rows"], q["proto_bucket_train_attack"] = len(tb), float(tb[TARGET].mean())
    q["proto_bucket_test_rows"], q["proto_bucket_test_attack"] = len(sb), float(sb[TARGET].mean())
    # TTL
    def sttl_share(d, v):
        return float((d.sttl == v).mean())
    q["sttl"] = {g: {str(v): sttl_share(d, v) for v in (31, 62, 254)} for g, d in
                 [("train_normal", tr_raw[tr_raw[TARGET] == 0]), ("train_attack", tr_raw[tr_raw[TARGET] == 1]),
                  ("test_normal", te[te[TARGET] == 0]), ("test_attack", te[te[TARGET] == 1])]}
    out["quality"] = q
    out["cleaning"] = {k: info[k] for k in ["input_rows", "after_exact_duplicate_removal",
                                            "conflicting_label_rows_removed", "final_rows"]}
    return out


# ------------------------------------------------------------------ results
def results(te):
    runs = pd.read_csv(F / "runs.csv")
    catr = pd.read_csv(F / "e1_category_recall.csv")
    catr["recall"] = catr.flagged / catr.n
    s42 = runs[runs.seed == PRIMARY_SEED]
    out = {"n_seeds": int(runs.seed.nunique()), "seeds": sorted(int(s) for s in runs.seed.unique())}
    assert len(runs) == out["n_seeds"] * len(MODELS) * 10, "incomplete main stage"
    assert sorted(out["seeds"]) == sorted(json.loads((F / "run_manifest.json").read_text())["seeds"]), "seed list mismatch"
    # E1 (seed 42)
    e1 = s42[s42.experiment == "E1"].set_index("model")
    out["e1"] = {m: e1.loc[m, ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "average_precision",
                               "tp", "fn", "fp", "tn", "best_params", "fit_and_cv_s", "pred_s"]].to_dict() for m in MODELS}
    # E1 per-category recall (seed 42) and E2 (seed 42)
    c42 = catr[catr.seed == PRIMARY_SEED].set_index(["model", "category"])
    e2 = s42[s42.experiment == "E2"].set_index(["model", "category"])
    out["e2"] = {}
    for m in MODELS:
        out["e2"][m] = {}
        for c in CATEGORIES:
            r = e2.loc[(m, c)]
            lo, hi = wilson(int(r.tp), int(r.n_attack))
            out["e2"][m][c] = {"n": int(r.n_attack), "tp": int(r.tp), "fn": int(r.fn), "recall": float(r.recall),
                               "ci": [lo, hi], "fpr": float(r.fpr), "fp": int(r.fp), "auc": float(r.roc_auc),
                               "e1_recall": float(c42.loc[(m, c)].recall),
                               "gap": float(c42.loc[(m, c)].recall - r.recall), "params": r.best_params}
    # seed statistics (10 seeds, full CV each)
    seeds = {}
    for m in MODELS:
        d = runs[runs.model == m]
        e1s, e2s = d[d.experiment == "E1"], d[d.experiment == "E2"]
        per_seed_mean = e2s.groupby("seed").recall.mean()
        cs = catr[(catr.model == m) & (catr.category != "Normal")]
        per_seed_e1cat = cs.groupby("seed").recall.mean()
        gap = per_seed_e1cat - per_seed_mean
        bycat = e2s.groupby("category").agg(recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
                                            recall_min=("recall", "min"), recall_max=("recall", "max"),
                                            fpr_mean=("fpr", "mean"), fpr_sd=("fpr", "std"))
        seeds[m] = {"e1_recall": [float(e1s.recall.mean()), float(e1s.recall.std())],
                    "e1_fpr": [float(e1s.fpr.mean()), float(e1s.fpr.std())],
                    "e1_f1": [float(e1s.f1.mean()), float(e1s.f1.std())],
                    "e1_auc": [float(e1s.roc_auc.mean()), float(e1s.roc_auc.std())],
                    "e2_mean_recall": [float(per_seed_mean.mean()), float(per_seed_mean.std())],
                    "e1_mean_cat_recall": [float(per_seed_e1cat.mean()), float(per_seed_e1cat.std())],
                    "gap": [float(gap.mean()), float(gap.std())],
                    "bycat": bycat.loc[CATEGORIES].to_dict("index")}
    out["seeds_stats"] = seeds
    # exact overlap
    out["exact_overlap"] = pd.read_csv(F / "e2_exact_overlap.csv").set_index("category").to_dict("index")
    nd = pd.read_parquet(F / "neardup_records.parquet")
    out["exact_unseen_recall"] = {}
    for m in MODELS:
        g = nd[nd.model == m]
        unseen = g.nn_dist > 1e-9
        out["exact_unseen_recall"][m] = float(g[unseen].groupby("heldout").apply(lambda x: (x.prob >= .5).mean()).mean())
    # near duplicates
    ndr = pd.read_csv(F / "neardup_results.csv")
    out["neardup"] = ndr.to_dict("records")
    out["nn_label"] = pd.read_csv(F / "nn_label_vs_miss.csv").to_dict("records")
    # threshold
    th = pd.read_csv(F / "threshold_results.csv")
    out["threshold"] = th.to_dict("records")
    # ablation
    ab = pd.read_csv(F / "ablation_results.csv")
    out["ablation"] = ab.to_dict("records")
    # errors
    out["fuzzers_profile"] = pd.read_csv(F / "fuzzers_miss_profile.csv").to_dict("records")
    out["missed_unique"] = pd.read_csv(F / "missed_unique.csv").set_index("model").missed_records.to_dict()
    imp = pd.read_csv(F / "permutation_importance.csv")
    out["importance_top"] = {f"{fit}|{m}": g.sort_values("importance_mean", ascending=False).head(8)
                             [["feature", "importance_mean", "importance_std"]].to_dict("records")
                             for (fit, m), g in imp.groupby(["fit", "model"])}
    out["iforest"] = pd.read_csv(F / "iforest_results.csv").to_dict("records")
    out["iforest_fp"] = pd.read_csv(F / "iforest_fp_profile.csv").to_dict("records")[0]
    out["significance"] = pd.read_csv(F / "model_significance.csv").to_dict("records")
    out["engineered_auc"] = pd.read_csv(F / "engineered_feature_auc.csv").to_dict("records")
    out["timing"] = pd.read_csv(F / "timing.csv").set_index("model").to_dict("index")
    out["manifest"] = json.loads((F / "run_manifest.json").read_text())
    # where do E1 false alarms fall? normal test flows with sttl = 254 vs the rest (seed 42)
    probs = pd.read_parquet(F / "seed42_probs.parquet")
    normal = te[te[TARGET] == 0]
    normal = normal.loc[normal.index.isin(probs[probs.exp == "E1"].test_row)]
    s254 = (normal.sttl == 254).to_numpy()
    out["fp_by_sttl"] = {}
    for m in MODELS:
        flag = probs[(probs.exp == "E1") & (probs.model == m)].set_index("test_row").prob.loc[normal.index].to_numpy() >= .5
        out["fp_by_sttl"][m] = {"fpr_254": float(flag[s254].mean()), "fpr_other": float(flag[~s254].mean()),
                                "share_fp_254": float(s254[flag].mean())}
    # Diagnostic: Fuzzers-held-out recall when the E2 threshold is lowered until the model flags the same share of
    # normal test flows as the E1 model at 0.5. This uses test normal flows, so it is not a deployable rule.
    out["matched_fpr"] = {}
    fz_rows = te.index[te[CATEGORY] == "Fuzzers"]
    for m in MODELS:
        e1 = probs[(probs.exp == "E1") & (probs.model == m)].set_index("test_row").prob
        e2 = probs[(probs.exp == "E2") & (probs.model == m) & (probs.heldout == "Fuzzers")].set_index("test_row").prob
        target = float((e1.loc[normal.index] >= .5).mean())
        n2 = e2.loc[normal.index].to_numpy()
        t = float(np.quantile(n2, 1 - target))
        out["matched_fpr"][m] = {"target_fpr": target, "threshold": t, "fpr": float((n2 >= t).mean()),
                                 "fuzz_recall": float((e2.loc[fz_rows] >= t).mean()),
                                 "fuzz_recall_e1": float((e1.loc[fz_rows] >= .5).mean())}
    return out, runs, catr, th, ab, nd


# ------------------------------------------------------------------ macros and tables
def build_macros_and_tables(E, R, runs, catr, th, ab):
    q, cl = E["quality"], E["cleaning"]
    macro("NumTrainRows", comma(cl["input_rows"])); macro("NumTestRows", comma(q["test"]["rows"]))
    macro("NumAfterDedup", comma(cl["after_exact_duplicate_removal"]))
    macro("NumConflictRemoved", comma(cl["conflicting_label_rows_removed"]))
    macro("NumTrainClean", comma(cl["final_rows"]))
    macro("NumTrainDup", comma(q["train"]["exact_dup"])); macro("NumTrainDupPct", pct(q["train"]["exact_dup_share"]))
    macro("NumTestDup", comma(q["test"]["exact_dup"])); macro("NumTestDupPct", pct(q["test"]["exact_dup_share"]))
    macro("NumTestSeen", comma(q["test_seen_in_train"])); macro("NumTestSeenPct", pct(q["test_seen_in_train"] / q["test"]["rows"]))
    macro("NumConflictRaw", comma(q["train"]["conflict_label_rows"]))
    macro("NumMultiCat", comma(q["train"]["multi_category_rows"]))
    macro("NumServiceDashPct", pct(q["train"]["service_dash_share"], 0))
    macro("NumAttackTrain", pct(q["attack_share_train"])); macro("NumAttackTest", pct(q["attack_share_test"]))
    macro("NumAttackTrainClean", pct(q["attack_share_train_clean"]))
    macro("NumPairsCorr", q["pairs_over_095"]); macro("NumSkewed", q["skewed_over_1"]); macro("NumNumeric", q["n_numeric"])
    macro("NumProtoValues", q["proto_values"]); macro("NumProtoFrequent", len(q["proto_frequent"]))
    macro("NumProtoBucketTrain", comma(q["proto_bucket_train_rows"]))
    macro("NumProtoBucketTrainAttack", pct(q["proto_bucket_train_attack"]))
    macro("NumProtoBucketTestAttack", pct(q["proto_bucket_test_attack"]))
    macro("NumUnseenStateRows", q["test_states_unseen_rows"])
    s = q["sttl"]
    macro("NumSttlTrainAttack", pct(s["train_attack"]["254"], 0)); macro("NumSttlTrainNormal", pct(s["train_normal"]["254"], 1))
    macro("NumSttlTestNormal", pct(s["test_normal"]["254"], 0)); macro("NumSttlTrainNormalThirtyOne", pct(s["train_normal"]["31"], 0))
    dups = {d["class"]: d for d in E["duplicates"]}
    macro("NumGenericDup", pct(dups["Generic"]["train_dup_share"])); macro("NumDosDup", pct(dups["DoS"]["train_dup_share"]))
    macro("NumDosSeen", pct(dups["DoS"]["test_seen_in_train_share"], 0))
    macro("NumGenericClean", comma([c for c in E["classes"] if c["class"] == "Generic"][0]["train_clean"]))
    macro("NumSeeds", R["n_seeds"])
    macro("NumFitsMain", comma(R["n_seeds"] * 3 * 10))
    for m in MODELS:
        t, e = SHORT[m], R["e1"][m]
        macro(f"Num{t}EAcc", f3(e["accuracy"])); macro(f"Num{t}EPrec", f3(e["precision"]))
        macro(f"Num{t}ERecall", f3(e["recall"])); macro(f"Num{t}EFone", f3(e["f1"]))
        macro(f"Num{t}EFpr", f3(e["fpr"])); macro(f"Num{t}EAuc", f3(e["roc_auc"])); macro(f"Num{t}EAp", f3(e["average_precision"]))
        macro(f"Num{t}EFp", comma(e["fp"])); macro(f"Num{t}EFn", comma(e["fn"]))
        ss = R["seeds_stats"][m]
        macro(f"Num{t}SeedEtwo", f"{ss['e2_mean_recall'][0]:.3f}"); macro(f"Num{t}SeedEtwoSd", f"{ss['e2_mean_recall'][1]:.3f}")
        macro(f"Num{t}SeedGap", f"{ss['gap'][0]:.3f}"); macro(f"Num{t}SeedGapSd", f"{ss['gap'][1]:.3f}")
        macro(f"Num{t}SeedEoneFpr", f"{ss['e1_fpr'][0]:.3f}"); macro(f"Num{t}SeedEoneFprSd", f"{ss['e1_fpr'][1]:.3f}")
        fz = ss["bycat"]["Fuzzers"]
        macro(f"Num{t}SeedFuzz", f"{fz['recall_mean']:.3f}"); macro(f"Num{t}SeedFuzzSd", f"{fz['recall_sd']:.3f}")
        macro(f"Num{t}SeedFuzzMin", f"{fz['recall_min']:.3f}"); macro(f"Num{t}SeedFuzzMax", f"{fz['recall_max']:.3f}")
        sds = {c: v["recall_sd"] for c, v in ss["bycat"].items()}
        macro(f"Num{t}MaxCatSd", f"{max(sds.values()):.3f}"); macro(f"Num{t}MaxCatSdName", max(sds, key=sds.get))
        for c in CATEGORIES:
            v = R["e2"][m][c]
            cn = mname(c)
            macro(f"Num{t}{cn}Recall", f3(v["recall"])); macro(f"Num{t}{cn}Fpr", f3(v["fpr"]))
            macro(f"Num{t}{cn}EoneRecall", f3(v["e1_recall"])); macro(f"Num{t}{cn}Auc", f3(v["auc"]))
            macro(f"Num{t}{cn}Fn", comma(v["fn"]))
            macro(f"Num{t}{cn}CiLo", f3(v["ci"][0])); macro(f"Num{t}{cn}CiHi", f3(v["ci"][1]))
        fprs = [R["e2"][m][c]["fpr"] for c in CATEGORIES]
        macro(f"Num{t}EtwoFprMin", f3(min(fprs))); macro(f"Num{t}EtwoFprMax", f3(max(fprs)))
        macro(f"Num{t}ExactUnseenRecall", f3(R["exact_unseen_recall"][m]))
        macro(f"Num{t}Missed", comma(R["missed_unique"][m]))
        macro(f"Num{t}FitS", f"{R['timing'][m]['fit_s']:.1f}")
        macro(f"Num{t}UsPerFlow", f"{R['timing'][m]['us_per_flow']:.1f}")
        macro(f"Num{t}FlowsPerS", comma(round(R['timing'][m]['flows_per_s'], -3)))
    macro("NumMissedAll", comma(R["missed_unique"]["missed_by_all_three"]))
    macro("NumMissedAny", comma(R["missed_unique"]["missed_by_any"]))
    macro("NumMissedAllFuzz", comma(R["missed_unique"]["missed_by_all_three_fuzzers"]))
    ov = R["exact_overlap"]
    macro("NumExactOverlapMean", pct(np.mean([v["exact_seen_share"] for v in ov.values()])))
    macro("NumExactOverlapDos", pct(ov["DoS"]["exact_seen_share"])); macro("NumExactOverlapFuzz", pct(ov["Fuzzers"]["exact_seen_share"]))
    # E1 table
    rows = []
    for m in MODELS:
        e = R["e1"][m]; ss = R["seeds_stats"][m]
        rows.append([m, f3(e["accuracy"]), f3(e["precision"]), f3(e["recall"]), f3(e["f1"]), f3(e["fpr"]),
                     f3(e["roc_auc"]), f3(e["average_precision"]), comma(e["fp"]), comma(e["fn"])])
    write_table("e1", ["Model", "Acc.", "Prec.", "Recall", "F1", "FPR", "AUC", "AP", "FP", "FN"], rows, "l" + "r" * 9)
    # E2 table: per category, three models recall (CI) and FPR
    rows = []
    for c in CATEGORIES:
        r = [CAT_SHORT.get(c, c), comma(R["e2"]["Logistic Regression"][c]["n"])]
        for m in MODELS:
            v = R["e2"][m][c]
            r += [f"{v['recall']:.3f}", f"{v['fpr']:.3f}"]
        r.append(pct(ov[c]["exact_seen_share"]))
        rows.append(r)
    mean_row = ["Mean", ""]
    for m in MODELS:
        mean_row += [f"{np.mean([R['e2'][m][c]['recall'] for c in CATEGORIES]):.3f}",
                     f"{np.mean([R['e2'][m][c]['fpr'] for c in CATEGORIES]):.3f}"]
    mean_row.append(pct(np.mean([v["exact_seen_share"] for v in ov.values()])))
    rows += ["MID", mean_row]
    write_table("e2", ["Held out", "$n$", "LR rec.", "LR FPR", "RF rec.", "RF FPR", "XGB rec.", "XGB FPR", "Seen"],
                rows, "lrrrrrrrr")
    # seeds table
    rows = []
    for m in MODELS:
        ss = R["seeds_stats"][m]
        fz = ss["bycat"]["Fuzzers"]
        rows.append([SHORT[m], f"{ss['e1_recall'][0]:.3f} $\\pm$ {ss['e1_recall'][1]:.3f}",
                     f"{ss['e1_fpr'][0]:.3f} $\\pm$ {ss['e1_fpr'][1]:.3f}",
                     f"{ss['e2_mean_recall'][0]:.3f} $\\pm$ {ss['e2_mean_recall'][1]:.3f}",
                     f"{ss['gap'][0]:.3f} $\\pm$ {ss['gap'][1]:.3f}",
                     f"{fz['recall_mean']:.3f} $\\pm$ {fz['recall_sd']:.3f}"])
    write_table("seeds", ["Model", "E1 recall", "E1 FPR", "E2 mean rec.", "Gap", "Fuzzers E2"], rows, "lrrrrr")
    # threshold table (E1 + Fuzzers)
    rows = []
    rule_name = {"default_0.5": "0.5 (default)", "val_max_F1": "Val. max-F1", "val_FPR_1pct": "Val. FPR$\\le$1\\%"}
    for m in MODELS:
        for rule in ["default_0.5", "val_max_F1", "val_FPR_1pct"]:
            a = th[(th.model == m) & (th.heldout == "All") & (th.rule == rule)].iloc[0]
            b = th[(th.model == m) & (th.heldout == "Fuzzers") & (th.rule == rule)].iloc[0]
            rows.append([SHORT[m], rule_name[rule], f"{a.threshold:.3f}", f"{a.val_fpr:.3f}", f"{a.test_recall:.3f}",
                         f"{a.test_fpr:.3f}", comma(a.test_fp), f"{b.threshold:.3f}", f"{b.test_recall:.3f}", f"{b.test_fpr:.3f}"])
        if m != MODELS[-1]:
            rows.append("MID")
    write_table("threshold", ["", "Rule", "E1 $t$", "Val FPR", "E1 rec.", "E1 FPR", "E1 FP", "Fuzz $t$", "Fuzz rec.",
                              "Fuzz FPR"], rows, "llrrrrrrrr")
    for m in MODELS:
        a = th[(th.model == m) & (th.heldout == "All") & (th.rule == "val_FPR_1pct")].iloc[0]
        t = SHORT[m]
        macro(f"Num{t}ThrT", f"{a.threshold:.3f}"); macro(f"Num{t}ThrValFpr", pct(a.val_fpr))
        macro(f"Num{t}ThrRecall", f3(a.test_recall)); macro(f"Num{t}ThrFpr", f3(a.test_fpr)); macro(f"Num{t}ThrFp", comma(a.test_fp))
        b = th[(th.model == m) & (th.heldout == "Fuzzers") & (th.rule == "val_FPR_1pct")].iloc[0]
        macro(f"Num{t}ThrFuzzRecall", f3(b.test_recall)); macro(f"Num{t}ThrFuzzFpr", f3(b.test_fpr))
        d = th[(th.model == m) & (th.heldout == "All") & (th.rule == "default_0.5")].iloc[0]
        macro(f"Num{t}ValFprDefault", pct(d.val_fpr))
    # ablation table: E1 FPR/recall and E2 mean recall, Fuzzers recall per variant
    full = runs[runs.seed == PRIMARY_SEED].assign(variant="full")
    allab = pd.concat([full, ab], ignore_index=True)
    rows = []
    vname = {"full": "All features", "no_TTL": "No TTL", "no_TTL_no_proto": "No TTL, no proto",
             "no_engineered": "No engineered"}
    for m in MODELS:
        for v in ["full", "no_TTL", "no_TTL_no_proto", "no_engineered"]:
            d = allab[(allab.model == m) & (allab.variant == v)]
            e1r = d[d.experiment == "E1"].iloc[0]
            e2d = d[d.experiment == "E2"].set_index("category")
            rows.append([SHORT[m], vname[v], f"{e1r.recall:.3f}", f"{e1r.fpr:.3f}", f"{e1r.roc_auc:.3f}",
                         f"{e2d.recall.mean():.3f}", f"{e2d.fpr.mean():.3f}", f"{e2d.loc['Fuzzers'].recall:.3f}"])
            t = SHORT[m]; vt = mname(v.replace("_", " "))
            macro(f"Num{t}Ab{vt}EoneFpr", f3(e1r.fpr)); macro(f"Num{t}Ab{vt}EoneRecall", f3(e1r.recall))
            macro(f"Num{t}Ab{vt}EtwoMean", f3(e2d.recall.mean())); macro(f"Num{t}Ab{vt}Fuzz", f3(e2d.loc["Fuzzers"].recall))
            macro(f"Num{t}Ab{vt}EtwoFpr", f3(e2d.fpr.mean())); macro(f"Num{t}Ab{vt}EoneAuc", f3(e1r.roc_auc))
        if m != MODELS[-1]:
            rows.append("MID")
    write_table("ablation", ["", "Variant", "E1 rec.", "E1 FPR", "E1 AUC", "E2 rec.", "E2 FPR", "Fuzz rec."], rows, "llrrrrrr")
    # Isolation Forest
    iso = pd.DataFrame(R["iforest"])
    for rule in ["val_p99", "val_p95"]:
        d = iso[iso.rule == rule].set_index("heldout")
        rt = "Ninetynine" if rule == "val_p99" else "Ninetyfive"
        macro(f"NumIf{rt}Recall", f3(d.loc["All"].if_recall)); macro(f"NumIf{rt}Fpr", f3(d.loc["All"].if_fpr))
        macro(f"NumIf{rt}FuzzRecall", f3(d.loc["Fuzzers"].if_recall)); macro(f"NumIf{rt}ValFpr", pct(d.loc["All"].val_fpr))
        macro(f"NumHy{rt}FuzzRecall", f3(d.loc["Fuzzers"].hybrid_recall)); macro(f"NumHy{rt}FuzzFpr", f3(d.loc["Fuzzers"].hybrid_fpr))
        macro(f"NumHy{rt}Fpr", f3(d.loc["All"].hybrid_fpr)); macro(f"NumHy{rt}Recall", f3(d.loc["All"].hybrid_recall))
    macro("NumIfAuc", f3(iso[(iso.rule == "val_p99") & (iso.heldout == "All")].if_auc.iloc[0]))
    fp = R["iforest_fp"]
    macro("NumIfFpSttlShare", pct(fp["share_flagged_with_sttl254"], 0))
    macro("NumIfFpSttlRate", f3(fp["fpr_on_sttl254_normals"])); macro("NumIfFpOtherRate", f3(fp["fpr_on_other_normals"]))
    rows = []
    for c in ["All"] + CATEGORIES:
        d = iso[(iso.rule == "val_p99") & (iso.heldout == c)].iloc[0]
        rows.append([CAT_SHORT.get(c, c) if c != "All" else "E1 (all)", f3(d.if_recall), f3(d.xgb_recall),
                     f3(d.hybrid_recall), f3(d.if_fpr), f3(d.xgb_fpr), f3(d.hybrid_fpr)])
    write_table("iforest", ["Test set", "IF rec.", "XGB rec.", "OR rec.", "IF FPR", "XGB FPR", "OR FPR"], rows, "lrrrrrr")
    # significance
    sig = pd.DataFrame(R["significance"])
    for _, r in sig.iterrows():
        tag = ("E" if r.experiment == "E1" else "Fz") + SHORT[r.a] + SHORT[r.b]
        macro(f"NumP{tag}", "\\textless{}\\,$10^{-6}$" if r.p_value < 1e-6 else f"= {r.p_value:.3g}")
        if r.experiment == "E1":
            macro(f"NumDF{tag}", f"{r.d_f1:+.3f}"); macro(f"NumDFLo{tag}", f"{r.d_f1_lo:+.3f}"); macro(f"NumDFHi{tag}", f"{r.d_f1_hi:+.3f}")
            macro(f"NumDFpr{tag}", f"{r.d_fpr:+.3f}"); macro(f"NumDFprLo{tag}", f"{r.d_fpr_lo:+.3f}"); macro(f"NumDFprHi{tag}", f"{r.d_fpr_hi:+.3f}")
    # near duplicates: share kept and recall at tolerance 0.5 for Fuzzers / mean
    ndr = pd.DataFrame(R["neardup"])
    for m in MODELS:
        t = SHORT[m]
        for tol, tt in [(0.5, "Half"), (1.0, "One")]:
            d = ndr[(ndr.model == m) & (ndr.tolerance == tol)].set_index("heldout")
            macro(f"Num{t}Nd{tt}MeanKept", pct(d.kept_share.mean())); macro(f"Num{t}Nd{tt}MeanRecall", f3(d.recall_kept.mean()))
            macro(f"Num{t}Nd{tt}FuzzRecall", f3(d.loc["Fuzzers"].recall_kept)); macro(f"Num{t}Nd{tt}FuzzKept", pct(d.loc["Fuzzers"].kept_share))
    nn = pd.DataFrame(R["nn_label"])
    for m in MODELS:
        d = nn[(nn.model == m) & (nn.heldout == "Fuzzers")].iloc[0]
        t = SHORT[m]
        macro(f"Num{t}FuzzNnNormal", pct(d.nn_normal_share, 0))
        macro(f"Num{t}FuzzMissNnNormal", pct(d.miss_rate_if_nn_normal, 0)); macro(f"Num{t}FuzzMissNnAttack", pct(d.miss_rate_if_nn_attack, 0))
    other = nn[nn.heldout != "Fuzzers"].groupby("heldout").nn_normal_share.first()
    macro("NumOtherNnNormalMax", pct(other.max(), 1)); macro("NumOtherNnNormalMaxName", other.idxmax())
    # Fuzzers profile
    fpz = pd.DataFrame(R["fuzzers_profile"])
    xm = fpz[(fpz.model == "XGBoost") & (fpz.group == "missed")].iloc[0]
    xd = fpz[(fpz.model == "XGBoost") & (fpz.group == "detected")].iloc[0]
    nt = fpz[fpz.group == "normal_test"].iloc[0]
    for nm, r in [("Missed", xm), ("Detected", xd), ("NormalTest", nt)]:
        macro(f"NumFz{nm}Sttl", pct(r.sttl_254_share, 0)); macro(f"NumFz{nm}N", comma(r.n))
        macro(f"NumFz{nm}Sbytes", comma(r.median_sbytes)); macro(f"NumFz{nm}Dur", f"{r.median_dur:.3f}")
        macro(f"NumFz{nm}Tcp", pct(r.tcp_share, 0)); macro(f"NumFz{nm}Dash", pct(r.service_dash_share, 0))
        macro(f"NumFz{nm}Smean", comma(r.median_smean))
    # engineered AUC
    ea = pd.DataFrame(R["engineered_auc"]).set_index("feature")
    for f in ["byte_ratio", "pkt_ratio", "bytes_per_pkt", "no_response", "sbytes", "dbytes"]:
        macro(f"NumAuc{mname(f.replace('_', ' '))}", f3(ea.loc[f].auc_separation))
    # importance top features (names) for E1 XGB and E2 Fuzzers XGB
    for key, tag in [("E1|XGBoost", "EoneXgb"), ("E2_Fuzzers|XGBoost", "FzXgb"), ("E1|Logistic Regression", "EoneLr"),
                     ("E1|Random Forest", "EoneRf")]:
        top = R["importance_top"][key]
        macro(f"NumImp{tag}First", top[0]["feature"].replace("_", "\\_"))
        macro(f"NumImp{tag}Second", top[1]["feature"].replace("_", "\\_"))
        macro(f"NumImp{tag}Third", top[2]["feature"].replace("_", "\\_"))
    for m in MODELS:
        t, v = SHORT[m], R["fp_by_sttl"][m]
        macro(f"Num{t}FprSttl", pct(v["fpr_254"], 0)); macro(f"Num{t}FprOther", pct(v["fpr_other"], 1))
        macro(f"Num{t}FpShareSttl", pct(v["share_fp_254"], 0))
    # threshold rule applied to the nine E2 runs (each run's own training-only validation split)
    for m in MODELS:
        t = SHORT[m]
        for rule, rt in [("default_0.5", "Def"), ("val_FPR_1pct", "Low")]:
            d = th[(th.model == m) & (th.heldout != "All") & (th.rule == rule)]
            macro(f"Num{t}ThrEtwo{rt}Recall", f3(d.test_recall.mean())); macro(f"Num{t}ThrEtwo{rt}Fpr", f3(d.test_fpr.mean()))
    nd = pd.read_parquet(F / "neardup_records.parquet")
    f = nd[(nd.model == "XGBoost") & (nd.heldout == "Fuzzers")]
    TE = R["_te"]
    rec, miss = TE.loc[f.test_row], (f.prob < .5).to_numpy()
    macro("NumFzMissedReply", pct((rec[miss].dpkts > 0).mean(), 0)); macro("NumFzDetectedReply", pct((rec[~miss].dpkts > 0).mean(), 0))
    macro("NumFzNormalReply", pct((TE[TE[CATEGORY] == "Normal"].dpkts > 0).mean(), 0))
    lrg = ab[(ab.model == "Logistic Regression") & (ab.variant == "no_TTL") & (ab.category == "Generic")].recall.iloc[0]
    macro("NumLRAbNoTtlGeneric", f3(lrg))
    sig = pd.DataFrame(R["significance"])
    macro("NumMcnXgbRfOnly", comma(sig.iloc[0].a_only_correct)); macro("NumMcnRfXgbOnly", comma(sig.iloc[0].b_only_correct))
    # matched-FPR diagnostic for held-out Fuzzers
    gaps = []
    for m in MODELS:
        t, v = SHORT[m], R["matched_fpr"][m]
        macro(f"Num{t}MatchFpr", f3(v["target_fpr"])); macro(f"Num{t}MatchT", f3(v["threshold"]))
        macro(f"Num{t}MatchFuzz", f3(v["fuzz_recall"])); macro(f"Num{t}MatchFuzzEone", f3(v["fuzz_recall_e1"]))
        macro(f"Num{t}MatchGap", f"{v['fuzz_recall_e1'] - v['fuzz_recall']:.2f}")
        gaps.append(v["fuzz_recall_e1"] - v["fuzz_recall"])
    macro("NumMatchGapMin", f"{min(gaps):.2f}"); macro("NumMatchGapMax", f"{max(gaps):.2f}")
    mf = [R["matched_fpr"][m]["fuzz_recall"] for m in MODELS]
    macro("NumMatchFuzzMin", f3(min(mf))); macro("NumMatchFuzzMax", f3(max(mf)))
    # ten-seed generalisation gap range and fold-count facts used in the text
    sg = [R["seeds_stats"][m]["gap"][0] for m in MODELS]
    macro("NumSeedGapMin", f"{min(sg):.3f}"); macro("NumSeedGapMax", f"{max(sg):.3f}")
    # max-F1 rule for LR: threshold and extra false alarms
    a = th[(th.model == "Logistic Regression") & (th.heldout == "All") & (th.rule == "val_max_F1")].iloc[0]
    d = th[(th.model == "Logistic Regression") & (th.heldout == "All") & (th.rule == "default_0.5")].iloc[0]
    macro("NumLRMaxFoneT", f"{a.threshold:.2f}"); macro("NumLRMaxFoneFpr", f3(a.test_fpr))
    macro("NumLRMaxFoneExtraFp", comma(int(a.test_fp - d.test_fp)))
    # largest change in RF held-out Fuzzers recall without engineered features
    full_rf = runs[(runs.seed == PRIMARY_SEED) & (runs.model == "Random Forest") & (runs.experiment == "E2") &
                   (runs.category == "Fuzzers")].recall.iloc[0]
    noeng = ab[(ab.model == "Random Forest") & (ab.variant == "no_engineered") & (ab.experiment == "E2") &
               (ab.category == "Fuzzers")].recall.iloc[0]
    macro("NumRFNoEngFuzzDelta", f"{noeng - full_rf:+.3f}")
    lines = ["% Auto-generated by summarize_final.py from results/final/ -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (REP / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    REP.mkdir(exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    tr_raw, te, info = load_data(Path("data"), check_hash=True)
    tr, clean = clean_train(tr_raw)
    E = eda(tr_raw, tr, te, {**info, **clean})
    R, runs, catr, th, ab, nd = results(te)
    R["_te"] = te
    build_macros_and_tables(E, R, runs, catr, th, ab)
    del R["_te"]
    data = {"eda": E, "results": R}
    (F / "report_data.json").write_text(json.dumps(data, indent=1, default=float).replace("NaN", "null"))
    print(f"wrote {len(MACROS)} macros, tables in {TAB}/, and {F/'report_data.json'}")


if __name__ == "__main__":
    main()
