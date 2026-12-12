"""Data, results and model helpers for the ZeroTrace Streamlit demo.

Everything here reuses the project's shared `zerotrace` package and the result files in results/final/, so the demo
shows the same pipeline, hyperparameters and test scores as the report. Nothing in this module depends on Streamlit;
the app adds caching on top.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # import zerotrace without installing it

from zerotrace import (CATEGORIES, CATEGORY, MODELS, TARGET, clean_train, feature_columns,  # noqa: E402
                       fit_fixed, get_metrics, heldout_split, load_data)
from zerotrace.config import EXPECTED, ID, PRIMARY_SEED  # noqa: E402

DATA = REPO / "data"
RESULTS = REPO / "results" / "final"
FIGURES = REPO / "figures" / "final"
REPO_URL = "https://github.com/yousifalansari/ZeroTrace_DSAI_Zero_Day_ML_Model"

EXPECTED_CLASSES = list(EXPECTED)  # Normal + the nine attack categories, largest first
SCENARIOS = ["All"] + CATEGORIES        # "All" is E1; any category name is the E2 run that holds it out
SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "XGBoost": "XGB"}
# Same model colours as the report and poster figures (validated categorical palette).
COLORS = {"Logistic Regression": "#257de0", "Random Forest": "#f47230", "XGBoost": "#00b894"}
RULES = {"default_0.5": "Default (0.5)", "val_max_F1": "Max F1 on validation",
         "val_FPR_1pct": "1% false alarms on validation"}
METRICS = {"recall": "Attack recall", "fpr": "False-positive rate (normal traffic)", "roc_auc": "ROC-AUC",
           "average_precision": "Average precision", "f1": "F1", "precision": "Precision"}


def scenario_label(cat: str) -> str:
    return "E1: all nine attack categories in training" if cat == "All" else f"E2: {cat} held out of training"


# ----------------------------------------------------------------------------------------------- data
def load_partitions():
    """Official partitions, verified, with the training set cleaned exactly as in the report."""
    tr_raw, te, info = load_data(DATA, check_hash=False)
    tr, clean = clean_train(tr_raw)
    return tr_raw, tr, te, {**info, **clean}


def split(tr: pd.DataFrame, te: pd.DataFrame, cat: str):
    """E1 uses everything; E2 trains without `cat` and tests on Normal + `cat`."""
    return (tr, te) if cat == "All" else heldout_split(tr, te, cat)


def input_columns(te: pd.DataFrame) -> list[str]:
    """The 42 flow attributes a model receives (id, attack_cat and label are never inputs)."""
    return feature_columns(te)


# -------------------------------------------------------------------------------------------- results
def runs() -> pd.DataFrame:
    """Every E1/E2 run: 10 seeds x 3 models x (E1 + 9 E2)."""
    return pd.read_csv(RESULTS / "runs.csv")


def seed_summary(r: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD over the ten seeds for each (model, experiment, category)."""
    cols = list(METRICS)
    g = r.groupby(["model", "experiment", "category"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    out["seeds"] = g.size().to_numpy()
    return out


def e1_category_recall() -> pd.DataFrame:
    """Share of each test class flagged by the E1 model (t = 0.5), mean over seeds."""
    c = pd.read_csv(RESULTS / "e1_category_recall.csv")
    c["rate"] = c.flagged / c.n
    return c.groupby(["model", "category"]).rate.agg(["mean", "std"]).reset_index()


def stored_scores() -> pd.DataFrame:
    """Seed-42 test probabilities for all 30 runs (the runs behind the report's single-seed tables and figures)."""
    return pd.read_parquet(RESULTS / "seed42_probs.parquet")


def scores_for(probs: pd.DataFrame, model: str, cat: str) -> pd.Series:
    exp = "E1" if cat == "All" else "E2"
    s = probs[(probs.exp == exp) & (probs.model == model) & (probs.heldout == cat)]
    return s.set_index("test_row").prob


def threshold_rules() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "threshold_results.csv")


def best_params(model: str, cat: str, seed: int = PRIMARY_SEED) -> dict:
    """Hyperparameters chosen by 3-fold CV for this run in the reported study."""
    r = runs()
    row = r[(r.seed == seed) & (r.model == model) & (r.category == cat)].iloc[0]
    return json.loads(row.best_params)


def class_counts() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "eda_class_counts.csv")


def duplicates() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "eda_duplicates.csv")


def manifest() -> dict:
    return json.loads((RESULTS / "run_manifest.json").read_text())


# --------------------------------------------------------------------------------------------- models
def train(model: str, cat: str, tr: pd.DataFrame, te: pd.DataFrame, n_jobs: int = -1):
    """Refit one reported run (seed 42, its CV-chosen hyperparameters) on the full cleaned training data.

    Returns (pipeline, test probabilities indexed by test row, fit seconds).
    """
    trc, sub = split(tr, te, cat)
    t = time.perf_counter()
    pipe, prob, _ = fit_fixed(model, trc, sub, PRIMARY_SEED, best_params(model, cat), n_jobs=n_jobs)
    return pipe, pd.Series(prob, index=sub.index), time.perf_counter() - t


# ----------------------------------------------------------------------------------------- evaluation
def evaluate(test: pd.DataFrame, prob: pd.Series, threshold: float) -> dict:
    sub = test.loc[prob.index]
    return get_metrics(sub[TARGET].to_numpy(), prob.to_numpy(), threshold)


def flagged_by_class(test: pd.DataFrame, prob: pd.Series, threshold: float) -> pd.DataFrame:
    sub = test.loc[prob.index]
    flag = prob.to_numpy() >= threshold
    out = (pd.DataFrame({"class": sub[CATEGORY].to_numpy(), "flagged": flag})
           .groupby("class").flagged.agg(["size", "sum", "mean"]).reset_index())
    out.columns = ["Test class", "Flows", "Flagged as attack", "Share flagged"]
    order = {c: i for i, c in enumerate(EXPECTED)}
    return out.sort_values("Test class", key=lambda s: s.map(order)).reset_index(drop=True)


def check_upload(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Problems that stop an uploaded table from being scored (empty list = fine)."""
    problems = []
    missing = [c for c in cols if c not in df.columns]
    if missing:
        problems.append(f"Missing {len(missing)} required column(s): {', '.join(missing[:12])}"
                        + (" ..." if len(missing) > 12 else ""))
    if df.empty:
        problems.append("The file has no rows.")
    if not missing:
        numeric = [c for c in cols if c not in ("proto", "service", "state")]
        bad = [c for c in numeric if not pd.api.types.is_numeric_dtype(df[c])]
        if bad:
            problems.append(f"Non-numeric values in: {', '.join(bad[:12])}")
        if df[cols].isna().any().any():
            problems.append("Some required cells are empty.")
    return problems


def score(pipe, flows: pd.DataFrame, cols: list[str], threshold: float) -> pd.DataFrame:
    """Probability of attack and verdict for each flow; known labels are kept for comparison."""
    prob = pipe.predict_proba(flows[cols])[:, 1]
    out = pd.DataFrame({"attack_probability": prob, "verdict": np.where(prob >= threshold, "Attack", "Normal")},
                       index=flows.index)
    for c in (CATEGORY, TARGET, ID):
        if c in flows.columns:
            out[c] = flows[c].to_numpy()
    return out


__all__ = ["CATEGORIES", "CATEGORY", "COLORS", "EXPECTED_CLASSES", "MODELS", "METRICS", "REPO_URL", "RULES", "SCENARIOS", "SHORT",
           "TARGET", "best_params", "check_upload", "class_counts", "duplicates", "e1_category_recall", "evaluate",
           "flagged_by_class", "input_columns", "load_partitions", "manifest", "runs",
           "scenario_label", "score", "scores_for", "seed_summary", "split", "stored_scores", "threshold_rules",
           "train", "FIGURES"]
