"""Evaluation metrics, Wilson intervals and McNemar's test."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def get_metrics(y, prob, threshold: float = 0.5) -> dict:
    y = np.asarray(y)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
            "roc_auc": roc_auc_score(y, prob), "average_precision": average_precision_score(y, prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def wilson(k: int, n: int, level: float = 0.95):
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def mcnemar(correct_a, correct_b) -> dict:
    """McNemar's test (continuity-corrected) on paired per-record correctness."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    return {"a_only_correct": n01, "b_only_correct": n10, "chi2": float(stat), "p_value": float(chi2.sf(stat, 1))}
