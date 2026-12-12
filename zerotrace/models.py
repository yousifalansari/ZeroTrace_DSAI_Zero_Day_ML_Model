"""Model pipelines, hyperparameter grids and the fit/evaluate routines."""
from __future__ import annotations

import json
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import TARGET
from .features import FlowFeatures
from .metrics import get_metrics


def build_model(name: str, seed: int, n_jobs: int = -1, **feature_kwargs):
    """Return (pipeline, grid). feature_kwargs go to FlowFeatures (e.g. drop=..., engineer=False)."""
    if name == "Logistic Regression":
        clf = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)
        grid = {"clf__C": [0.1, 1, 10]}
    elif name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                     n_jobs=n_jobs, random_state=seed)
        grid = {"clf__max_depth": [None, 18]}
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.08, subsample=.9,
                            colsample_bytree=.9, reg_lambda=1, objective="binary:logistic",
                            eval_metric="logloss", n_jobs=n_jobs, random_state=seed, tree_method="hist")
        grid = {"clf__max_depth": [4, 6]}
    else:
        raise ValueError(name)
    return Pipeline([("prep", FlowFeatures(**feature_kwargs)), ("clf", clf)]), grid


def _class_weight(pipe, name, train):
    # XGBoost: weight positives by the normal/attack ratio of *this* run's training data.
    if name == "XGBoost":
        pos = int((train[TARGET] == 1).sum())
        neg = int((train[TARGET] == 0).sum())
        pipe.set_params(clf__scale_pos_weight=neg / max(pos, 1))


def fit_eval(name, train, test, seed, n_jobs: int = -1, **feature_kwargs):
    """Tune with 3-fold stratified CV (F1) on `train`, refit on all of `train`, score `test` at t = 0.5."""
    pipe, grid = build_model(name, seed, n_jobs=n_jobs, **feature_kwargs)
    _class_weight(pipe, name, train)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=1, refit=True, error_score="raise")
    t = time.perf_counter()
    search.fit(train, train[TARGET])
    fit_s = time.perf_counter() - t
    best = search.best_estimator_
    t = time.perf_counter()
    prob = best.predict_proba(test)[:, 1]
    pred_s = time.perf_counter() - t
    m = get_metrics(test[TARGET], prob)
    m.update({"model": name, "best_params": json.dumps(search.best_params_, sort_keys=True),
              "cv_best_f1": search.best_score_, "fit_and_cv_seconds": fit_s, "prediction_seconds": pred_s,
              "threshold": 0.5})
    return best, prob, m


def fit_fixed(name, train, test, seed, params: dict, n_jobs: int = -1, **feature_kwargs):
    """Single fit with given hyperparameters (no CV); used for timing and the demo models."""
    pipe, _ = build_model(name, seed, n_jobs=n_jobs, **feature_kwargs)
    _class_weight(pipe, name, train)
    pipe.set_params(**params)
    t = time.perf_counter()
    pipe.fit(train, train[TARGET])
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    prob = pipe.predict_proba(test)[:, 1]
    pred_s = time.perf_counter() - t
    m = get_metrics(test[TARGET], prob)
    m.update({"fit_s": fit_s, "pred_s": pred_s})
    return pipe, prob, m
