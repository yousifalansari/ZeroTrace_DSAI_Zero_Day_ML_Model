"""Tests for the shared pipeline. Run from the repository root:  python -m pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zerotrace import (CATEGORY, ID, TARGET, FlowFeatures, clean_train, feature_columns, fit_eval, get_metrics,
                       heldout_split, load_data, mcnemar, wilson)

DATA = Path(__file__).resolve().parents[1] / "data"
needs_data = pytest.mark.skipif(not (DATA / "train.csv").exists(), reason="data/train.csv not present")


@pytest.fixture(scope="module")
def data():
    tr_raw, te, info = load_data(DATA, check_hash=True)
    tr, clean = clean_train(tr_raw)
    return tr_raw, tr, te, clean


@needs_data
def test_partitions_and_cleaning(data):
    tr_raw, tr, te, clean = data
    assert clean == {"input_rows": 175341, "after_exact_duplicate_removal": 107740,
                     "conflicting_label_rows_removed": 458, "final_rows": 107282}
    assert len(te) == 82332                                  # the test partition is never cleaned
    assert not tr.duplicated(feature_columns(tr) + [CATEGORY, TARGET]).any()
    assert (tr.groupby(feature_columns(tr), dropna=False)[TARGET].nunique() == 1).all()


@needs_data
def test_heldout_split_removes_category(data):
    _, tr, te, _ = data
    trc, sub = heldout_split(tr, te, "Fuzzers")
    assert "Fuzzers" not in set(trc[CATEGORY])
    assert set(sub[CATEGORY]) == {"Normal", "Fuzzers"}
    assert len(sub) == 37000 + 6062


@needs_data
def test_features_exclude_labels_and_handle_unseen_values(data):
    _, tr, te, _ = data
    ff = FlowFeatures().fit(tr.sample(5000, random_state=0))
    names = list(ff.get_feature_names_out())
    assert not any(k in n for n in names for k in (TARGET, CATEGORY, "__id", "is_ftp_login"))
    assert any(n.endswith("byte_ratio") for n in names)
    Xt = ff.transform(te)                                    # test has state values (ACC, CLO) unseen in training
    assert Xt.shape[0] == len(te) and np.isfinite(Xt).all()


@needs_data
def test_ablation_switches(data):
    _, tr, _, _ = data
    s = tr.sample(5000, random_state=0)
    ff = FlowFeatures(drop=("sttl", "dttl", "ct_state_ttl", "proto")).fit(s)
    names = " ".join(ff.get_feature_names_out())
    assert "sttl" not in names and "dttl" not in names and "ct_state_ttl" not in names and "proto_" not in names
    ff2 = FlowFeatures(engineer=False).fit(s)
    assert not any(e in " ".join(ff2.get_feature_names_out())
                   for e in ("byte_ratio", "pkt_ratio", "bytes_per_pkt", "no_response"))


def test_preprocessing_is_fit_on_training_data_only():
    rng = np.random.default_rng(0)
    def frame(n, shift):
        return pd.DataFrame({ID: range(n), "proto": "tcp", "service": "-", "state": "FIN",
                             "sbytes": rng.integers(1, 100, n) + shift, "dbytes": rng.integers(1, 100, n),
                             "spkts": rng.integers(1, 10, n), "dpkts": rng.integers(0, 10, n),
                             "dur": rng.random(n) + shift, CATEGORY: "Normal", TARGET: 0})
    train, test = frame(500, 0), frame(500, 1000)
    ff = FlowFeatures().fit(train)
    before = ff.transform(train.head(5)).copy()
    ff.transform(test)                                       # transforming test must not refit anything
    assert np.allclose(before, ff.transform(train.head(5)))


def test_metrics_and_intervals():
    m = get_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5 and m["fpr"] == 0.5
    lo, hi = wilson(44, 44)                                  # Worms: perfect recall on 44 records
    assert round(lo, 3) == 0.920 and hi == pytest.approx(1.0)
    r = mcnemar([1, 1, 1, 0], [1, 0, 0, 0])
    assert (r["a_only_correct"], r["b_only_correct"]) == (2, 0)


@needs_data
def test_reproduces_pr02_logistic_regression(data):
    """Seed-42 E1 Logistic Regression must reproduce the PR02 confusion counts exactly."""
    _, tr, te, _ = data
    _, _, m = fit_eval("Logistic Regression", tr, te, 42)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (44433, 899, 12412, 24588)
