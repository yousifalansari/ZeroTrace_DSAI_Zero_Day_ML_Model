"""Loading, verification and training-set cleaning for the official UNSW-NB15 partitions."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CATEGORY, EXPECTED, ID, TARGET

TRAIN_SHA256 = "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"
TEST_SHA256 = "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"


def digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_data(data_dir=Path("data"), check_hash: bool = False):
    """Load train/test partitions and verify shapes, labels and per-category counts.

    Returns (train, test, info). With check_hash=True the SHA-256 digests must match the
    versions used for the reported results.
    """
    data_dir = Path(data_dir)
    train_p, test_p = data_dir / "train.csv", data_dir / "test.csv"
    if not train_p.exists() or not test_p.exists():
        raise FileNotFoundError(f"Expected {train_p} and {test_p}. See README.md for download instructions.")
    train, test = pd.read_csv(train_p), pd.read_csv(test_p)
    assert train.shape == (175341, 45) and test.shape == (82332, 45), (train.shape, test.shape)
    for d in (train, test):
        assert ((d[CATEGORY] == "Normal") == (d[TARGET] == 0)).all(), "label / attack_cat mismatch"
    for c, (ntr, nte) in EXPECTED.items():
        assert (train[CATEGORY] == c).sum() == ntr and (test[CATEGORY] == c).sum() == nte, c
    info = {"train_sha256": digest(train_p), "test_sha256": digest(test_p),
            "train_shape": list(train.shape), "test_shape": list(test.shape)}
    if check_hash:
        assert info["train_sha256"] == TRAIN_SHA256 and info["test_sha256"] == TEST_SHA256, "dataset hash mismatch"
    return train, test, info


def feature_columns(d: pd.DataFrame) -> list[str]:
    """The 42 flow attributes (everything except the record id, attack_cat and label)."""
    return [c for c in d.columns if c not in (ID, CATEGORY, TARGET)]


def clean_train(d: pd.DataFrame):
    """Remove exact duplicate training rows (ignoring id), then every row whose feature vector
    occurs with both labels. The official test partition is never cleaned."""
    feats = feature_columns(d)
    dedup = d.drop_duplicates(feats + [CATEGORY, TARGET]).copy()
    conflict = dedup.groupby(feats, dropna=False)[TARGET].transform("nunique") > 1
    out = dedup.loc[~conflict].reset_index(drop=True)
    info = {"input_rows": len(d), "after_exact_duplicate_removal": len(dedup),
            "conflicting_label_rows_removed": int(conflict.sum()), "final_rows": len(out)}
    return out, info


def heldout_split(train: pd.DataFrame, test: pd.DataFrame, category: str):
    """E2 (LOACO): training data without `category`; test data = Normal + `category` records."""
    return (train.loc[train[CATEGORY] != category],
            test.loc[test[CATEGORY].isin(["Normal", category])])


def row_hashes(d: pd.DataFrame, cols) -> np.ndarray:
    """Stable per-row hash of the given columns, used for exact feature-vector overlap checks."""
    return pd.util.hash_pandas_object(d[cols].astype(str), index=False).to_numpy()
