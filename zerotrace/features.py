"""Feature creation and fold-local preprocessing.

FlowFeatures is the first step of every model pipeline, so all data-dependent choices
(correlation pruning, which columns get log1p, scaling, one-hot categories) are learned
from the training data of the current fit or CV fold only.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEG, CATEGORY, ID, TARGET

ENGINEERED = ("byte_ratio", "pkt_ratio", "bytes_per_pkt", "no_response")
# is_ftp_login is documented as binary but takes 0/1/2/4 and duplicates ct_ftp_cmd (r = 1.00).
ALWAYS_DROPPED = ("is_ftp_login",)


class Log1p(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class FlowFeatures(BaseEstimator, TransformerMixin):
    """Engineer four flow features, prune |r| > corr_threshold pairs, log1p skewed non-negative
    columns, standardise numerics and one-hot encode proto/service/state.

    drop:      input columns removed before anything else (used for the TTL / proto ablation).
    engineer:  add the four engineered features (False for the engineered-feature ablation).
    """

    def __init__(self, categorical=CATEG, corr_threshold=0.95, min_frequency=100, drop=(), engineer=True):
        self.categorical = categorical
        self.corr_threshold = corr_threshold
        self.min_frequency = min_frequency
        self.drop = drop
        self.engineer = engineer

    def _engineer(self, X):
        x = X.drop(columns=[c for c in (ID, CATEGORY, TARGET, *self.drop) if c in X.columns]).copy()
        if self.engineer:
            x["byte_ratio"] = np.log1p(x.sbytes) - np.log1p(x.dbytes)
            x["pkt_ratio"] = np.log1p(x.spkts) - np.log1p(x.dpkts)
            x["bytes_per_pkt"] = (x.sbytes + x.dbytes) / (x.spkts + x.dpkts).clip(lower=1)
            x["no_response"] = (x.dpkts == 0).astype("int8")
        return x

    def fit(self, X, y=None):
        x = self._engineer(X)
        self.cat_ = [c for c in self.categorical if c not in self.drop]
        numeric = [c for c in x.columns if c not in self.cat_ and c not in ALWAYS_DROPPED]
        # Greedy correlation pruning, learned only from the current training data.
        corr = x[numeric].corr().abs().fillna(0)
        keep = []
        for col in numeric:
            if all(corr.loc[col, prior] <= self.corr_threshold for prior in keep):
                keep.append(col)
        self.numeric_ = keep
        self.log_ = [c for c in keep if x[c].min() >= 0 and x[c].skew() > 1]
        self.linear_ = [c for c in keep if c not in self.log_]
        self.pipe_ = ColumnTransformer([
            ("log", Pipeline([("log1p", Log1p()), ("scale", StandardScaler())]), self.log_),
            ("linear", StandardScaler(), self.linear_),
            ("cat", OneHotEncoder(min_frequency=self.min_frequency, handle_unknown="infrequent_if_exist",
                                  sparse_output=False), self.cat_),
        ], verbose_feature_names_out=True)
        self.pipe_.fit(x, y)
        return self

    def transform(self, X):
        return self.pipe_.transform(self._engineer(X))

    def get_feature_names_out(self, input_features=None):
        return self.pipe_.get_feature_names_out()
