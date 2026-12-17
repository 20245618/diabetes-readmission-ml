"""Model zoo, preprocessing transformers and metric helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RANDOM_STATE, TABLES  # noqa: E402

N_JOBS = 16


def build_final_model(key: str, X: pd.DataFrame, seed: int = RANDOM_STATE):
    """Build a model by name; 'tuned_lgbm' / 'tuned_xgb' load the Optuna best params."""
    if key.startswith("tuned_"):
        import json
        base = key.split("_", 1)[1]
        with open(TABLES / f"tuning_{base}_best_params.json", encoding="utf-8") as f:
            params = json.load(f)["best_params"]
        return build_model(base, X, params=params, seed=seed)
    return build_model(key, X, seed=seed)


def final_pred_files(key: str):
    """(dev_oof_npy, test_npy) file names for a model key."""
    if key.startswith("tuned_"):
        return f"{key}_dev_oof.npy", f"{key}_test.npy"
    return f"bench_{key}_dev_oof.npy", f"bench_{key}_test.npy"


def split_cols(X: pd.DataFrame):
    num = [c for c in X.columns if str(X[c].dtype) != "category"]
    cat = [c for c in X.columns if str(X[c].dtype) == "category"]
    return num, cat


# ---------------------------------------------------------------------------
# Preprocessors
# ---------------------------------------------------------------------------
def linear_preprocessor(num, cat, min_freq: int = 30):
    """Median imputation + scaling for numeric; rare-level grouping + one-hot for categorical."""
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])


def to_str_cats(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if str(X[c].dtype) == "category":
            X[c] = X[c].astype(str)
    return X


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def build_model(key: str, X: pd.DataFrame, params: dict | None = None,
                class_weight: str | None = None, seed: int = RANDOM_STATE):
    """Return an unfitted estimator (Pipeline) for the requested model key.

    keys: lr | mlp | rf | lgbm | xgb | catboost
    """
    params = dict(params or {})
    num, cat = split_cols(X)
    if key == "lr":
        Xs = to_str_cats(X)
        pre = linear_preprocessor(num, cat)
        clf = LogisticRegression(alpha=params.get("alpha", 1.0), max_iter=2000,
                                 class_weight=class_weight, random_state=seed)
        return Pipeline([("pre", pre), ("clf", clf)])
    if key == "mlp":
        Xs = to_str_cats(X)
        pre = linear_preprocessor(num, cat)
        clf = MLPClassifier(hidden_layer_sizes=params.get("hidden", (128, 64)),
                            alpha=params.get("alpha", 1e-3), batch_size=512,
                            learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                            n_iter_no_change=6, validation_fraction=0.1, random_state=seed)
        return Pipeline([("pre", pre), ("clf", clf)])
    if key == "rf":
        Xs = to_str_cats(X)
        pre = linear_preprocessor(num, cat)
        clf = RandomForestClassifier(n_estimators=params.get("n_estimators", 500),
                                     min_samples_leaf=params.get("min_samples_leaf", 5),
                                     max_features=params.get("max_features", "sqrt"),
                                     n_jobs=N_JOBS, random_state=seed,
                                     class_weight=class_weight)
        return Pipeline([("pre", pre), ("clf", clf)])
    if key == "lgbm":
        from lightgbm import LGBMClassifier
        p = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
        p.update(params)
        return LGBMClassifier(**p, class_weight=class_weight, n_jobs=N_JOBS,
                              random_state=seed, verbose=-1)
    if key == "xgb":
        from xgboost import XGBClassifier
        p = dict(n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)
        p.update(params)
        return XGBClassifier(**p, tree_method="hist", enable_categorical=True,
                             eval_metric="aucpr", n_jobs=N_JOBS, random_state=seed,
                             class_weight=class_weight)
    if key == "catboost":
        from catboost import CatBoostClassifier
        p = dict(iterations=800, learning_rate=0.06, depth=6, l2_leaf_reg=3.0)
        p.update(params)
        model = CatBoostClassifier(**p, random_seed=seed, verbose=0, thread_count=N_JOBS,
                                   allow_writing_files=False)
        return CatBoostWrapper(model, cat, class_weight)
    raise ValueError(key)


class CatBoostWrapper:
    """Small adapter so CatBoost accepts the shared design matrix and class weights."""

    def __init__(self, model, cat_cols, class_weight=None):
        self.model = model
        self.cat_cols = cat_cols
        self.class_weight = class_weight

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_cols:
            s = X[c]
            if str(s.dtype) == "category":
                if "MISSING" not in s.cat.categories:
                    s = s.cat.add_categories(["MISSING"])
                s = s.fillna("MISSING")
            else:
                s = s.fillna("MISSING")
            X[c] = s.astype(str)
        return X

    def fit(self, X, y):
        Xp = self._prep(X)
        kw = {}
        if self.class_weight == "balanced":
            pos = float(np.mean(y))
            kw["class_weights"] = [1.0, (1.0 - pos) / pos]
        self.model.fit(Xp, y, cat_features=self.cat_cols, **kw)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))

    def __getattr__(self, item):
        return getattr(self.model, item)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Equal-width ECE (standard definition)."""
    y_true = np.asarray(y_true, float)
    y_prob = np.asarray(y_prob, float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def adaptive_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Equal-frequency (adaptive) ECE, more robust under class imbalance."""
    y_true = np.asarray(y_true, float)
    y_prob = np.asarray(y_prob, float)
    order = np.argsort(y_prob)
    chunks = np.array_split(order, n_bins)
    ece = 0.0
    for ch in chunks:
        if len(ch) == 0:
            continue
        ece += len(ch) / len(y_prob) * abs(y_true[ch].mean() - y_prob[ch].mean())
    return float(ece)


def brier_decomposition(y_true, y_prob, n_bins: int = 10):
    """Murphy (1973) decomposition: BS = reliability - resolution + uncertainty."""
    y_true = np.asarray(y_true, float)
    y_prob = np.asarray(y_prob, float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins[1:-1], right=False), 0, n_bins - 1)
    n = len(y_true)
    p_bar = y_true.mean()
    rel = res = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        nk = m.sum()
        rel += nk / n * (y_prob[m].mean() - y_true[m].mean()) ** 2
        res += nk / n * (y_true[m].mean() - p_bar) ** 2
    unc = p_bar * (1 - p_bar)
    return {"reliability": float(rel), "resolution": float(res), "uncertainty": float(unc)}


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "aece": adaptive_ece(y_true, y_prob),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "threshold": float(threshold), "pos_rate_pred": float(y_hat.mean()),
    }


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold maximising F1 on a validation set (sweep over candidate cut-points)."""
    grid = np.unique(np.quantile(y_prob, np.linspace(0.01, 0.99, 200)))
    f1s = [f1_score(y_true, (y_prob >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def recall_at_fpr(y_true, y_prob, target_fpr: float = 0.10) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ok = fpr <= target_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0