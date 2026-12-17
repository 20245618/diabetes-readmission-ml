"""Stage 3e - Class-imbalance strategies with the LightGBM model (Protocol A).

Strategies:
  none              : plain Logloss (threshold 0.5 or tuned on dev OOF)
  class_weight      : class_weight='balanced'
  undersample_1to2  : random undersampling of negatives, ratio 2 negatives per positive
  undersample_1to1  : balanced random undersampling
Each is evaluated on the same patient-grouped folds (dev OOF) and the untouched test fold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, RANDOM_STATE  # noqa: E402
from models import build_model, compute_metrics, best_f1_threshold  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

STRATEGIES = ["none", "class_weight", "undersample_1to2", "undersample_1to1"]


def fit_predict(strategy: str, X_tr, y_tr, X_eval, seed=RANDOM_STATE):
    if strategy in ("none", "class_weight"):
        cw = "balanced" if strategy == "class_weight" else None
        m = build_model("lgbm", X_tr, class_weight=cw, seed=seed)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_eval)[:, 1]
    ratio = 2.0 if strategy == "undersample_1to2" else 1.0
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    n_neg = int(min(len(neg_idx), round(len(pos_idx) * ratio)))
    keep = np.concatenate([pos_idx, rng.choice(neg_idx, size=n_neg, replace=False)])
    rng.shuffle(keep)
    m = build_model("lgbm", X_tr, seed=seed)
    m.fit(X_tr.iloc[keep], y_tr[keep])
    return m.predict_proba(X_eval)[:, 1]


def main():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta).values
    dev, test = fold != 0, fold == 0
    X_dev, y_dev, f_dev = X[dev], y[dev].values, fold[dev]
    X_test, y_test = X[test], y[test].values
    rows = []
    for strat in STRATEGIES:
        oof = np.zeros(len(y_dev))
        for k in (1, 2, 3, 4):
            tr, va = f_dev != k, f_dev == k
            oof[va] = fit_predict(strat, X_dev[tr], y_dev[tr], X_dev[va])
        pt = fit_predict(strat, X_dev, y_dev, X_test)
        thr = best_f1_threshold(y_dev, oof)
        mo, mt, mtthr = compute_metrics(y_dev, oof), compute_metrics(y_test, pt), compute_metrics(y_test, pt, threshold=thr)
        rows.append({
            "strategy": strat,
            "oof_roc_auc": mo["roc_auc"], "oof_pr_auc": mo["pr_auc"],
            "test_roc_auc": mt["roc_auc"], "test_pr_auc": mt["pr_auc"],
            "test_brier": mt["brier"], "test_ece": mt["ece"],
            "f1_at_05": mt["f1"], "recall_at_05": mt["recall"], "precision_at_05": mt["precision"],
            "pred_pos_rate_05": mt["pos_rate_pred"],
            "thr_f1_dev": thr, "f1_at_thr": mtthr["f1"], "recall_at_thr": mtthr["recall"],
            "precision_at_thr": mtthr["precision"], "pred_pos_rate_thr": mtthr["pos_rate_pred"],
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "imbalance_strategies.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()