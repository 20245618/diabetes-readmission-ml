"""Stage 3c - Feature-engineering ablation (S1 -> S4) with LightGBM (default params).

S1_base : raw admissible fields
S2_util : + utilisation / complexity engineered features
S3_icd  : + ICD-9 chapter mapping (raw diagnosis codes replaced by chapters)
S4_full : + medication-class aggregation + lab testing flags (final design)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, RANDOM_STATE  # noqa: E402
from models import build_model, compute_metrics, best_f1_threshold  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

STAGES = ["S1_base", "S2_util", "S3_icd", "S4_full"]


def eval_stage(stage: str):
    X, y, meta = get_design(stage)
    fold = add_patient_folds(meta).values
    dev, test = fold != 0, fold == 0
    X_dev, y_dev, f_dev = X[dev], y[dev].values, fold[dev]
    X_test, y_test = X[test], y[test].values
    fold_ms, oof = [], np.zeros(len(y_dev))
    for k in (1, 2, 3, 4):
        tr, va = f_dev != k, f_dev == k
        m = build_model("lgbm", X_dev[tr], seed=RANDOM_STATE)
        m.fit(X_dev[tr], y_dev[tr])
        p = m.predict_proba(X_dev[va])[:, 1]
        oof[va] = p
        mm = compute_metrics(y_dev[va], p)
        fold_ms.append(mm)
    m = build_model("lgbm", X_dev, seed=RANDOM_STATE)
    m.fit(X_dev, y_dev)
    pt = m.predict_proba(X_test)[:, 1]
    mt = compute_metrics(y_test, pt)
    thr = best_f1_threshold(y_dev, oof)
    mtt = compute_metrics(y_test, pt, threshold=thr)
    np.save(PREDS / f"ablation_{stage}_dev_oof.npy", oof)
    np.save(PREDS / f"ablation_{stage}_test.npy", pt)
    return {
        "stage": stage, "n_features": X.shape[1],
        "cv_roc_mean": np.mean([f["roc_auc"] for f in fold_ms]),
        "cv_roc_std": np.std([f["roc_auc"] for f in fold_ms]),
        "cv_pr_mean": np.mean([f["pr_auc"] for f in fold_ms]),
        "cv_pr_std": np.std([f["pr_auc"] for f in fold_ms]),
        "test_roc_auc": mt["roc_auc"], "test_pr_auc": mt["pr_auc"],
        "test_brier": mt["brier"], "test_ece": mt["ece"],
        "f1_at_thr": mtt["f1"], "recall_at_thr": mtt["recall"], "precision_at_thr": mtt["precision"],
    }


def main():
    rows = [eval_stage(s) for s in STAGES]
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "ablation_feature_sets.csv", index=False, encoding="utf-8-sig")
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()