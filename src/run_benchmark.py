"""Stage 3a - Main model benchmark (Protocol A: dev = folds 1-4, test = fold 0).

For every model: 4-fold grouped CV on the development set (out-of-fold predictions),
then refit on the whole development set and a single evaluation on the untouched
patient-level test fold. Predictions are stored for the downstream analyses.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, RANDOM_STATE  # noqa: E402
from models import build_model, compute_metrics, best_f1_threshold, recall_at_fpr  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

MODELS = ["lr", "rf", "lgbm", "xgb", "catboost", "mlp"]


def load_split():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta)
    meta = meta.assign(fold=fold.values)
    return X, y, meta


def main(models=None):
    models = models or MODELS
    X, y, meta = load_split()
    meta.to_csv(TABLES / "split_meta.csv", index=False, encoding="utf-8-sig")
    fold = meta["fold"].values
    dev = fold != 0
    test = fold == 0
    X_dev, y_dev, f_dev = X[dev], y[dev].values, fold[dev]
    X_test, y_test = X[test], y[test].values
    np.save(PREDS / "bench_y_dev.npy", y_dev)
    np.save(PREDS / "bench_y_test.npy", y_test)

    # --- trivial rules evaluated on the test fold -------------------------------
    rules = {}
    for name, score in [
        ("majority_all_negative", np.zeros(len(y_test))),
        ("rule_prior_inpatient>=1", (X_test["number_inpatient"].values >= 1).astype(float)),
        ("rule_prior_inpatient>=2", (X_test["number_inpatient"].values >= 2).astype(float)),
    ]:
        r = compute_metrics(y_test, score)
        r["model"] = name
        rules[name] = r
    pd.DataFrame(rules).T.to_csv(TABLES / "bench_baseline_rules.csv", encoding="utf-8-sig")

    rows, fold_rows = [], []
    for key in models:
        t0 = time.time()
        oof = np.zeros(len(y_dev), dtype=float)
        for k in sorted(set(f_dev)):
            tr, va = f_dev != k, f_dev == k
            m = build_model(key, X_dev[tr], seed=RANDOM_STATE)
            m.fit(X_dev[tr], y_dev[tr])
            p = m.predict_proba(X_dev[va])[:, 1]
            oof[va] = p
            fm = compute_metrics(y_dev[va], p)
            fold_rows.append({"model": key, "fold": int(k), **{k2: fm[k2] for k2 in
                              ("roc_auc", "pr_auc", "brier", "ece", "f1", "recall")}})
        np.save(PREDS / f"bench_{key}_dev_oof.npy", oof)
        cv = pd.DataFrame([r for r in fold_rows if r["model"] == key])
        # refit on the full development set, evaluate once on the test fold
        m = build_model(key, X_dev, seed=RANDOM_STATE)
        m.fit(X_dev, y_dev)
        pt = m.predict_proba(X_test)[:, 1]
        np.save(PREDS / f"bench_{key}_test.npy", pt)
        thr = best_f1_threshold(y_dev, oof)
        mt = compute_metrics(y_test, pt)
        mt_tuned = compute_metrics(y_test, pt, threshold=thr)
        rows.append({
            "model": key,
            "cv_roc_mean": cv["roc_auc"].mean(), "cv_roc_std": cv["roc_auc"].std(),
            "cv_pr_mean": cv["pr_auc"].mean(), "cv_pr_std": cv["pr_auc"].std(),
            "test_roc_auc": mt["roc_auc"], "test_pr_auc": mt["pr_auc"],
            "test_brier": mt["brier"], "test_ece": mt["ece"], "test_aece": mt["aece"],
            "recall_at_fpr10": recall_at_fpr(y_test, pt, 0.10),
            "f1_at_05": mt["f1"], "recall_at_05": mt["recall"], "precision_at_05": mt["precision"],
            "thr_f1_dev": thr,
            "f1_at_thr": mt_tuned["f1"], "recall_at_thr": mt_tuned["recall"],
            "precision_at_thr": mt_tuned["precision"],
            "pos_rate_pred_thr": mt_tuned["pos_rate_pred"],
            "fit_seconds": time.time() - t0,
        })
        pd.DataFrame(rows).to_csv(TABLES / "bench_model_comparison.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(fold_rows).to_csv(TABLES / "bench_fold_metrics.csv", index=False, encoding="utf-8-sig")
        print(pd.DataFrame(rows).iloc[-1].to_dict(), flush=True)

    print("Benchmark finished.")


if __name__ == "__main__":
    main(sys.argv[1:] or None)