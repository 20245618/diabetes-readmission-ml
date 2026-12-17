"""Stage 3b - Optuna hyper-parameter search on the development set (patient-grouped CV).

The held-out test fold (fold 0) is never touched during the search.
Optimised metric: mean PR-AUC (average precision) over the 4 grouped folds,
because the positive class is rare (11.4%).
After the search the best configuration is evaluated with the same protocol as
the benchmark: 4-fold OOF predictions on dev + refit on dev + single test pass.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, PREDS, RANDOM_STATE  # noqa: E402
from models import build_model, compute_metrics, best_f1_threshold, recall_at_fpr  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402

N_TRIALS = {"lgbm": 40, "xgb": 25}


def suggest_params(trial, key: str) -> dict:
    if key == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        }
    if key == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        }
    raise ValueError(key)


def run_one(key: str, X_dev, y_dev, f_dev, X_test, y_test):
    def objective(trial):
        params = suggest_params(trial, key)
        aps = []
        for k in (1, 2, 3, 4):
            tr, va = f_dev != k, f_dev == k
            m = build_model(key, X_dev[tr], params=params, seed=RANDOM_STATE)
            m.fit(X_dev[tr], y_dev[tr])
            p = m.predict_proba(X_dev[va])[:, 1]
            aps.append(average_precision_score(y_dev[va], p))
        return float(np.mean(aps))

    t0 = time.time()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS[key])
    best = study.best_params
    print(f"[{key}] best CV PR-AUC={study.best_value:.4f} after {N_TRIALS[key]} trials "
          f"({time.time()-t0:.0f}s)\n{best}", flush=True)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(TABLES / f"tuning_{key}_trials.csv", index=False, encoding="utf-8-sig")
    with open(TABLES / f"tuning_{key}_best_params.json", "w", encoding="utf-8") as f:
        json.dump({"best_params": best, "best_cv_pr_auc": study.best_value,
                   "n_trials": N_TRIALS[key]}, f, ensure_ascii=False, indent=2)

    # same evaluation protocol as the benchmark
    oof = np.zeros(len(y_dev))
    for k in (1, 2, 3, 4):
        tr, va = f_dev != k, f_dev == k
        m = build_model(key, X_dev[tr], params=best, seed=RANDOM_STATE)
        m.fit(X_dev[tr], y_dev[tr])
        oof[va] = m.predict_proba(X_dev[va])[:, 1]
    m = build_model(key, X_dev, params=best, seed=RANDOM_STATE)
    m.fit(X_dev, y_dev)
    pt = m.predict_proba(X_test)[:, 1]
    np.save(PREDS / f"tuned_{key}_dev_oof.npy", oof)
    np.save(PREDS / f"tuned_{key}_test.npy", pt)
    thr = best_f1_threshold(y_dev, oof)
    mt, mtt = compute_metrics(y_test, pt), compute_metrics(y_test, pt, threshold=thr)
    row = {
        "model": f"tuned_{key}",
        "test_roc_auc": mt["roc_auc"], "test_pr_auc": mt["pr_auc"],
        "test_brier": mt["brier"], "test_ece": mt["ece"], "test_aece": mt["aece"],
        "recall_at_fpr10": recall_at_fpr(y_test, pt, 0.10),
        "f1_at_05": mt["f1"], "recall_at_05": mt["recall"], "precision_at_05": mt["precision"],
        "thr_f1_dev": thr, "f1_at_thr": mtt["f1"], "recall_at_thr": mtt["recall"],
        "precision_at_thr": mtt["precision"], "pos_rate_pred_thr": mtt["pos_rate_pred"],
    }
    return row


def main():
    X, y, meta = get_design("S4_full")
    fold = add_patient_folds(meta).values
    dev, test = fold != 0, fold == 0
    X_dev, y_dev, f_dev = X[dev], y[dev].values, fold[dev]
    X_test, y_test = X[test], y[test].values
    rows = []
    for key in (sys.argv[1:] or ["lgbm", "xgb"]):
        rows.append(run_one(key, X_dev, y_dev, f_dev, X_test, y_test))
        pd.DataFrame(rows).to_csv(TABLES / "tuned_model_test_metrics.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()