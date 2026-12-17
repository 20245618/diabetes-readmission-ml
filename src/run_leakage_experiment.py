"""Stage 3d - Quantifying the patient-level leakage effect.

Same LightGBM configuration, same data, two 5-fold CV schemes:
  (a) naive encounter-level StratifiedKFold  -> same patient may appear in train and validation
  (b) patient-grouped StratifiedGroupKFold   -> all encounters of a patient stay in one fold
Reports the optimistic bias of the naive protocol and the share of validation
encounters that are "leaked" (their patient is also present in the training fold).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES, RANDOM_STATE  # noqa: E402
from models import build_model  # noqa: E402
from preprocessing import get_design, add_patient_folds  # noqa: E402


def run_cv(X, y, patients, splits, label):
    rows = []
    for k, (tr, va) in enumerate(splits):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        m = build_model("lgbm", Xtr, seed=RANDOM_STATE)
        m.fit(Xtr, y[tr])
        p = m.predict_proba(Xva)[:, 1]
        leaked = np.isin(patients[va], np.unique(patients[tr])).mean()
        rows.append({"scheme": label, "fold": k,
                     "roc_auc": roc_auc_score(y[va], p),
                     "pr_auc": average_precision_score(y[va], p),
                     "leaked_val_share": leaked, "n_val": len(va)})
        print(label, k, rows[-1], flush=True)
    return rows


def main():
    X, y, meta = get_design("S4_full")
    yv = y.values
    pat = meta["patient_nbr"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = run_cv(X, yv, pat, list(skf.split(X, yv)), "random_encounter_level")

    fold = add_patient_folds(meta).values
    grp_splits = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
    rows += run_cv(X, yv, pat, grp_splits, "patient_grouped")

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "leakage_experiment_folds.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby("scheme").agg(
        roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
        leaked_val_share_mean=("leaked_val_share", "mean"),
    ).reset_index()
    summ["delta_roc"] = summ.loc[summ["scheme"] == "random_encounter_level", "roc_mean"].values[0] - \
        summ.loc[summ["scheme"] == "patient_grouped", "roc_mean"].values[0]
    summ["delta_pr"] = summ.loc[summ["scheme"] == "random_encounter_level", "pr_mean"].values[0] - \
        summ.loc[summ["scheme"] == "patient_grouped", "pr_mean"].values[0]
    summ.to_csv(TABLES / "leakage_experiment_summary.csv", index=False, encoding="utf-8-sig")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()